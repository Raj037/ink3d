"""Unseen-scroll validation shootout evaluator (M1 stos vs M2-M5b with TTA and air-FP metrics)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
from torch.nn import functional as F

from .dinovol_adapter import DinoVolFeatureExtractor, DummyDinoExtractor, robust_normalize_ct_3d
from .losses import (
    LABEL_AIR,
    LABEL_INK,
    LABEL_NO_INK,
    LABEL_VERSO,
    LABEL_VERSO_FIBRE,
)
from .train import apply_3d_spatial_aug, build_ink_model, mine_conservative_air_mask

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "M1_stos_zero_shot": "#7F7F7F",
    "M2_dino_probe": "#E69F00",
    "M3_resunet": "#56B4E9",
    "M4_rectodino": "#009E73",
    "M5_rectodino_v2": "#D55E00",
    "M5b_rectodino_v2_ft": "#CC79A7",
    "M5_M5b_ensemble": "#0072B2",
}


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC handling ties; raises on non-finite predictions or non-binary labels."""
    y_raw = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y_raw.ravel().shape != s.shape:
        raise ValueError(f"y_true shape {y_raw.ravel().shape} != y_score shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite prediction scores are not allowed in evaluation metrics.")
    if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
        raise ValueError("Non-finite labels are not allowed in evaluation metrics.")
    if not np.isin(y_raw, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels {0, 1}.")
    y = y_raw.astype(np.int8).ravel()
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Tie-invariant step-wise Average Precision (PR-AUC) matching sklearn; raises on non-finite/non-binary inputs."""
    y_raw = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y_raw.ravel().shape != s.shape:
        raise ValueError(f"y_true shape {y_raw.ravel().shape} != y_score shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite prediction scores are not allowed in evaluation metrics.")
    if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
        raise ValueError("Non-finite labels are not allowed in evaluation metrics.")
    if not np.isin(y_raw, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels {0, 1}.")
    y = y_raw.astype(np.int8).ravel()
    n_pos = int((y == 1).sum())
    if n_pos == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    pos_sorted = (y[order] == 1).astype(np.float64)
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), s_sorted.size - 1]
    tps = np.cumsum(pos_sorted, dtype=np.float64)[distinct]
    fps = (distinct + 1).astype(np.float64) - tps
    prev_tps = np.r_[0.0, tps[:-1]]
    recall = tps / float(n_pos)
    prev_recall = prev_tps / float(n_pos)
    precision = tps / np.maximum(tps + fps, 1.0)
    return float(np.sum((recall - prev_recall) * precision))


def compute_neighbor_bleed_ratio(
    ct: np.ndarray,
    prob: np.ndarray,
    label_map: np.ndarray,
    *,
    offsets: tuple[int, ...] = (6, 8, 10),
    smooth_sigma: float = 1.5,
) -> float:
    """Measure probability bleed onto neighboring sheets ±offset voxels along local CT normal."""
    if ct.shape != prob.shape or ct.shape != label_map.shape:
        raise ValueError(f"Shape mismatch: ct={ct.shape}, prob={prob.shape}, label_map={label_map.shape}")
    if not np.isfinite(ct).all() or not np.isfinite(prob).all():
        raise ValueError("Non-finite values in ct or prob are not allowed in compute_neighbor_bleed_ratio.")
    if min(ct.shape) < 2:
        return float("nan")
    ink_coords = np.argwhere(label_map == LABEL_INK)
    if len(ink_coords) == 0:
        return float("nan")

    ct_s = gaussian_filter(ct.astype(np.float32), sigma=smooth_sigma)
    gz, gy, gx = np.gradient(ct_s)
    iz, iy, ix = ink_coords[:, 0], ink_coords[:, 1], ink_coords[:, 2]
    normals = np.stack([gz[iz, iy, ix], gy[iz, iy, ix], gx[iz, iy, ix]], axis=1).astype(np.float64)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid_n = norms[:, 0] > 1e-6
    if not bool(valid_n.any()):
        return float("nan")

    ink_coords = ink_coords[valid_n].astype(np.float64)
    normals = normals[valid_n] / norms[valid_n]

    ink_probs = prob[
        ink_coords[:, 0].astype(np.int64),
        ink_coords[:, 1].astype(np.int64),
        ink_coords[:, 2].astype(np.int64),
    ]
    denom = max(float(np.mean(ink_probs)), 1e-6)

    d, h, w = prob.shape
    neigh_vals: list[np.ndarray] = []
    for off in offsets:
        for sign in (-1.0, 1.0):
            pts = ink_coords + sign * float(off) * normals
            inb = (
                (pts[:, 0] >= 0) & (pts[:, 0] <= d - 1)
                & (pts[:, 1] >= 0) & (pts[:, 1] <= h - 1)
                & (pts[:, 2] >= 0) & (pts[:, 2] <= w - 1)
            )
            if bool(inb.any()):
                vals = map_coordinates(
                    prob.astype(np.float32),
                    [pts[inb, 0], pts[inb, 1], pts[inb, 2]],
                    order=1,
                    mode="nearest",
                )
                neigh_vals.append(vals)

    if not neigh_vals:
        return float("nan")
    return float(np.mean(np.concatenate(neigh_vals)) / denom)


def compute_air_fp_rate(ct_raw: np.ndarray, prob: np.ndarray, label_map: np.ndarray) -> float:
    """Mean predicted ink probability inside conservative dark empty air-cavity voxels."""
    if not np.isfinite(prob).all() or not np.isfinite(ct_raw).all():
        raise ValueError("Non-finite values in prob or ct_raw are not allowed in compute_air_fp_rate.")
    mask = mine_conservative_air_mask(ct_raw, label_map)
    if not bool(mask.any()):
        return float("nan")
    return float(np.mean(prob[mask]))


def _load_stos_m1(ckpt_path: Path, villa_dir: Path, device: torch.device):
    ves_src = villa_dir.expanduser().resolve() / "vesuvius" / "src"
    if not ves_src.is_dir():
        raise FileNotFoundError(f"Could not find vesuvius/src under {villa_dir}")
    if str(ves_src) not in sys.path:
        sys.path.insert(0, str(ves_src))
    from vesuvius.ink_detection.stos.model import (  # type: ignore[import-not-found]
        ink_logits,
        load_checkpoint,
    )

    model, _ = load_checkpoint(ckpt_path, weights="teacher", device=device)
    model.eval()
    return model, ink_logits


@torch.no_grad()
def _predict_stos_m1(
    m1_bundle,
    ct_raw: np.ndarray,
    voxel_size_um: float,
    device: torch.device,
) -> np.ndarray:
    del voxel_size_um  # official stos/infer.py passes default spacing=1.0
    model, ink_logits_fn = m1_bundle
    raw_t = torch.from_numpy(ct_raw).to(device)
    if raw_t.dtype == torch.uint8:
        ct_f = raw_t.float() / 255.0
    elif raw_t.dtype == torch.uint16:
        ct_f = raw_t.float() / 65535.0
    else:
        ct_f = raw_t.float()
    valid = raw_t > 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        field = model(ct_f.unsqueeze(0), valid.unsqueeze(0))  # (1, C, d, h, w)
    b, c, fd, fh, fw = field.shape
    flat = field.permute(0, 2, 3, 4, 1).reshape(-1, c)
    logits = ink_logits_fn(model.ink, flat).view(b, 1, fd, fh, fw)
    up = F.interpolate(logits, size=ct_raw.shape, mode="trilinear", align_corners=False)
    return torch.sigmoid(up[0, 0]).cpu().numpy().astype(np.float32)


def _load_ink3d_ckpt(ckpt_path: Path, device: torch.device) -> tuple[str, torch.nn.Module, dict[str, torch.Tensor] | None]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_type = str(ckpt["model_type"])
    dino_dim = int(ckpt.get("dino_dim", 480))
    skip_ch = tuple(int(c) for c in ckpt.get("dino_skip_channels", [32, 64, 128]))
    widths = tuple(int(w) for w in ckpt.get("widths", [24, 48, 96, 160]))
    dropout_p = float(ckpt.get("dropout_p", 0.0))
    model = build_ink_model(
        model_type,
        dino_dim=dino_dim,
        dino_skip_channels=skip_ch,
        widths=widths,  # type: ignore[arg-type]
        dropout_p=dropout_p,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    dino_sd = ckpt.get("dino_unfrozen_state_dict")
    return model_type, model, dino_sd


@torch.no_grad()
def _predict_ink3d_single(
    model_type: str,
    model: torch.nn.Module,
    ct_raw: np.ndarray,
    radial_zyx: np.ndarray | None,
    *,
    dino_extractor: torch.nn.Module | None,
    device: torch.device,
) -> np.ndarray:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ct_norm = (
        robust_normalize_ct_3d(torch.from_numpy(ct_raw.astype(np.float32)))
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        if model_type == "m3_resunet":
            out = model(ct_norm)
        else:
            if dino_extractor is None:
                raise ValueError(f"{model_type} requires a dino_extractor")
            rad_t = None
            if radial_zyx is not None:
                rad_t = torch.from_numpy(radial_zyx.astype(np.float32)).unsqueeze(0).to(device)
            if model_type == "m5_rectodino_v2":
                ms = dino_extractor.forward_multiscale(ct_norm, already_normalized=True)
                out = model(ct_norm, dino_tokens=ms["tokens"], dino_skips=ms["skips"], radial_zyx=rad_t)
            else:
                tokens = dino_extractor(ct_norm, already_normalized=True)
                if model_type == "m2_dino_probe":
                    out = {"ink_logits": model(tokens, target_shape_dhw=tuple(int(v) for v in ct_raw.shape))}
                elif model_type == "m4_rectodino":
                    out = model(ct_norm, dino_tokens=tokens, radial_zyx=rad_t)
                else:
                    raise ValueError(f"Unsupported model_type: {model_type}")
    return torch.sigmoid(out["ink_logits"][0, 0].float()).cpu().numpy().astype(np.float32)


@torch.no_grad()
def _predict_ink3d(
    model_type: str,
    model: torch.nn.Module,
    ct_raw: np.ndarray,
    radial_zyx: np.ndarray | None,
    *,
    dino_extractor: torch.nn.Module | None,
    device: torch.device,
    tta: bool = False,
) -> np.ndarray:
    if not tta:
        return _predict_ink3d_single(
            model_type, model, ct_raw, radial_zyx, dino_extractor=dino_extractor, device=device
        )

    dummy_lbl = np.zeros(ct_raw.shape, dtype=np.int8)
    acc = np.zeros(ct_raw.shape, dtype=np.float32)
    for k_rot in range(4):
        ct_r, _, rad_r = apply_3d_spatial_aug(
            ct_raw, dummy_lbl, radial_zyx, k_rot=k_rot, flip_z=False, flip_y=False, flip_x=False
        )
        prob_r = _predict_ink3d_single(
            model_type, model, ct_r, rad_r, dino_extractor=dino_extractor, device=device
        )
        acc += np.ascontiguousarray(np.rot90(prob_r, k=(4 - k_rot) % 4, axes=(1, 2)))
    return acc * 0.25


@torch.no_grad()
def _predict_ink3d_batch(
    model_type: str,
    model: torch.nn.Module,
    ct_list: list[np.ndarray],
    rad_list: list[np.ndarray | None],
    *,
    dino_extractor: torch.nn.Module | None,
    device: torch.device,
    tta: bool = False,
) -> list[np.ndarray]:
    """Run batched GPU/CPU inference for homogeneous-shape crops (exact parity with _predict_ink3d)."""
    if not ct_list:
        return []
    if len(ct_list) != len(rad_list):
        raise ValueError("ct_list and rad_list must have equal length")

    def _forward_batch(cts: list[np.ndarray], rads: list[np.ndarray | None]) -> np.ndarray:
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        ct_cpu = torch.stack(
            [robust_normalize_ct_3d(torch.from_numpy(c.astype(np.float32))) for c in cts],
            dim=0,
        ).unsqueeze(1)
        ct_norm = ct_cpu.to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if model_type == "m3_resunet":
                out = model(ct_norm)
            else:
                if dino_extractor is None:
                    raise ValueError(f"{model_type} requires a dino_extractor")
                has_rad = all(r is not None for r in rads)
                if any(r is not None for r in rads) and not has_rad:
                    raise ValueError("Mixed radial_zyx presence inside a single inference batch")
                rad_t = None
                if has_rad:
                    rad_cpu = torch.stack(
                        [torch.from_numpy(r.astype(np.float32)) for r in rads if r is not None],
                        dim=0,
                    )
                    rad_t = rad_cpu.to(device, non_blocking=(device.type == "cuda"))
                if model_type == "m5_rectodino_v2":
                    ms = dino_extractor.forward_multiscale(ct_norm, already_normalized=True)
                    out = model(ct_norm, dino_tokens=ms["tokens"], dino_skips=ms["skips"], radial_zyx=rad_t)
                else:
                    tokens = dino_extractor(ct_norm, already_normalized=True)
                    if model_type == "m2_dino_probe":
                        out = {"ink_logits": model(tokens, target_shape_dhw=tuple(int(v) for v in cts[0].shape))}
                    elif model_type == "m4_rectodino":
                        out = model(ct_norm, dino_tokens=tokens, radial_zyx=rad_t)
                    else:
                        raise ValueError(f"Unsupported model_type: {model_type}")
        return torch.sigmoid(out["ink_logits"][:, 0].float()).cpu().numpy().astype(np.float32)

    if not tta:
        arr = _forward_batch(ct_list, rad_list)
        return [arr[i] for i in range(arr.shape[0])]

    acc = np.zeros((len(ct_list), *ct_list[0].shape), dtype=np.float32)
    dummy_lbls = [np.zeros(c.shape, dtype=np.int8) for c in ct_list]
    for k_rot in range(4):
        cts_r: list[np.ndarray] = []
        rads_r: list[np.ndarray | None] = []
        for c, dl, r in zip(ct_list, dummy_lbls, rad_list):
            cr, _, rr = apply_3d_spatial_aug(
                c, dl, r, k_rot=k_rot, flip_z=False, flip_y=False, flip_x=False
            )
            cts_r.append(cr)
            rads_r.append(rr)
        prob_r = _forward_batch(cts_r, rads_r)
        acc += np.ascontiguousarray(np.rot90(prob_r, k=(4 - k_rot) % 4, axes=(2, 3)))
    acc *= 0.25
    return [acc[i] for i in range(acc.shape[0])]


def plot_shootout_metrics(summary: dict[str, Any], out_path: Path) -> None:
    """Render 220-DPI publication-grade 2x2 grouped bar chart with zero text overlap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(summary["models"].keys())
    if not models:
        return
    scrolls = ["overall"] + sorted(
        {s for m in models for s in summary["models"][m].get("per_scroll", {})}
    )
    metrics = [
        ("roc_auc", "ROC-AUC (higher better)", 1.32),
        ("pr_auc", "PR-AUC (higher better)", 1.32),
        ("neighbor_bleed_ratio", "Neighbor-Sheet Bleed Ratio (lower better)", 1.35),
        ("air_fp_rate", "Mean Air-Cavity Ink Prob (lower better)", 1.35),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=220)
    flat_axes = axes.ravel()
    x = np.arange(len(scrolls))
    width = min(0.84 / max(1, len(models)), 0.19)
    val_fs = 5.6 if len(models) >= 7 else (6.2 if len(models) >= 5 else 7.0)

    for ax, (mkey, title, head_mult) in zip(flat_axes, metrics):
        max_val = 0.05
        for mi, mname in enumerate(models):
            vals = []
            for sc in scrolls:
                if sc == "overall":
                    v = summary["models"][mname]["overall"].get(mkey, float("nan"))
                else:
                    v = summary["models"][mname]["per_scroll"].get(sc, {}).get(mkey, float("nan"))
                vals.append(0.0 if (v is None or not math.isfinite(v)) else float(v))
            max_val = max(max_val, max(vals, default=0.0))
            offset = (mi - (len(models) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.90,
                color=PALETTE.get(mname, "#444444"),
                edgecolor="white",
                linewidth=0.5,
                label=mname.replace("_", " "),
            )
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + max_val * 0.025,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=val_fs,
                        color="#222222",
                    )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(scrolls, fontsize=9.0)
        ax.set_ylim(0.0, max_val * head_mult)
        ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4 if len(models) >= 7 else (min(3, len(models)) if len(models) > 4 else min(4, len(models))),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Unseen-Scroll Validation Shootout (Native 8.64-9.36 um)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_qualitative_overlays(
    examples: list[dict[str, Any]],
    model_names: list[str],
    out_path: Path,
) -> None:
    """Render CT + GT scribble vs model heatmap slices at 220 DPI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not examples or not model_names:
        return
    nrows = len(examples)
    ncols = 1 + len(model_names)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 3.3 * nrows), dpi=220, squeeze=False)

    for r, ex in enumerate(examples):
        ct_sl = ex["ct_slice"]
        ink_yx = ex["ink_yx"]
        neg_yx = ex["neg_yx"]

        ax0 = axes[r, 0]
        ax0.imshow(ct_sl, cmap="gray", origin="upper")
        if len(ink_yx):
            ax0.scatter(ink_yx[:, 1], ink_yx[:, 0], s=8, c="#00E676", marker="o", label="ink")
        if len(neg_yx):
            ax0.scatter(neg_yx[:, 1], neg_yx[:, 0], s=8, c="#FF5252", marker="x", label="neg")
        ax0.set_title(f"{ex['scroll']} (z={ex['z_local']})\nCT + GT scribbles", fontsize=8.5, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for ci, mname in enumerate(model_names, start=1):
            ax = axes[r, ci]
            ax.imshow(ct_sl, cmap="gray", origin="upper")
            pred_sl = ex["preds"][mname]
            ax.imshow(pred_sl, cmap="magma", vmin=0.0, vmax=1.0, alpha=0.55, origin="upper")
            ax.set_title(mname.replace("_", " "), fontsize=8.2, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout(h_pad=1.6, w_pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_markdown_table(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Unseen-Scroll Validation Shootout Results",
        "",
        "| Model | Overall ROC-AUC | Overall PR-AUC | Bleed Ratio | Mean Air-Cavity Ink Prob | Per-Scroll ROC-AUC |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for mname, info in summary["models"].items():
        ov = info["overall"]
        per = ", ".join(
            f"{sc}: {vals['roc_auc']:.4f}" if math.isfinite(vals["roc_auc"]) else f"{sc}: nan"
            for sc, vals in sorted(info["per_scroll"].items())
        )
        roc = f"{ov['roc_auc']:.4f}" if math.isfinite(ov["roc_auc"]) else "nan"
        pr = f"{ov['pr_auc']:.4f}" if math.isfinite(ov["pr_auc"]) else "nan"
        bl = f"{ov['neighbor_bleed_ratio']:.4f}" if math.isfinite(ov["neighbor_bleed_ratio"]) else "nan"
        afp = f"{ov['air_fp_rate']:.4f}" if math.isfinite(ov.get("air_fp_rate", float("nan"))) else "nan"
        lines.append(f"| `{mname}` | {roc} | {pr} | {bl} | {afp} | {per} |")
    out_path.write_text("\n".join(lines) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--m1-stos-ckpt", type=Path, default=None)
    parser.add_argument("--m2-ckpt", type=Path, default=None)
    parser.add_argument("--m3-ckpt", type=Path, default=None)
    parser.add_argument("--m4-ckpt", type=Path, default=None)
    parser.add_argument("--m5-ckpt", type=Path, default=None)
    parser.add_argument("--m5b-ckpt", type=Path, default=None)
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dummy-dino", action="store_true")
    parser.add_argument("--tta", action="store_true", help="4-fold YX rot90 test-time augmentation")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Batch size for M2-M5b evaluation (0 = auto: 4 on CUDA, 1 on CPU)",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    eval_bs = int(args.batch_size) if int(args.batch_size) > 0 else (4 if device.type == "cuda" else 1)

    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    val_records = [r for r in manifest["crops"] if r["split"] == "val_unseen"]
    if not val_records:
        raise ValueError("No val_unseen crops found in manifest.json")

    models_to_run: dict[str, tuple[str, Any, dict[str, torch.Tensor] | None]] = {}
    need_dino = False
    if args.m1_stos_ckpt:
        if not args.villa_dir:
            raise ValueError("--villa-dir is required when --m1-stos-ckpt is set")
        models_to_run["M1_stos_zero_shot"] = ("m1", _load_stos_m1(args.m1_stos_ckpt, args.villa_dir, device), None)
    for key, ckpt_path in [
        ("M2_dino_probe", args.m2_ckpt),
        ("M3_resunet", args.m3_ckpt),
        ("M4_rectodino", args.m4_ckpt),
        ("M5_rectodino_v2", args.m5_ckpt),
        ("M5b_rectodino_v2_ft", args.m5b_ckpt),
    ]:
        if ckpt_path is not None:
            mtype, mobj, dino_sd = _load_ink3d_ckpt(ckpt_path, device)
            models_to_run[key] = (mtype, mobj, dino_sd)
            if mtype != "m3_resunet":
                need_dino = True

    if not models_to_run:
        raise ValueError("No model checkpoints provided for evaluation.")

    dino_extractor = None
    base_dino_snapshot: dict[str, torch.Tensor] = {}
    if need_dino:
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=480).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required for M2/M4/M5 eval")
            dino_extractor = DinoVolFeatureExtractor(args.dino_ckpt, args.villa_dir, frozen=True, device=device)

    has_ensemble = ("M5_rectodino_v2" in models_to_run) and ("M5b_rectodino_v2_ft" in models_to_run)
    all_stat_names = list(models_to_run.keys()) + (["M5_M5b_ensemble"] if has_ensemble else [])
    stats: dict[str, dict[str, Any]] = {
        m: {"y": [], "s": [], "bleed": [], "air_fp": [], "by_scroll": {}} for m in all_stat_names
    }
    m5_probs_by_path: dict[str, np.ndarray] = {}
    examples_by_scroll: dict[str, dict[str, Any]] = {}

    def _record_metrics(
        target_name: str,
        scroll_name: str,
        rec_path: str,
        ct_arr: np.ndarray,
        lbl_arr: np.ndarray,
        prob_arr: np.ndarray,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        y_vals: np.ndarray,
        eval_mask: np.ndarray,
    ) -> None:
        if not np.isfinite(prob_arr).all():
            raise ValueError(f"Non-finite predictions in {target_name} for {rec_path}")
        s_crop = prob_arr[eval_mask].astype(np.float32)
        bleed = compute_neighbor_bleed_ratio(ct_arr, prob_arr, lbl_arr)
        air_fp = compute_air_fp_rate(ct_arr, prob_arr, lbl_arr)
        st = stats[target_name]
        st["y"].append(y_vals)
        st["s"].append(s_crop)
        if math.isfinite(bleed):
            st["bleed"].append(bleed)
        if math.isfinite(air_fp):
            st["air_fp"].append(air_fp)
        sc_st = st["by_scroll"].setdefault(scroll_name, {"y": [], "s": [], "bleed": [], "air_fp": []})
        sc_st["y"].append(y_vals)
        sc_st["s"].append(s_crop)
        if math.isfinite(bleed):
            sc_st["bleed"].append(bleed)
        if math.isfinite(air_fp):
            sc_st["air_fp"].append(air_fp)

        ink_per_z = pos_mask.sum(axis=(1, 2))
        best_z = int(np.argmax(ink_per_z))
        if int(ink_per_z[best_z]) > 0:
            prev = examples_by_scroll.get(scroll_name)
            if prev is None or int(ink_per_z[best_z]) > prev["n_ink"]:
                examples_by_scroll[scroll_name] = {
                    "scroll": scroll_name,
                    "z_local": best_z,
                    "path": rec_path,
                    "n_ink": int(ink_per_z[best_z]),
                    "ct_slice": ct_arr[best_z].copy(),
                    "ink_yx": np.argwhere(pos_mask[best_z]),
                    "neg_yx": np.argwhere(neg_mask[best_z]),
                    "preds": {},
                }
            if examples_by_scroll[scroll_name]["path"] == rec_path:
                examples_by_scroll[scroll_name]["preds"][target_name] = prob_arr[best_z].copy()

    # Preload validation crops once into RAM to avoid repeated disk/Drive decompression across models.
    t_load = time.perf_counter()
    preloaded: list[dict[str, Any]] = []
    for rec in val_records:
        with np.load(args.cache_dir / rec["path"]) as data:
            ct_raw = data["ct"]
            lbl = data["label_map"]
            rad = data["radial_zyx"] if "radial_zyx" in data.files else None
        pos = lbl == LABEL_INK
        neg = (lbl == LABEL_NO_INK) | (lbl == LABEL_VERSO) | (lbl == LABEL_VERSO_FIBRE) | (lbl == LABEL_AIR)
        mask = pos | neg
        preloaded.append(
            {
                "rec": rec,
                "scroll": rec["scroll"],
                "path": rec["path"],
                "voxel_size_um": float(rec["voxel_size_um"]),
                "ct_raw": ct_raw,
                "lbl": lbl,
                "rad": rad,
                "pos": pos,
                "neg": neg,
                "mask": mask,
                "y_crop": pos[mask].astype(np.int8),
            }
        )
    print(f"Preloaded {len(preloaded)} val_unseen crops in {time.perf_counter() - t_load:.2f}s (device={device}, bs={eval_bs})", flush=True)

    # Evaluate model-by-model so fine-tuned DINOVOL weights apply cleanly without cross-leakage.
    for mname, (mtype, mobj, dino_sd) in models_to_run.items():
        t_model = time.perf_counter()
        if dino_extractor is not None and hasattr(dino_extractor, "backbone"):
            bb = dino_extractor.backbone
            if dino_sd:
                for k in dino_sd:
                    if k not in base_dino_snapshot and k in bb.state_dict():
                        base_dino_snapshot[k] = bb.state_dict()[k].detach().cpu().clone()
                bb.load_state_dict(dino_sd, strict=False)
            elif base_dino_snapshot:
                bb.load_state_dict(base_dino_snapshot, strict=False)

        if mtype == "m1":
            for item in preloaded:
                prob = _predict_stos_m1(mobj, item["ct_raw"], item["voxel_size_um"], device)
                _record_metrics(
                    mname,
                    item["scroll"],
                    item["path"],
                    item["ct_raw"],
                    item["lbl"],
                    prob,
                    item["pos"],
                    item["neg"],
                    item["y_crop"],
                    item["mask"],
                )
        else:
            # Batch consecutive homogeneous-shape / homogeneous-radial crops up to eval_bs.
            i = 0
            while i < len(preloaded):
                key0 = (tuple(preloaded[i]["ct_raw"].shape), preloaded[i]["rad"] is not None)
                j = i + 1
                while j < len(preloaded) and (j - i) < eval_bs:
                    keyj = (tuple(preloaded[j]["ct_raw"].shape), preloaded[j]["rad"] is not None)
                    if keyj != key0:
                        break
                    j += 1
                chunk = preloaded[i:j]
                probs = _predict_ink3d_batch(
                    mtype,
                    mobj,
                    [it["ct_raw"] for it in chunk],
                    [it["rad"] for it in chunk],
                    dino_extractor=dino_extractor,
                    device=device,
                    tta=bool(args.tta),
                )
                for item, prob in zip(chunk, probs):
                    _record_metrics(
                        mname,
                        item["scroll"],
                        item["path"],
                        item["ct_raw"],
                        item["lbl"],
                        prob,
                        item["pos"],
                        item["neg"],
                        item["y_crop"],
                        item["mask"],
                    )
                    if has_ensemble and mname == "M5_rectodino_v2":
                        m5_probs_by_path[item["path"]] = prob
                    elif has_ensemble and mname == "M5b_rectodino_v2_ft":
                        p5 = m5_probs_by_path.pop(item["path"])
                        ens_prob = 0.5 * (p5 + prob)
                        _record_metrics(
                            "M5_M5b_ensemble",
                            item["scroll"],
                            item["path"],
                            item["ct_raw"],
                            item["lbl"],
                            ens_prob,
                            item["pos"],
                            item["neg"],
                            item["y_crop"],
                            item["mask"],
                        )
                i = j

        # Restore base DINOVOL weights after finishing this model
        if dino_extractor is not None and hasattr(dino_extractor, "backbone") and base_dino_snapshot:
            dino_extractor.backbone.load_state_dict(base_dino_snapshot, strict=False)
        eff_bs = 1 if mtype == "m1" else eval_bs
        print(f"[{mname}] evaluated {len(preloaded)} crops in {time.perf_counter() - t_model:.2f}s (bs={eff_bs})", flush=True)

    m5_probs_by_path.clear()

    summary: dict[str, Any] = {"n_val_crops": len(val_records), "tta": bool(args.tta), "models": {}}
    for mname, st in stats.items():
        y_all = np.concatenate(st["y"]) if st["y"] else np.zeros((0,), dtype=np.int8)
        s_all = np.concatenate(st["s"]) if st["s"] else np.zeros((0,), dtype=np.float32)
        per_scroll = {}
        for sc, sc_st in sorted(st["by_scroll"].items()):
            ys = np.concatenate(sc_st["y"])
            ss = np.concatenate(sc_st["s"])
            per_scroll[sc] = {
                "roc_auc": compute_roc_auc(ys, ss),
                "pr_auc": compute_pr_auc(ys, ss),
                "neighbor_bleed_ratio": float(np.mean(sc_st["bleed"])) if sc_st["bleed"] else float("nan"),
                "air_fp_rate": float(np.mean(sc_st["air_fp"])) if sc_st["air_fp"] else float("nan"),
                "n_bleed_crops": len(sc_st["bleed"]),
                "n_air_crops": len(sc_st["air_fp"]),
                "n_pos": int((ys == 1).sum()),
                "n_neg": int((ys == 0).sum()),
            }
        summary["models"][mname] = {
            "overall": {
                "roc_auc": compute_roc_auc(y_all, s_all),
                "pr_auc": compute_pr_auc(y_all, s_all),
                "neighbor_bleed_ratio": float(np.mean(st["bleed"])) if st["bleed"] else float("nan"),
                "air_fp_rate": float(np.mean(st["air_fp"])) if st["air_fp"] else float("nan"),
                "n_bleed_crops": len(st["bleed"]),
                "n_air_crops": len(st["air_fp"]),
                "n_pos": int((y_all == 1).sum()),
                "n_neg": int((y_all == 0).sum()),
            },
            "per_scroll": per_scroll,
        }

    (args.out_dir / "shootout_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_table(summary, args.out_dir / "shootout_table.md")
    plot_shootout_metrics(summary, args.out_dir / "shootout_metrics.png")
    if examples_by_scroll:
        ordered_ex = [examples_by_scroll[k] for k in sorted(examples_by_scroll)]
        plot_qualitative_overlays(
            ordered_ex, all_stat_names, args.out_dir / "shootout_qualitative_overlays.png"
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
