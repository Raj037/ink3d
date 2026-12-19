"""Leave-One-Scroll-Out shootout evaluator (M1 stos vs M2 DINO probe vs M3 ResUNet vs M4 RectoDINO-3D)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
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
from .train import build_ink_model

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "M1_stos_zero_shot": "#7F7F7F",
    "M2_dino_probe": "#E69F00",
    "M3_resunet": "#56B4E9",
    "M4_rectodino": "#009E73",
}


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC handling ties."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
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
    """Average Precision (step-wise PR-AUC)."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or len(y) == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = (y[order] == 1).astype(np.float64)
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precision = tp / ranks
    return float((precision * y_sorted).sum() / n_pos)


def compute_neighbor_bleed_ratio(
    ct: np.ndarray,
    prob: np.ndarray,
    label_map: np.ndarray,
    *,
    offsets: tuple[int, ...] = (6, 8, 10),
    smooth_sigma: float = 1.5,
) -> float:
    """Measure probability bleed onto neighboring sheets ±offset voxels along local CT normal.

    Lower ratio indicates sharper single-sheet localization.
    """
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


def _load_ink3d_ckpt(ckpt_path: Path, device: torch.device) -> tuple[str, nn.Module]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = str(ckpt["model_type"])
    dino_dim = int(ckpt.get("dino_dim", 480))
    widths = tuple(int(w) for w in ckpt.get("widths", [24, 48, 96, 160]))
    model = build_ink_model(model_type, dino_dim=dino_dim, widths=widths)  # type: ignore[arg-type]
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model_type, model


@torch.no_grad()
def _predict_ink3d(
    model_type: str,
    model: nn.Module,
    ct_raw: np.ndarray,
    radial_zyx: np.ndarray | None,
    *,
    dino_extractor: nn.Module | None,
    device: torch.device,
) -> np.ndarray:
    ct_norm = robust_normalize_ct_3d(torch.from_numpy(ct_raw.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(device)
    if model_type == "m3_resunet":
        out = model(ct_norm)
    else:
        if dino_extractor is None:
            raise ValueError(f"{model_type} requires a dino_extractor")
        tokens = dino_extractor(ct_norm, already_normalized=True)
        if model_type == "m2_dino_probe":
            out = {"ink_logits": model(tokens, target_shape_dhw=tuple(int(v) for v in ct_raw.shape))}
        elif model_type == "m4_rectodino":
            rad_t = None
            if radial_zyx is not None:
                rad_t = torch.from_numpy(radial_zyx.astype(np.float32)).unsqueeze(0).to(device)
            out = model(ct_norm, dino_tokens=tokens, radial_zyx=rad_t)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
    return torch.sigmoid(out["ink_logits"][0, 0].float()).cpu().numpy().astype(np.float32)


def plot_shootout_metrics(summary: dict[str, Any], out_path: Path) -> None:
    """Render 220-DPI publication-grade grouped bar chart with zero text overlap."""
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
        ("neighbor_bleed_ratio", "Neighbor-Sheet Bleed Ratio\n(lower better)", 1.38),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=220)
    x = np.arange(len(scrolls))
    width = min(0.78 / max(1, len(models)), 0.22)

    for ax, (mkey, title, head_mult) in zip(axes, metrics):
        max_val = 0.1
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
                width=width * 0.92,
                color=PALETTE.get(mname, "#444444"),
                edgecolor="white",
                linewidth=0.6,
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
                        fontsize=7,
                        color="#222222",
                    )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(scrolls, fontsize=8.5, rotation=12, ha="right")
        ax.set_ylim(0.0, max_val * head_mult)
        ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(4, len(models)),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Leave-One-Scroll-Out Shootout on Unseen Native 8.64-9.36 um Scrolls",
        fontsize=12,
        fontweight="bold",
        y=1.08,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.1 * nrows), dpi=220, squeeze=False)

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
            ax.set_title(mname.replace("_", " "), fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_markdown_table(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Leave-One-Scroll-Out Shootout Results",
        "",
        "| Model | Overall ROC-AUC | Overall PR-AUC | Overall Bleed Ratio | Per-Scroll ROC-AUC |",
        "|---|---:|---:|---:|---|",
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
        lines.append(f"| `{mname}` | {roc} | {pr} | {bl} | {per} |")
    out_path.write_text("\n".join(lines) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--m1-stos-ckpt", type=Path, default=None)
    parser.add_argument("--m2-ckpt", type=Path, default=None)
    parser.add_argument("--m3-ckpt", type=Path, default=None)
    parser.add_argument("--m4-ckpt", type=Path, default=None)
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dummy-dino", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    val_records = [r for r in manifest["crops"] if r["split"] == "val_unseen"]
    if not val_records:
        raise ValueError("No val_unseen crops found in manifest.json")

    models_to_run: dict[str, tuple[str, Any]] = {}
    need_dino = False
    if args.m1_stos_ckpt and args.villa_dir:
        models_to_run["M1_stos_zero_shot"] = ("m1", _load_stos_m1(args.m1_stos_ckpt, args.villa_dir, device))
    if args.m2_ckpt:
        models_to_run["M2_dino_probe"] = _load_ink3d_ckpt(args.m2_ckpt, device)
        need_dino = True
    if args.m3_ckpt:
        models_to_run["M3_resunet"] = _load_ink3d_ckpt(args.m3_ckpt, device)
    if args.m4_ckpt:
        models_to_run["M4_rectodino"] = _load_ink3d_ckpt(args.m4_ckpt, device)
        need_dino = True

    if not models_to_run:
        raise ValueError("No model checkpoints provided for evaluation.")

    dino_extractor = None
    if need_dino:
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=480).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required for M2/M4 eval")
            dino_extractor = DinoVolFeatureExtractor(args.dino_ckpt, args.villa_dir, frozen=True, device=device)

    stats: dict[str, dict[str, Any]] = {
        m: {"y": [], "s": [], "bleed": [], "by_scroll": {}} for m in models_to_run
    }
    examples_by_scroll: dict[str, dict[str, Any]] = {}

    for rec in val_records:
        scroll = rec["scroll"]
        with np.load(args.cache_dir / rec["path"]) as data:
            ct_raw = data["ct"]
            lbl = data["label_map"]
            rad = data["radial_zyx"] if "radial_zyx" in data.files else None

        pos = lbl == LABEL_INK
        neg = (lbl == LABEL_NO_INK) | (lbl == LABEL_VERSO) | (lbl == LABEL_VERSO_FIBRE) | (lbl == LABEL_AIR)
        mask = pos | neg
        y_crop = pos[mask].astype(np.int8)

        preds_this_crop: dict[str, np.ndarray] = {}
        for mname, (mtype, mobj) in models_to_run.items():
            if mtype == "m1":
                prob = _predict_stos_m1(mobj, ct_raw, float(rec["voxel_size_um"]), device)
            else:
                prob = _predict_ink3d(mtype, mobj, ct_raw, rad, dino_extractor=dino_extractor, device=device)
            preds_this_crop[mname] = prob

            s_crop = prob[mask].astype(np.float32)
            bleed = compute_neighbor_bleed_ratio(ct_raw, prob, lbl)
            st = stats[mname]
            st["y"].append(y_crop)
            st["s"].append(s_crop)
            if math.isfinite(bleed):
                st["bleed"].append(bleed)
            sc_st = st["by_scroll"].setdefault(scroll, {"y": [], "s": [], "bleed": []})
            sc_st["y"].append(y_crop)
            sc_st["s"].append(s_crop)
            if math.isfinite(bleed):
                sc_st["bleed"].append(bleed)

        # Keep the slice with the most ink voxels per unseen scroll for qualitative overlays
        ink_per_z = pos.sum(axis=(1, 2))
        best_z = int(np.argmax(ink_per_z))
        if int(ink_per_z[best_z]) > 0:
            prev = examples_by_scroll.get(scroll)
            if prev is None or int(ink_per_z[best_z]) > prev["n_ink"]:
                examples_by_scroll[scroll] = {
                    "scroll": scroll,
                    "z_local": best_z,
                    "n_ink": int(ink_per_z[best_z]),
                    "ct_slice": ct_raw[best_z].copy(),
                    "ink_yx": np.argwhere(pos[best_z]),
                    "neg_yx": np.argwhere(neg[best_z]),
                    "preds": {m: p[best_z].copy() for m, p in preds_this_crop.items()},
                }

    summary: dict[str, Any] = {"n_val_crops": len(val_records), "models": {}}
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
                "n_pos": int((ys == 1).sum()),
                "n_neg": int((ys == 0).sum()),
            }
        summary["models"][mname] = {
            "overall": {
                "roc_auc": compute_roc_auc(y_all, s_all),
                "pr_auc": compute_pr_auc(y_all, s_all),
                "neighbor_bleed_ratio": float(np.mean(st["bleed"])) if st["bleed"] else float("nan"),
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
        plot_qualitative_overlays(ordered_ex, list(models_to_run.keys()), args.out_dir / "shootout_qualitative_overlays.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
