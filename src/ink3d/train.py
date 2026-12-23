"""A100 bf16 trainer for M2 (DINO probe), M3 (ResUNet), M4 (RectoDINO-3D), and M5 (RectoDINO-v2)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .dinovol_adapter import DinoVolFeatureExtractor, DummyDinoExtractor, robust_normalize_ct_3d
from .guards import assert_training_region_allowed
from .losses import (
    LABEL_AIR,
    LABEL_IGNORE,
    LABEL_INK,
    LABEL_NO_INK,
    LABEL_VERSO,
    LABEL_VERSO_FIBRE,
    ScribbleInkLoss,
)
from .models import DinoLinearProbe3D, RectoDINO3D, RectoDINOv2, ResUNet3D


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_raw = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y_raw.ravel().shape != s.shape:
        raise ValueError(f"y_true shape {y_raw.ravel().shape} != y_score shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite prediction scores are not allowed in _compute_roc_auc_fast")
    if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
        raise ValueError("Non-finite labels are not allowed in _compute_roc_auc_fast")
    if not np.isin(y_raw, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels {0, 1}")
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
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def mine_conservative_air_mask(ct_raw: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    """Identify high-confidence empty air-cavity voxels strictly inside unlabeled regions.

    Uses ``ct > 0`` and ``ct <= min(p05, 0.5 * median_nz)`` so dark background cavities
    are caught without touching papyrus fibers or masked-out zero borders.
    """
    nz_mask = ct_raw > 0
    if int(nz_mask.sum()) < 1000:
        return np.zeros(ct_raw.shape, dtype=bool)
    nz_vals = ct_raw[nz_mask]
    sample = nz_vals[:: max(1, nz_vals.size // 50_000)]
    p05 = float(np.percentile(sample, 5.0))
    med = float(np.median(sample))
    thresh = min(p05, 0.5 * med)
    if thresh <= 0.0:
        return np.zeros(ct_raw.shape, dtype=bool)
    return (ct_raw > 0) & (ct_raw <= thresh) & (label_map == LABEL_IGNORE)


def inject_air_negatives(
    ct_raw: np.ndarray,
    label_map: np.ndarray,
    *,
    max_air_samples: int = 512,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a copy of ``label_map`` with conservative dark CT-air voxels labeled ``LABEL_AIR``."""
    out = label_map.copy()
    cand_mask = mine_conservative_air_mask(ct_raw, out)
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return out
    if cand_idx.size > max_air_samples:
        gen = rng if rng is not None else np.random.default_rng()
        cand_idx = gen.choice(cand_idx, size=max_air_samples, replace=False)
    out.reshape(-1)[cand_idx] = LABEL_AIR
    return out


def build_aux_sheet_label_map(
    ct_raw: np.ndarray,
    label_map: np.ndarray,
    *,
    max_air_samples: int = 256,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Copy ground-truth labels and optionally add conservative CT-air voxels for ``sheet_head`` only."""
    sheet_lbl = label_map.copy()
    if int((sheet_lbl == LABEL_AIR).sum()) >= 32:
        return sheet_lbl

    nz_mask = ct_raw > 0
    if int(nz_mask.sum()) < 1000:
        return sheet_lbl
    nz_vals = ct_raw[nz_mask]
    p05 = float(np.percentile(nz_vals[:: max(1, nz_vals.size // 50_000)], 5.0))
    cand_mask = (ct_raw > 0) & (ct_raw <= p05) & (sheet_lbl == LABEL_IGNORE)
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return sheet_lbl

    if cand_idx.size > max_air_samples:
        gen = rng if rng is not None else np.random.default_rng(0)
        cand_idx = gen.choice(cand_idx, size=max_air_samples, replace=False)
    sheet_lbl.reshape(-1)[cand_idx] = LABEL_AIR
    return sheet_lbl


def apply_3d_spatial_aug(
    ct: np.ndarray,
    label_map: np.ndarray,
    radial_zyx: np.ndarray | None,
    *,
    k_rot: int,
    flip_z: bool,
    flip_y: bool,
    flip_x: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply consistent 3D rot90 (YX plane) and flips to CT, labels, and radial vector field."""
    ct_o = np.rot90(ct, k=k_rot, axes=(1, 2))
    lbl_o = np.rot90(label_map, k=k_rot, axes=(1, 2))
    rad_o = None
    if radial_zyx is not None:
        rad_o = np.rot90(radial_zyx, k=k_rot, axes=(2, 3)).copy()
        for _ in range(k_rot % 4):
            ry = rad_o[1].copy()
            rx = rad_o[2].copy()
            rad_o[1] = -rx
            rad_o[2] = ry

    if flip_z:
        ct_o = ct_o[::-1, :, :]
        lbl_o = lbl_o[::-1, :, :]
        if rad_o is not None:
            rad_o = rad_o[:, ::-1, :, :].copy()
            rad_o[0] = -rad_o[0]
    if flip_y:
        ct_o = ct_o[:, ::-1, :]
        lbl_o = lbl_o[:, ::-1, :]
        if rad_o is not None:
            rad_o = rad_o[:, :, ::-1, :].copy()
            rad_o[1] = -rad_o[1]
    if flip_x:
        ct_o = ct_o[:, :, ::-1]
        lbl_o = lbl_o[:, :, ::-1]
        if rad_o is not None:
            rad_o = rad_o[:, :, :, ::-1].copy()
            rad_o[2] = -rad_o[2]

    return (
        np.ascontiguousarray(ct_o),
        np.ascontiguousarray(lbl_o),
        None if rad_o is None else np.ascontiguousarray(rad_o),
    )


def compute_physics_balanced_weights(records: list[dict[str, Any]], *, include_val_scrolls: bool) -> list[float]:
    """Assign per-sample weights so GP-physics (113-116 keV) and verso-rich scrolls balance."""
    if include_val_scrolls:
        # High-energy GP-matched scrolls: 55%, verso-rich PHerc1667: 30%, PHercParis4: 15%
        target_shares = {
            "high_kev": 0.55,
            "verso": 0.30,
            "paris4": 0.15,
        }
    else:
        # Train split only: PHerc0139+PHerc0500P2: 50%, PHerc1667: 35%, PHercParis4: 15%
        target_shares = {
            "high_kev": 0.50,
            "verso": 0.35,
            "paris4": 0.15,
        }

    def _group(rec: dict[str, Any]) -> str:
        if rec["scroll"] == "PHerc1667":
            return "verso"
        if rec["scroll"] == "PHercParis4":
            return "paris4"
        return "high_kev"

    groups = [_group(r) for r in records]
    counts: dict[str, int] = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1

    present_sum = sum(target_shares[g] for g in counts)
    weights: list[float] = []
    for g in groups:
        share = target_shares[g] / max(present_sum, 1e-9)
        weights.append(share / float(counts[g]))
    return weights


class CropDataset3D(Dataset):
    """Loads compact native 8.64-9.60 um `.npz` crops with optional RAM preloading."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str | tuple[str, ...],
        *,
        augment: bool = False,
        mine_air_negatives: bool = False,
        ram_cache: bool = False,
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        allowed_splits = (split,) if isinstance(split, str) else tuple(split)
        self.records = [r for r in manifest["crops"] if r["split"] in allowed_splits]
        if not self.records:
            raise ValueError(f"No crops found for split={allowed_splits!r} in {manifest_path}")
        # Fail-closed competition compliance check on every crop record loaded for training
        for rec in self.records:
            if "origin_zyx" in rec and "shape_zyx" in rec:
                z0 = int(rec["origin_zyx"][0])
                d_len = int(rec["shape_zyx"][0])
                assert_training_region_allowed(str(rec["scroll"]), z0, z0 + d_len)
            else:
                assert_training_region_allowed(str(rec["scroll"]), 0, 10**9)
        self.augment = bool(augment)
        self.mine_air_negatives = bool(mine_air_negatives)
        self.ram_cache = bool(ram_cache)
        self.seed = int(seed)
        self._cached_items: list[dict[str, Any]] | None = None

        if self.ram_cache:
            t0 = time.time()
            items: list[dict[str, Any]] = []
            total_bytes = 0
            for rec in self.records:
                with np.load(self.cache_dir / rec["path"]) as data:
                    entry: dict[str, Any] = {
                        "ct": np.array(data["ct"], copy=True),
                        "label_map": np.array(data["label_map"], copy=True),
                        "has_radial": "radial_zyx" in data.files,
                        "radial_zyx": np.array(data["radial_zyx"], copy=True) if "radial_zyx" in data.files else None,
                        "variants": {
                            k: np.array(data[k], copy=True)
                            for k in data.files
                            if k.startswith("ct_pag")
                        },
                    }
                total_bytes += entry["ct"].nbytes + entry["label_map"].nbytes
                if entry["radial_zyx"] is not None:
                    total_bytes += entry["radial_zyx"].nbytes
                for v in entry["variants"].values():
                    total_bytes += v.nbytes
                items.append(entry)
            self._cached_items = items
            print(
                f"RAM-cached {len(items)} crops for split={allowed_splits} "
                f"({total_bytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if self._cached_items is not None:
            item = self._cached_items[idx]
            variants = item["variants"]
            if self.augment and variants and random.random() < 0.35:
                ct = variants[random.choice(list(variants.keys()))].astype(np.float32, copy=True)
            else:
                ct = item["ct"].astype(np.float32, copy=True)
            label_map = item["label_map"].astype(np.int64, copy=True)
            has_radial = bool(item["has_radial"])
            radial = (
                item["radial_zyx"].astype(np.float32, copy=True)
                if has_radial and item["radial_zyx"] is not None
                else np.zeros((3, *ct.shape), dtype=np.float32)
            )
        else:
            npz_path = self.cache_dir / rec["path"]
            with np.load(npz_path) as data:
                ct_key = "ct"
                if self.augment:
                    variant_keys = [k for k in data.files if k.startswith("ct_pag")]
                    if variant_keys and random.random() < 0.35:
                        ct_key = random.choice(variant_keys)
                ct = data[ct_key].astype(np.float32)
                label_map = data["label_map"].astype(np.int64)
                has_radial = "radial_zyx" in data.files
                radial = (
                    data["radial_zyx"].astype(np.float32)
                    if has_radial
                    else np.zeros((3, *ct.shape), dtype=np.float32)
                )

        if self.augment:
            ct, label_map, radial = apply_3d_spatial_aug(
                ct,
                label_map,
                radial,
                k_rot=random.randint(0, 3),
                flip_z=random.random() < 0.5,
                flip_y=random.random() < 0.5,
                flip_x=random.random() < 0.5,
            )
            nz = ct > 0
            if bool(nz.any()):
                cmax = float(ct.max())
                max_val = 65535.0 if cmax > 255.5 else (255.0 if cmax > 1.5 else 1.0)
                x = ct / max_val
                if random.random() < 0.7:
                    gamma = math.exp(random.uniform(-0.25, 0.25))
                    scale = random.uniform(0.85, 1.15)
                    shift = random.uniform(-0.04, 0.04)
                    x_nz = np.clip(x[nz], 1e-6, 1.0)
                    x_nz = np.clip((x_nz**gamma) * scale + shift, 1e-5, 1.0)
                    x[nz] = x_nz
                if random.random() < 0.5:
                    noise_std = random.uniform(0.005, 0.025)
                    x[nz] = np.clip(
                        x[nz] + np.random.normal(0.0, noise_std, size=int(nz.sum())).astype(np.float32),
                        1e-5,
                        1.0,
                    )
                ct = x * max_val

        if self.mine_air_negatives:
            label_map = inject_air_negatives(ct, label_map, max_air_samples=512)
            sheet_label_map = label_map
        else:
            sheet_label_map = build_aux_sheet_label_map(ct, label_map)

        ct_norm = robust_normalize_ct_3d(torch.from_numpy(ct)).unsqueeze(0)
        return {
            "ct": ct_norm,
            "label_map": torch.from_numpy(label_map),
            "sheet_label_map": torch.from_numpy(sheet_label_map),
            "radial_zyx": torch.from_numpy(radial),
            "has_radial": torch.tensor(bool(has_radial), dtype=torch.bool),
            "scroll": rec["scroll"],
            "path": rec["path"],
        }


def build_ink_model(
    model_type: str,
    *,
    dino_dim: int = 480,
    dino_skip_channels: tuple[int, ...] = (32, 64, 128),
    widths: tuple[int, int, int, int] = (24, 48, 96, 160),
    dropout_p: float = 0.0,
    radial_dropout_p: float = 0.30,
) -> nn.Module:
    if model_type == "m2_dino_probe":
        return DinoLinearProbe3D(dino_dim=dino_dim, hidden_dim=128)
    if model_type == "m3_resunet":
        return ResUNet3D(in_channels=1, widths=widths)
    if model_type == "m4_rectodino":
        return RectoDINO3D(
            ct_channels=1,
            radial_channels=3,
            dino_dim=dino_dim,
            widths=widths,
            radial_dropout_p=radial_dropout_p,
        )
    if model_type == "m5_rectodino_v2":
        return RectoDINOv2(
            ct_channels=1,
            radial_channels=3,
            dino_dim=dino_dim,
            dino_skip_channels=dino_skip_channels,
            widths=widths,
            dropout_p=dropout_p,
            radial_dropout_p=radial_dropout_p,
        )
    raise ValueError(f"Unknown model_type={model_type!r}")


def forward_model_batch(
    model_type: str,
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device,
    dino_extractor: nn.Module | None,
) -> dict[str, torch.Tensor]:
    ct = batch["ct"].to(device, non_blocking=True)
    if model_type == "m3_resunet":
        return model(ct)

    if dino_extractor is None:
        raise ValueError(f"{model_type} requires a dino_extractor")

    if model_type == "m5_rectodino_v2":
        ms = dino_extractor.forward_multiscale(ct, already_normalized=True)
        rad = batch["radial_zyx"].to(device, non_blocking=True)
        has_rad = batch["has_radial"].to(device, non_blocking=True).view(-1, 1, 1, 1, 1).to(rad.dtype)
        rad = rad * has_rad
        return model(
            ct,
            dino_tokens=ms["tokens"],
            dino_skips=ms["skips"],
            radial_zyx=rad,
        )

    tokens = dino_extractor(ct, already_normalized=True)
    if model_type == "m2_dino_probe":
        logits = model(tokens, target_shape_dhw=tuple(int(v) for v in ct.shape[2:]))
        return {"ink_logits": logits}

    if model_type == "m4_rectodino":
        rad = batch["radial_zyx"].to(device, non_blocking=True)
        has_rad = batch["has_radial"].to(device, non_blocking=True).view(-1, 1, 1, 1, 1).to(rad.dtype)
        rad = rad * has_rad
        return model(ct, dino_tokens=tokens, radial_zyx=rad)

    raise ValueError(f"Unknown model_type={model_type!r}")


def _extract_trainable_dino_state(dino_extractor: nn.Module | None) -> dict[str, torch.Tensor] | None:
    if dino_extractor is None or not hasattr(dino_extractor, "backbone"):
        return None
    trainable_names = {
        name for name, p in dino_extractor.backbone.named_parameters() if p.requires_grad
    }
    if not trainable_names:
        return None
    sd = dino_extractor.backbone.state_dict()
    return {k: v.detach().cpu() for k, v in sd.items() if k in trainable_names}


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _save_ckpt_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_epoch(
    model_type: str,
    model: nn.Module,
    loader: DataLoader,
    criterion: ScribbleInkLoss,
    *,
    device: torch.device,
    dino_extractor: nn.Module | None,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    if dino_extractor is not None:
        dino_extractor.eval()
    losses: list[float] = []
    all_y: list[np.ndarray] = []
    all_s: list[np.ndarray] = []

    for batch in loader:
        lbl = batch["label_map"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = forward_model_batch(
                model_type, model, batch, device=device, dino_extractor=dino_extractor
            )
            loss_dict = criterion(
                out["ink_logits"],
                lbl,
                sheet_logits=out.get("sheet_logits"),
            )
        losses.append(float(loss_dict["total_loss"].item()))

        probs = torch.sigmoid(out["ink_logits"][:, 0].float()).cpu().numpy()
        y_np = lbl.cpu().numpy()
        pos = y_np == LABEL_INK
        neg = (
            (y_np == LABEL_NO_INK)
            | (y_np == LABEL_VERSO)
            | (y_np == LABEL_VERSO_FIBRE)
            | (y_np == LABEL_AIR)
        )
        mask = pos | neg
        if bool(mask.any()):
            all_y.append(pos[mask].astype(np.int8))
            all_s.append(probs[mask].astype(np.float32))

    auc = _compute_roc_auc_fast(np.concatenate(all_y), np.concatenate(all_s)) if all_y else float("nan")
    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_roc_auc": float(auc),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=["m2_dino_probe", "m3_resunet", "m4_rectodino", "m5_rectodino_v2"],
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None, help="Warm-start model weights from checkpoint")
    parser.add_argument("--dummy-dino", action="store_true", help="Use lightweight dummy DINO for testing")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dino-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bleed-weight", type=float, default=0.50)
    parser.add_argument("--air-bleed-weight", type=float, default=0.0)
    parser.add_argument("--sheet-aux-weight", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--unfreeze-dino-last-n", type=int, default=0)
    parser.add_argument("--widths", type=int, nargs=4, default=None)
    parser.add_argument("--ram-cache", action="store_true")
    parser.add_argument("--mine-air-negatives", action="store_true")
    parser.add_argument("--physics-balanced", action="store_true")
    parser.add_argument("--train-all-scrolls", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = _select_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    widths = tuple(int(w) for w in args.widths) if args.widths else (
        (32, 64, 128, 192) if args.model == "m5_rectodino_v2" else (24, 48, 96, 160)
    )
    dropout_p = float(args.dropout) if args.dropout is not None else (
        0.15 if args.model == "m5_rectodino_v2" else 0.0
    )

    dino_extractor: nn.Module | None = None
    dino_dim = 480
    dino_skip_channels: tuple[int, ...] = (32, 64, 128)
    unfreeze_n = int(args.unfreeze_dino_last_n)
    if args.model in ("m2_dino_probe", "m4_rectodino", "m5_rectodino_v2"):
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=dino_dim, skip_channels=dino_skip_channels).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required unless --dummy-dino is set")
            dino_extractor = DinoVolFeatureExtractor(
                args.dino_ckpt,
                args.villa_dir,
                frozen=(unfreeze_n <= 0),
                unfreeze_last_n=unfreeze_n,
                device=device,
            )
            dino_dim = int(dino_extractor.embed_dim)
            dino_skip_channels = tuple(int(c) for c in getattr(dino_extractor, "skip_channels", ()))
        print(
            f"Loaded DINO extractor: embed_dim={dino_dim} skips={dino_skip_channels} "
            f"unfreeze_last_n={unfreeze_n} dummy={args.dummy_dino}",
            flush=True,
        )

    model = build_ink_model(
        args.model,
        dino_dim=dino_dim,
        dino_skip_channels=dino_skip_channels,
        widths=widths,  # type: ignore[arg-type]
        dropout_p=dropout_p,
    ).to(device)

    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        dino_sd = init_ckpt.get("dino_unfrozen_state_dict")
        if dino_sd and dino_extractor is not None and hasattr(dino_extractor, "backbone"):
            dino_extractor.backbone.load_state_dict(dino_sd, strict=False)
        print(f"Warm-started weights from {args.init_from}", flush=True)

    criterion = ScribbleInkLoss(
        bleed_weight=float(args.bleed_weight),
        air_bleed_weight=float(args.air_bleed_weight),
        sheet_aux_weight=float(args.sheet_aux_weight),
        label_smoothing=float(args.label_smoothing),
    )

    param_groups: list[dict[str, Any]] = [
        {"params": list(model.parameters()), "lr": float(args.lr), "weight_decay": float(args.weight_decay)}
    ]
    if dino_extractor is not None and unfreeze_n > 0:
        dino_params = [p for p in dino_extractor.parameters() if p.requires_grad]
        if dino_params:
            param_groups.append(
                {"params": dino_params, "lr": float(args.dino_lr), "weight_decay": float(args.weight_decay)}
            )
            print(f"Added {len(dino_params)} trainable DINOVOL tensors at lr={args.dino_lr:.2e}", flush=True)

    optimizer = torch.optim.AdamW(param_groups)
    warmup_epochs = max(1, min(3, args.epochs // 8))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ema_decay = float(args.ema_decay)
    ema_model: nn.Module | None = None
    if ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    train_split: str | tuple[str, ...] = ("train", "val_unseen") if args.train_all_scrolls else "train"
    train_ds = CropDataset3D(
        args.cache_dir,
        train_split,
        augment=True,
        mine_air_negatives=bool(args.mine_air_negatives),
        ram_cache=bool(args.ram_cache),
        seed=args.seed,
    )
    if args.physics_balanced:
        sample_weights = compute_physics_balanced_weights(
            train_ds.records, include_val_scrolls=bool(args.train_all_scrolls)
        )
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

    val_loader: DataLoader | None = None
    if not args.train_all_scrolls:
        val_ds = CropDataset3D(
            args.cache_dir,
            "val_unseen",
            augment=False,
            mine_air_negatives=False,
            ram_cache=bool(args.ram_cache),
            seed=args.seed,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(1, args.batch_size),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"
    history_path = args.out_dir / "history.jsonl"

    start_epoch = 0
    best_score = -1e9
    if args.resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if ema_model is not None and "ema_state_dict" in ckpt:
            ema_model.load_state_dict(ckpt["ema_state_dict"])
        dino_sd = ckpt.get("dino_unfrozen_state_dict")
        if dino_sd and dino_extractor is not None and hasattr(dino_extractor, "backbone"):
            dino_extractor.backbone.load_state_dict(dino_sd, strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1e9))
        print(f"Resumed {args.model} from epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    grad_accum = max(1, int(args.grad_accum))
    print(
        f"Training {args.model} device={device} bf16={use_bf16} train_crops={len(train_ds)} "
        f"epochs={args.epochs} bs={args.batch_size}x{grad_accum} ram_cache={args.ram_cache} "
        f"air_mine={args.mine_air_negatives} phys_bal={args.physics_balanced} ema={ema_decay} "
        f"all_scrolls={args.train_all_scrolls}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        if dino_extractor is not None and unfreeze_n > 0:
            dino_extractor.train()
        running_loss: list[float] = []
        running_bleed: list[float] = []
        running_air: list[float] = []
        running_sheet: list[float] = []

        optimizer.zero_grad(set_to_none=True)
        n_steps = len(train_loader)
        for step_idx, batch in enumerate(train_loader):
            lbl = batch["label_map"].to(device, non_blocking=True)
            sheet_lbl = batch["sheet_label_map"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = forward_model_batch(
                    args.model, model, batch, device=device, dino_extractor=dino_extractor
                )
                loss_ink = criterion(out["ink_logits"], lbl, sheet_logits=None)
                if "sheet_logits" in out and args.sheet_aux_weight > 0.0:
                    loss_sheet = criterion(
                        out["ink_logits"].detach(), sheet_lbl, sheet_logits=out["sheet_logits"]
                    )["sheet_loss"]
                else:
                    loss_sheet = loss_ink["sheet_loss"]
                loss = loss_ink["total_loss"] + float(args.sheet_aux_weight) * loss_sheet
                loss_scaled = loss / float(grad_accum)

            loss_scaled.backward()
            should_step = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == n_steps)
            if should_step:
                all_trainable = [p for g in param_groups for p in g["params"] if p.grad is not None]
                if all_trainable:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema_model is not None:
                    _update_ema(ema_model, model, ema_decay)

            running_loss.append(float(loss.item()))
            running_bleed.append(float(loss_ink["bleed_loss"].item()))
            running_air.append(float(loss_ink["air_bleed_loss"].item()))
            running_sheet.append(float(loss_sheet.item()))

        scheduler.step()
        eval_model = ema_model if ema_model is not None else model
        if val_loader is not None:
            val_metrics = evaluate_epoch(
                args.model,
                eval_model,
                val_loader,
                criterion,
                device=device,
                dino_extractor=dino_extractor,
                use_bf16=use_bf16,
            )
        else:
            val_metrics = {"val_loss": float("nan"), "val_roc_auc": float("nan")}

        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(np.mean(running_loss)) if running_loss else float("nan"),
            "train_bleed": float(np.mean(running_bleed)) if running_bleed else float("nan"),
            "train_air_bleed": float(np.mean(running_air)) if running_air else float("nan"),
            "train_sheet": float(np.mean(running_sheet)) if running_sheet else float("nan"),
            "val_loss": val_metrics["val_loss"],
            "val_roc_auc": val_metrics["val_roc_auc"],
            "wall_s": round(dt, 2),
        }
        with history_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

        dino_unfrozen_sd = _extract_trainable_dino_state(dino_extractor)
        best_payload: dict[str, Any] = {
            "model_type": args.model,
            "dino_dim": int(dino_dim),
            "dino_skip_channels": list(dino_skip_channels),
            "widths": list(widths),
            "dropout_p": float(dropout_p),
            "epoch": epoch,
            "best_score": best_score,
            "val_roc_auc": row["val_roc_auc"],
            "val_loss": row["val_loss"],
            "model_state_dict": eval_model.state_dict(),
        }
        if dino_unfrozen_sd is not None:
            best_payload["dino_unfrozen_state_dict"] = dino_unfrozen_sd

        if val_loader is not None:
            score = row["val_roc_auc"] if math.isfinite(row["val_roc_auc"]) else -row["val_loss"]
            if score > best_score:
                best_score = score
                best_payload["best_score"] = best_score
                _save_ckpt_atomic(best_path, best_payload)
        else:
            _save_ckpt_atomic(best_path, best_payload)

        latest_payload: dict[str, Any] = {
            "model_type": args.model,
            "dino_dim": int(dino_dim),
            "dino_skip_channels": list(dino_skip_channels),
            "widths": list(widths),
            "dropout_p": float(dropout_p),
            "epoch": epoch,
            "best_score": best_score,
            "val_roc_auc": row["val_roc_auc"],
            "val_loss": row["val_loss"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if ema_model is not None:
            latest_payload["ema_state_dict"] = ema_model.state_dict()
        if dino_unfrozen_sd is not None:
            latest_payload["dino_unfrozen_state_dict"] = dino_unfrozen_sd
        _save_ckpt_atomic(latest_path, latest_payload)

        print(
            f"[{args.model}] epoch={epoch + 1:02d}/{args.epochs} "
            f"train_loss={row['train_loss']:.4f} air={row['train_air_bleed']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_roc_auc={row['val_roc_auc']:.4f} "
            f"lr={row['lr']:.2e} ({dt:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
