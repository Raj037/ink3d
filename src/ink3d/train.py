"""A100 bf16 trainer for M2 (DINO probe), M3 (stride=1 3D ResUNet), and M4 (RectoDINO-3D)."""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset

from .dinovol_adapter import DinoVolFeatureExtractor, DummyDinoExtractor, robust_normalize_ct_3d
from .losses import (
    LABEL_AIR,
    LABEL_IGNORE,
    LABEL_INK,
    LABEL_NO_INK,
    LABEL_VERSO,
    LABEL_VERSO_FIBRE,
    ScribbleInkLoss,
)
from .models import DinoLinearProbe3D, RectoDINO3D, ResUNet3D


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
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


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
    """Apply consistent 3D rot90 (YX plane) and flips to CT, labels, and radial vector field.

    ``radial_zyx`` stores ``[r_z, r_y, r_x]`` unit vectors (``(3, D, H, W)``). Rotating CCW by
    ``90°`` in ``(Y, X)`` (``np.rot90(..., k=1, axes=(1, 2))``) maps ``(y, x) -> (-x, y)`` so
    ``(r_y, r_x) -> (-r_x, r_y)``.
    """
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


class CropDataset3D(Dataset):
    """Loads compact native 8.64-9.60 um `.npz` crops from ``manifest.json``."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        self.records = [r for r in manifest["crops"] if r["split"] == split]
        if not self.records:
            raise ValueError(f"No crops found for split={split!r} in {manifest_path}")
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        npz_path = self.cache_dir / rec["path"]
        with np.load(npz_path) as data:
            ct_key = "ct"
            if self.augment:
                variants = [k for k in data.files if k.startswith("ct_pag")]
                if variants and random.random() < 0.35:
                    ct_key = random.choice(variants)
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
            # Intensity / phase-contrast domain randomization on nonzero voxels only
            nz = ct > 0
            if bool(nz.any()):
                max_val = 255.0 if float(ct.max()) > 1.5 else 1.0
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
                    x[nz] = np.clip(x[nz] + np.random.normal(0.0, noise_std, size=int(nz.sum())).astype(np.float32), 1e-5, 1.0)
                ct = x * max_val

        sheet_label_map = build_aux_sheet_label_map(ct, label_map)
        ct_norm = robust_normalize_ct_3d(torch.from_numpy(ct)).unsqueeze(0)  # (1, D, H, W)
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
    widths: tuple[int, int, int, int] = (24, 48, 96, 160),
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
        neg = (y_np == LABEL_NO_INK) | (y_np == LABEL_VERSO) | (y_np == LABEL_VERSO_FIBRE) | (y_np == LABEL_AIR)
        mask = pos | neg
        if bool(mask.any()):
            all_y.append(pos[mask].astype(np.int8))
            all_s.append(probs[mask].astype(np.float32))

    if all_y:
        auc = _compute_roc_auc_fast(np.concatenate(all_y), np.concatenate(all_s))
    else:
        auc = float("nan")
    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_roc_auc": float(auc),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["m2_dino_probe", "m3_resunet", "m4_rectodino"])
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dummy-dino", action="store_true", help="Use lightweight dummy DINO for testing")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bleed-weight", type=float, default=0.50)
    parser.add_argument("--sheet-aux-weight", type=float, default=0.25)
    parser.add_argument("--widths", type=int, nargs=4, default=[24, 48, 96, 160])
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

    dino_extractor: nn.Module | None = None
    dino_dim = 480
    if args.model in ("m2_dino_probe", "m4_rectodino"):
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=dino_dim).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required unless --dummy-dino is set")
            dino_extractor = DinoVolFeatureExtractor(
                args.dino_ckpt,
                args.villa_dir,
                frozen=True,
                device=device,
            )
            dino_dim = int(dino_extractor.embed_dim)
        print(f"Loaded DINO extractor: embed_dim={dino_dim} dummy={args.dummy_dino}", flush=True)

    widths = tuple(int(w) for w in args.widths)
    model = build_ink_model(args.model, dino_dim=dino_dim, widths=widths).to(device)  # type: ignore[arg-type]
    criterion = ScribbleInkLoss(
        bleed_weight=float(args.bleed_weight),
        sheet_aux_weight=float(args.sheet_aux_weight),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    warmup_epochs = max(1, min(3, args.epochs // 8))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_ds = CropDataset3D(args.cache_dir, "train", augment=True, seed=args.seed)
    val_ds = CropDataset3D(args.cache_dir, "val_unseen", augment=False, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"
    history_path = args.out_dir / "history.jsonl"

    start_epoch = 0
    best_score = -1.0
    if args.resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"Resumed {args.model} from epoch {start_epoch} (best_val_auc={best_score:.4f})", flush=True)

    print(
        f"Training {args.model} on device={device} bf16={use_bf16} "
        f"train_crops={len(train_ds)} val_unseen_crops={len(val_ds)} epochs={args.epochs}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        running_loss: list[float] = []
        running_bleed: list[float] = []
        running_sheet: list[float] = []

        for batch in train_loader:
            lbl = batch["label_map"].to(device, non_blocking=True)
            sheet_lbl = batch["sheet_label_map"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = forward_model_batch(
                    args.model, model, batch, device=device, dino_extractor=dino_extractor
                )
                loss_ink = criterion(out["ink_logits"], lbl, sheet_logits=None)
                if "sheet_logits" in out and args.sheet_aux_weight > 0.0:
                    loss_sheet = criterion(out["ink_logits"].detach(), sheet_lbl, sheet_logits=out["sheet_logits"])["sheet_loss"]
                else:
                    loss_sheet = loss_ink["sheet_loss"]
                loss = loss_ink["total_loss"] + float(args.sheet_aux_weight) * loss_sheet

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss.append(float(loss.item()))
            running_bleed.append(float(loss_ink["bleed_loss"].item()))
            running_sheet.append(float(loss_sheet.item()))

        scheduler.step()
        val_metrics = evaluate_epoch(
            args.model,
            model,
            val_loader,
            criterion,
            device=device,
            dino_extractor=dino_extractor,
            use_bf16=use_bf16,
        )
        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(np.mean(running_loss)) if running_loss else float("nan"),
            "train_bleed": float(np.mean(running_bleed)) if running_bleed else float("nan"),
            "train_sheet": float(np.mean(running_sheet)) if running_sheet else float("nan"),
            "val_loss": val_metrics["val_loss"],
            "val_roc_auc": val_metrics["val_roc_auc"],
            "wall_s": round(dt, 2),
        }
        with history_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

        ckpt_payload = {
            "model_type": args.model,
            "dino_dim": int(dino_dim),
            "widths": list(widths),
            "epoch": epoch,
            "best_score": best_score,
            "val_roc_auc": row["val_roc_auc"],
            "val_loss": row["val_loss"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        score = row["val_roc_auc"] if math.isfinite(row["val_roc_auc"]) else -row["val_loss"]
        if score > best_score:
            best_score = score
            ckpt_payload["best_score"] = best_score
            _save_ckpt_atomic(best_path, ckpt_payload)
        _save_ckpt_atomic(latest_path, ckpt_payload)

        print(
            f"[{args.model}] epoch={epoch + 1:02d}/{args.epochs} "
            f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"val_roc_auc={row['val_roc_auc']:.4f} lr={row['lr']:.2e} ({dt:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
