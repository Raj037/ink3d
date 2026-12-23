"""Pure-PyTorch DINOVOL-8um feature adapter (no vc_reader C++ build required)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn


def _robust_normalize_single_3d(vol: torch.Tensor) -> torch.Tensor:
    """Normalize one ``(D, H, W)`` crop matching ``dinovol_2`` ``Normalize('robust')``.

    Statistics are computed over nonzero voxels only, matching
    ``dinovol_2/eval/embed_volume.py::statistics_from_histogram``. Zero voxels stay ``0.0``.
    """
    x = vol.float()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Non-finite CT values encountered in _robust_normalize_single_3d")
    nz_mask = x != 0
    if not bool(nz_mask.any()):
        return torch.zeros_like(x, dtype=torch.float32)

    nz = x[nz_mask]
    # Subsample deterministically if huge to keep quantile fast on CPU/GPU
    if nz.numel() > 2_000_000:
        stride = max(1, nz.numel() // 2_000_000)
        sample = nz[::stride]
    else:
        sample = nz

    q_vals = torch.quantile(sample, torch.tensor([0.01, 0.99], device=sample.device, dtype=torch.float32))
    lo, hi = q_vals[0], q_vals[1]

    clipped_nz = torch.clamp(nz, lo, hi)
    clipped_sample = torch.clamp(sample, lo, hi)

    median = torch.median(clipped_sample)
    mad = torch.median(torch.abs(clipped_sample - median))
    scale = 1.4826 * mad
    if not (torch.isfinite(scale) and float(scale.item()) >= 1e-6):
        std = torch.std(nz, unbiased=False)
        span = hi - lo
        if torch.isfinite(std) and float(std.item()) >= 1e-6:
            scale = std.abs()
        elif torch.isfinite(span) and float((span * 0.5).item()) >= 1e-6:
            scale = span.abs() * 0.5
        else:
            scale = torch.tensor(1.0, device=x.device, dtype=torch.float32)

    out = torch.zeros_like(x, dtype=torch.float32)
    out[nz_mask] = (clipped_nz - median) / scale
    return out


def robust_normalize_ct_3d(ct: torch.Tensor) -> torch.Tensor:
    """Apply per-crop robust MAD normalization to ``(B, 1, D, H, W)`` or ``(B, D, H, W)`` CT."""
    if ct.ndim == 5:
        if ct.shape[1] != 1:
            raise ValueError(f"Expected 1 channel for CT tensor, got shape {tuple(ct.shape)}")
        normed = [_robust_normalize_single_3d(ct[i, 0]) for i in range(ct.shape[0])]
        return torch.stack(normed, dim=0).unsqueeze(1)
    if ct.ndim == 4:
        normed = [_robust_normalize_single_3d(ct[i]) for i in range(ct.shape[0])]
        return torch.stack(normed, dim=0)
    if ct.ndim == 3:
        return _robust_normalize_single_3d(ct)
    raise ValueError(f"Expected 3D, 4D, or 5D tensor, got shape {tuple(ct.shape)}")


def _as_3tuple(value: int | tuple[int, int, int] | list[int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    tup = tuple(int(v) for v in value)
    if len(tup) != 3:
        raise ValueError(f"Expected 3 values, got {value!r}")
    return tup


def _configure_backbone_for_spatial_shape(backbone: nn.Module, spatial_shape: tuple[int, int, int]) -> None:
    if getattr(backbone, "embedding_type", "default") != "deeper":
        return
    spatial_shape = tuple(int(v) for v in spatial_shape)
    patch_size = _as_3tuple(backbone.patch_size)
    backbone.global_crops_size = spatial_shape
    backbone.local_crops_size = spatial_shape
    backbone.global_ref_feat_shape = tuple(s // p for s, p in zip(spatial_shape, patch_size))
    backbone.local_ref_feat_shape = backbone.global_ref_feat_shape


def _ensure_dinovol_on_path(villa_dir: str | Path) -> Path:
    dinovol_root = Path(villa_dir).expanduser().resolve() / "dinovol"
    if not (dinovol_root / "dinovol_2").is_dir():
        raise FileNotFoundError(
            f"Could not find dinovol_2 package under {dinovol_root}. "
            "Pass --villa-dir pointing to a ScrollPrize/villa clone."
        )
    dinovol_str = str(dinovol_root)
    if dinovol_str not in sys.path:
        sys.path.insert(0, dinovol_str)
    return dinovol_root


class DinoVolFeatureExtractor(nn.Module):
    """Wraps a whitelisted ``dinovol_2`` teacher checkpoint for dense 3D patch token extraction."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        villa_dir: str | Path,
        *,
        preferred_branch: str = "teacher",
        frozen: bool = True,
        unfreeze_last_n: int = 0,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        _ensure_dinovol_on_path(villa_dir)

        from dinovol_2.model import build_backbone  # type: ignore[import-not-found]
        from dinovol_2.model.model import (  # type: ignore[import-not-found]
            _upgrade_weight_norm_state_dict_keys,
        )
        from dinovol_2.training.checkpoint import backbone_state  # type: ignore[import-not-found]
        from dinovol_2.training.config import as_legacy_config  # type: ignore[import-not-found]

        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"DINOVOL checkpoint not found: {ckpt_path}")

        try:
            checkpoint: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_cfg = checkpoint.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"DINOVOL checkpoint {ckpt_path} is missing 'config' dict")
        legacy_cfg = as_legacy_config(raw_cfg, legacy_checkpoint=True)
        model_cfg = legacy_cfg.get("model")
        if not isinstance(model_cfg, dict):
            raise ValueError(f"DINOVOL checkpoint {ckpt_path} config is missing 'model' dict")

        state, source_branch = backbone_state(checkpoint, preferred_branch=preferred_branch)
        state = _upgrade_weight_norm_state_dict_keys(state)
        # Strip torch.compile prefix if present
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}

        # On non-CUDA devices fall back away from flash attention kernel cleanly
        model_cfg = dict(model_cfg)
        target_device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if target_device.type != "cuda":
            model_cfg["attention_backend"] = None

        backbone = build_backbone(model_cfg)
        backbone.load_state_dict(state, strict=True)

        self.checkpoint_path = ckpt_path
        self.source_branch = str(source_branch)
        self.backbone = backbone.to(target_device)
        self.patch_size: tuple[int, int, int] = _as_3tuple(model_cfg.get("patch_size", (8, 8, 8)))
        self.embed_dim: int = int(getattr(backbone, "embed_dim", model_cfg.get("embed_dim", 480)))
        down_proj = getattr(backbone, "down_projection", None)
        raw_skips = getattr(down_proj, "skip_channels", ())
        self.skip_channels: tuple[int, ...] = tuple(int(c) for c in (raw_skips or ()))
        self.frozen = bool(frozen)
        self.unfreeze_last_n = int(unfreeze_last_n)

        if self.frozen:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        elif self.unfreeze_last_n > 0 and hasattr(self.backbone, "blocks"):
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for block in list(self.backbone.blocks)[-self.unfreeze_last_n :]:
                for p in block.parameters():
                    p.requires_grad_(True)
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad_(True)

    def train(self, mode: bool = True) -> "DinoVolFeatureExtractor":
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(
        self,
        ct_normalized: torch.Tensor,
        *,
        already_normalized: bool = True,
    ) -> torch.Tensor:
        """Extract dense ``(B, embed_dim, D/pD, H/pH, W/pW)`` patch tokens from CT."""
        if ct_normalized.ndim != 5 or ct_normalized.shape[1] != 1:
            raise ValueError(f"Expected (B, 1, D, H, W) input, got {tuple(ct_normalized.shape)}")

        b, _, d, h, w = ct_normalized.shape
        pd, ph, pw = self.patch_size
        if d % pd != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Spatial shape {(d, h, w)} must be divisible by patch_size {self.patch_size}"
            )

        x = ct_normalized if already_normalized else robust_normalize_ct_3d(ct_normalized)
        _configure_backbone_for_spatial_shape(self.backbone, (d, h, w))

        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            outputs = self.backbone.forward_features(x, masks=None, view_kind="global")
            tokens = outputs["x_norm_patchtokens"]  # (B, N, C)

        gd, gh, gw = d // pd, h // ph, w // pw
        if tokens.shape[1] != gd * gh * gw:
            raise RuntimeError(
                f"Unexpected token count {tokens.shape[1]} for grid {(gd, gh, gw)}"
            )
        return tokens.transpose(1, 2).contiguous().reshape(b, self.embed_dim, gd, gh, gw)


    def forward_multiscale(
        self,
        ct_normalized: torch.Tensor,
        *,
        already_normalized: bool = True,
    ) -> dict[str, Any]:
        """Extract dense patch tokens and intermediate CNN skip maps from DINOVOL."""
        if ct_normalized.ndim != 5 or ct_normalized.shape[1] != 1:
            raise ValueError(f"Expected (B, 1, D, H, W) input, got {tuple(ct_normalized.shape)}")

        b, _, d, h, w = ct_normalized.shape
        pd, ph, pw = self.patch_size
        if d % pd != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Spatial shape {(d, h, w)} must be divisible by patch_size {self.patch_size}"
            )

        x = ct_normalized if already_normalized else robust_normalize_ct_3d(ct_normalized)
        _configure_backbone_for_spatial_shape(self.backbone, (d, h, w))

        prev_skips = getattr(self.backbone, "return_embed_skips", False)
        self.backbone.return_embed_skips = True
        try:
            ctx = torch.no_grad() if self.frozen else torch.enable_grad()
            with ctx:
                outputs = self.backbone.forward_features(x, masks=None, view_kind="global")
        finally:
            self.backbone.return_embed_skips = prev_skips

        tokens = outputs["x_norm_patchtokens"]
        gd, gh, gw = d // pd, h // ph, w // pw
        if tokens.shape[1] != gd * gh * gw:
            raise RuntimeError(
                f"Unexpected token count {tokens.shape[1]} for grid {(gd, gh, gw)}"
            )
        token_grid = tokens.transpose(1, 2).contiguous().reshape(b, self.embed_dim, gd, gh, gw)
        skips = list(outputs.get("embed_skips") or [])
        return {"tokens": token_grid, "skips": skips}


class DummyDinoExtractor(nn.Module):
    """Lightweight deterministic stand-in for offline CPU/MPS testing without a 643 MB checkpoint."""

    def __init__(
        self,
        embed_dim: int = 480,
        patch_size: tuple[int, int, int] = (8, 8, 8),
        skip_channels: tuple[int, ...] = (32, 64, 128),
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = _as_3tuple(patch_size)
        self.skip_channels = tuple(int(c) for c in skip_channels)
        self.frozen = True
        c0, c1, c2 = self.skip_channels
        self.stage0 = nn.Conv3d(1, c0, kernel_size=3, stride=1, padding=1)
        self.stage1 = nn.Conv3d(c0, c1, kernel_size=2, stride=2)
        self.stage2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.stage3 = nn.Conv3d(c2, self.embed_dim, kernel_size=2, stride=2)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_multiscale(
        self,
        ct_normalized: torch.Tensor,
        *,
        already_normalized: bool = True,
    ) -> dict[str, Any]:
        if ct_normalized.ndim != 5 or ct_normalized.shape[1] != 1:
            raise ValueError(f"Expected (B, 1, D, H, W) input, got {tuple(ct_normalized.shape)}")
        x = ct_normalized if already_normalized else robust_normalize_ct_3d(ct_normalized)
        with torch.no_grad():
            inp = x.to(dtype=self.stage0.weight.dtype, device=self.stage0.weight.device)
            s0 = self.stage0(inp)
            s1 = self.stage1(s0)
            s2 = self.stage2(s1)
            tokens = self.stage3(s2)
        return {"tokens": tokens, "skips": [s0, s1, s2]}

    def forward(
        self,
        ct_normalized: torch.Tensor,
        *,
        already_normalized: bool = True,
    ) -> torch.Tensor:
        return self.forward_multiscale(ct_normalized, already_normalized=already_normalized)["tokens"]
