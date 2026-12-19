"""Shootout 3D ink detection architectures: M2 (DINO probe), M3 (stride=1 3D ResUNet), M4 (RectoDINO-3D)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def compute_radial_field_zyx(
    origin_zyx: tuple[float, float, float],
    shape_zyx: tuple[int, int, int],
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Compute ``(3, D, H, W)`` outward radial unit vector ``[0, r_y, r_x]`` for Exception 1."""
    d, h, w = (int(v) for v in shape_zyx)
    z0, y0, x0 = (float(v) for v in origin_zyx)
    zs = z0 + np.arange(d, dtype=np.float32)
    ys = y0 + np.arange(h, dtype=np.float32)
    xs = x0 + np.arange(w, dtype=np.float32)

    centre_yx = np.asarray(z_to_umbilicus_yx(zs), dtype=np.float32)  # (D, 2)
    dy = ys[None, :, None] - centre_yx[:, 0, None, None]             # (D, H, 1)
    dx = xs[None, None, :] - centre_yx[:, 1, None, None]             # (D, 1, W)
    norm = np.sqrt(dy * dy + dx * dx) + 1e-6

    out = np.zeros((3, d, h, w), dtype=np.float32)
    out[1] = dy / norm
    out[2] = dx / norm
    return out


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResBlock3D(nn.Module):
    """Residual 3D block using GroupNorm + SiLU (batch-size independent, bf16-safe)."""

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _group_norm(out_ch)
        self.drop = nn.Dropout3d(float(dropout_p)) if float(dropout_p) > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.norm1(self.conv1(x))))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class DinoLinearProbe3D(nn.Module):
    """M2 baseline: upsampling linear/MLP probe over coarse DINOVOL 3D token features."""

    def __init__(self, dino_dim: int = 864, hidden_dim: int = 128) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv3d(dino_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv3d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, dino_tokens: torch.Tensor, target_shape_dhw: tuple[int, int, int]) -> torch.Tensor:
        coarse = self.head(dino_tokens)
        return F.interpolate(coarse, size=target_shape_dhw, mode="trilinear", align_corners=False)


class ResUNet3D(nn.Module):
    """M3 ablation control: native stride=1 3D Residual U-Net trained from scratch."""

    def __init__(
        self,
        in_channels: int = 1,
        widths: tuple[int, int, int, int] = (24, 48, 96, 160),
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = widths
        self.enc0 = ResBlock3D(in_channels, c0)
        self.down1 = nn.Conv3d(c0, c1, kernel_size=2, stride=2)
        self.enc1 = ResBlock3D(c1, c1)
        self.down2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = ResBlock3D(c2, c2)
        self.down3 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = ResBlock3D(c3, c3)

        self.dec2 = ResBlock3D(c3 + c2, c2)
        self.dec1 = ResBlock3D(c2 + c1, c1)
        self.dec0 = ResBlock3D(c1 + c0, c0)
        self.ink_head = nn.Conv3d(c0, 1, kernel_size=1)

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        s0 = self.enc0(ct)
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))

        u2 = F.interpolate(s3, size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, size=s0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))
        return {"ink_logits": self.ink_head(d0)}


class RectoDINO3D(nn.Module):
    """M4 primary architecture: stride=1 3D ResUNet + DINOVOL-8um fusion + umbilicus prior + aux sheet head."""

    def __init__(
        self,
        *,
        ct_channels: int = 1,
        radial_channels: int = 3,
        dino_dim: int = 864,
        widths: tuple[int, int, int, int] = (24, 48, 96, 160),
        radial_dropout_p: float = 0.30,
    ) -> None:
        super().__init__()
        self.radial_channels = int(radial_channels)
        self.radial_dropout_p = float(radial_dropout_p)
        c0, c1, c2, c3 = widths

        self.enc0 = ResBlock3D(ct_channels + radial_channels, c0)
        self.down1 = nn.Conv3d(c0, c1, kernel_size=2, stride=2)
        self.enc1 = ResBlock3D(c1, c1)
        self.down2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = ResBlock3D(c2, c2)
        self.down3 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = ResBlock3D(c3, c3)

        self.dino_proj = nn.Sequential(
            nn.Conv3d(dino_dim, c3, kernel_size=1, bias=False),
            _group_norm(c3),
            nn.SiLU(),
        )
        self.fuse_gate = nn.Sequential(
            nn.Conv3d(c3 * 2, c3, kernel_size=1),
            nn.Sigmoid(),
        )

        self.dec2 = ResBlock3D(c3 + c2, c2)
        self.dec1 = ResBlock3D(c2 + c1, c1)
        self.dec0 = ResBlock3D(c1 + c0, c0)
        self.ink_head = nn.Conv3d(c0, 1, kernel_size=1)
        self.sheet_head = nn.Conv3d(c0, 1, kernel_size=1)

    def _prepare_radial(self, ct: torch.Tensor, radial_zyx: torch.Tensor | None) -> torch.Tensor:
        b, _, d, h, w = ct.shape
        if radial_zyx is None:
            return ct.new_zeros((b, self.radial_channels, d, h, w))
        rad = radial_zyx.to(dtype=ct.dtype, device=ct.device)
        if self.training and self.radial_dropout_p > 0.0:
            keep = (torch.rand((b, 1, 1, 1, 1), device=ct.device) >= self.radial_dropout_p).to(ct.dtype)
            rad = rad * keep
        return rad

    def forward(
        self,
        ct: torch.Tensor,
        *,
        dino_tokens: torch.Tensor | None = None,
        radial_zyx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        rad = self._prepare_radial(ct, radial_zyx)
        x = torch.cat([ct, rad], dim=1)

        s0 = self.enc0(x)
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))

        if dino_tokens is not None:
            dino_up = F.interpolate(
                self.dino_proj(dino_tokens.to(dtype=s3.dtype, device=s3.device)),
                size=s3.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
            gate = self.fuse_gate(torch.cat([s3, dino_up], dim=1))
            s3 = s3 + gate * dino_up

        u2 = F.interpolate(s3, size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, size=s0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))
        return {
            "ink_logits": self.ink_head(d0),
            "sheet_logits": self.sheet_head(d0),
        }


class RectoDINOv2(nn.Module):
    """M5 architecture: multi-scale DINOVOL skip+token fusion, 3D dropout, and sheet-gated ink head."""

    def __init__(
        self,
        *,
        ct_channels: int = 1,
        radial_channels: int = 3,
        dino_dim: int = 480,
        dino_skip_channels: tuple[int, ...] = (32, 64, 128),
        widths: tuple[int, int, int, int] = (32, 64, 128, 192),
        dropout_p: float = 0.15,
        radial_dropout_p: float = 0.30,
    ) -> None:
        super().__init__()
        self.radial_channels = int(radial_channels)
        self.radial_dropout_p = float(radial_dropout_p)
        self.dino_skip_channels = tuple(int(c) for c in dino_skip_channels)
        c0, c1, c2, c3 = widths

        self.enc0 = ResBlock3D(ct_channels + radial_channels, c0, dropout_p=0.0)
        self.down1 = nn.Conv3d(c0, c1, kernel_size=2, stride=2)
        self.enc1 = ResBlock3D(c1, c1, dropout_p=dropout_p)
        self.down2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = ResBlock3D(c2, c2, dropout_p=dropout_p)
        self.down3 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = ResBlock3D(c3, c3, dropout_p=dropout_p)

        self.dino_proj = nn.Sequential(
            nn.Conv3d(dino_dim, c3, kernel_size=1, bias=False),
            _group_norm(c3),
            nn.SiLU(),
        )
        self.fuse_gate = nn.Sequential(
            nn.Conv3d(c3 * 2, c3, kernel_size=1),
            nn.Sigmoid(),
        )

        # Multi-scale gated fusion for DINOVOL CNN embed_skips (stride=1, 2, 4)
        enc_chs = (c0, c1, c2)
        self.skip_projs = nn.ModuleList()
        self.skip_gates = nn.ModuleList()
        for sc, ec in zip(self.dino_skip_channels[:3], enc_chs):
            self.skip_projs.append(
                nn.Sequential(
                    nn.Conv3d(sc, ec, kernel_size=1, bias=False),
                    _group_norm(ec),
                    nn.SiLU(),
                )
            )
            self.skip_gates.append(
                nn.Sequential(
                    nn.Conv3d(ec * 2, ec, kernel_size=1),
                    nn.Sigmoid(),
                )
            )

        self.dec2 = ResBlock3D(c3 + c2, c2, dropout_p=dropout_p)
        self.dec1 = ResBlock3D(c2 + c1, c1, dropout_p=dropout_p)
        self.dec0 = ResBlock3D(c1 + c0, c0, dropout_p=0.0)
        self.ink_head = nn.Conv3d(c0, 1, kernel_size=1)
        self.sheet_head = nn.Conv3d(c0, 1, kernel_size=1)
        #softplus(-0.4328) ~= 0.50
        self.sheet_gate_log_scale = nn.Parameter(torch.tensor(-0.4328, dtype=torch.float32))

    def _prepare_radial(self, ct: torch.Tensor, radial_zyx: torch.Tensor | None) -> torch.Tensor:
        b, _, d, h, w = ct.shape
        if radial_zyx is None:
            return ct.new_zeros((b, self.radial_channels, d, h, w))
        rad = radial_zyx.to(dtype=ct.dtype, device=ct.device)
        if self.training and self.radial_dropout_p > 0.0:
            keep = (torch.rand((b, 1, 1, 1, 1), device=ct.device) >= self.radial_dropout_p).to(ct.dtype)
            rad = rad * keep
        return rad

    def _fuse_skip(
        self,
        feat: torch.Tensor,
        skip_tensor: torch.Tensor,
        proj: nn.Module,
        gate_net: nn.Module,
    ) -> torch.Tensor:
        st = proj(skip_tensor.to(dtype=feat.dtype, device=feat.device))
        if st.shape[2:] != feat.shape[2:]:
            st = F.interpolate(st, size=feat.shape[2:], mode="trilinear", align_corners=False)
        gate = gate_net(torch.cat([feat, st], dim=1))
        return feat + gate * st

    def forward(
        self,
        ct: torch.Tensor,
        *,
        dino_tokens: torch.Tensor | None = None,
        dino_skips: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        radial_zyx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        rad = self._prepare_radial(ct, radial_zyx)
        x = torch.cat([ct, rad], dim=1)

        s0 = self.enc0(x)
        if dino_skips is not None and len(self.skip_projs) >= 1 and len(dino_skips) >= 1 and dino_skips[0] is not None:
            s0 = self._fuse_skip(s0, dino_skips[0], self.skip_projs[0], self.skip_gates[0])

        s1 = self.enc1(self.down1(s0))
        if dino_skips is not None and len(self.skip_projs) >= 2 and len(dino_skips) >= 2 and dino_skips[1] is not None:
            s1 = self._fuse_skip(s1, dino_skips[1], self.skip_projs[1], self.skip_gates[1])

        s2 = self.enc2(self.down2(s1))
        if dino_skips is not None and len(self.skip_projs) >= 3 and len(dino_skips) >= 3 and dino_skips[2] is not None:
            s2 = self._fuse_skip(s2, dino_skips[2], self.skip_projs[2], self.skip_gates[2])

        s3 = self.enc3(self.down3(s2))
        if dino_tokens is not None:
            dino_up = F.interpolate(
                self.dino_proj(dino_tokens.to(dtype=s3.dtype, device=s3.device)),
                size=s3.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
            gate = self.fuse_gate(torch.cat([s3, dino_up], dim=1))
            s3 = s3 + gate * dino_up

        u2 = F.interpolate(s3, size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, size=s0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))

        raw_ink_logits = self.ink_head(d0)
        sheet_logits = self.sheet_head(d0)
        gate_scale = F.softplus(self.sheet_gate_log_scale).to(dtype=raw_ink_logits.dtype)
        ink_logits = raw_ink_logits + gate_scale * F.logsigmoid(sheet_logits)
        return {
            "ink_logits": ink_logits,
            "raw_ink_logits": raw_ink_logits,
            "sheet_logits": sheet_logits,
        }
