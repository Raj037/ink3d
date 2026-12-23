"""Affine + Thin-Plate-Spline (TPS) 3D volume registration transforms (schema v1.0.0 & v1.3.0)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TPSResidual:
    """Thin-plate-spline residual field added on top of the linear transform."""

    centre: np.ndarray          # (3,) float64
    scale: float
    control_points: np.ndarray  # (N, 3) float64
    weights: np.ndarray         # (N, 3) float64
    affine: np.ndarray          # (4, 3) float64 — rows correspond to [1, x_norm, y_norm, z_norm]
    kernel: str = "-r"

    def evaluate(self, pts_xyz: np.ndarray, *, chunk_size: int = 8192) -> np.ndarray:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        pts = np.asarray(pts_xyz, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected (M, 3) points, got {pts.shape}")
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if self.kernel != "-r":
            raise ValueError(f"Unsupported TPS kernel: {self.kernel!r}")

        cn = (self.control_points - self.centre[None, :]) / self.scale
        out = np.empty_like(pts, dtype=np.float64)
        for start in range(0, len(pts), chunk_size):
            end = min(start + chunk_size, len(pts))
            xn = (pts[start:end] - self.centre[None, :]) / self.scale
            diff = xn[:, None, :] - cn[None, :, :]
            kernel_mat = -np.linalg.norm(diff, axis=-1)
            design = np.concatenate([np.ones((len(xn), 1), dtype=np.float64), xn], axis=1)
            out[start:end] = kernel_mat @ self.weights + design @ self.affine
        return out


@dataclass(frozen=True)
class VolumeTransform:
    """Parsed S3 ``transform.json`` mapping ``moving_xyz <-> fixed_xyz``."""

    schema_version: str
    fixed_volume: str
    linear_matrix: np.ndarray          # (3, 4) float64
    fixed_landmarks: np.ndarray        # (L, 3) float64
    moving_landmarks: np.ndarray       # (L, 3) float64
    forward_tps: TPSResidual | None = None
    inverse_tps: TPSResidual | None = None


def _parse_tps(raw: dict[str, Any], *, kernel: str = "-r") -> TPSResidual:
    if kernel != "-r":
        raise ValueError(f"Unsupported TPS kernel: {kernel!r}")
    scale = float(raw["scale"])
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"TPS scale must be finite and > 0, got {raw['scale']!r}")
    centre = np.asarray(raw["centre"], dtype=np.float64)
    control_points = np.asarray(raw["control_points"], dtype=np.float64)
    weights = np.asarray(raw["weights"], dtype=np.float64)
    affine = np.asarray(raw["affine"], dtype=np.float64)
    for name, arr in (
        ("centre", centre),
        ("control_points", control_points),
        ("weights", weights),
        ("affine", affine),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"TPS {name} contains non-finite values")
    return TPSResidual(
        centre=centre,
        scale=scale,
        control_points=control_points,
        weights=weights,
        affine=affine,
        kernel=kernel,
    )


def load_transform_json(source: str | Path | dict[str, Any]) -> VolumeTransform:
    """Load an affine (v1.0.0) or affine+TPS (v1.3.0) ``transform.json``."""
    raw = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    mat = np.asarray(raw["transformation_matrix"], dtype=np.float64)
    if not np.isfinite(mat).all():
        raise ValueError("transformation_matrix contains non-finite values")
    if mat.shape == (4, 4):
        if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError(
                f"Expected homogeneous 4x4 bottom row [0, 0, 0, 1], got {mat[3].tolist()}"
            )
        mat = mat[:3, :]
    if mat.shape != (3, 4):
        raise ValueError(f"Expected (3, 4) or (4, 4) transformation_matrix, got {mat.shape}")

    def_raw = raw.get("deformation")
    fwd_tps = None
    inv_tps = None
    if isinstance(def_raw, dict):
        model_name = def_raw.get("model")
        if model_name is not None and model_name != "thin-plate-spline":
            raise ValueError(f"Unsupported deformation model: {model_name!r}")
        if model_name == "thin-plate-spline":
            kernel = str(def_raw.get("kernel", "-r"))
            fwd_tps = _parse_tps(def_raw, kernel=kernel)
            inv_raw = def_raw.get("inverse")
            if isinstance(inv_raw, dict) and "weights" in inv_raw:
                inv_tps = _parse_tps(inv_raw, kernel=kernel)

    fix_lm = np.asarray(raw.get("fixed_landmarks", []), dtype=np.float64).reshape(-1, 3)
    mov_lm = np.asarray(raw.get("moving_landmarks", []), dtype=np.float64).reshape(-1, 3)
    return VolumeTransform(
        schema_version=str(raw.get("schema_version", "unknown")),
        fixed_volume=str(raw.get("fixed_volume", "")),
        linear_matrix=mat,
        fixed_landmarks=fix_lm,
        moving_landmarks=mov_lm,
        forward_tps=fwd_tps,
        inverse_tps=inv_tps,
    )


def warp_xyz(
    pts_xyz: np.ndarray,
    tf: VolumeTransform,
    *,
    use_inverse: bool = False,
) -> np.ndarray:
    """Transform ``(M, 3)`` points in ``[x, y, z]`` coordinates."""
    pts = np.asarray(pts_xyz, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    A = tf.linear_matrix[:, :3]
    b = tf.linear_matrix[:, 3]
    if not use_inverse:
        out = pts @ A.T + b[None, :]
        if tf.forward_tps is not None:
            out = out + tf.forward_tps.evaluate(pts)
        return out

    if tf.forward_tps is not None and tf.inverse_tps is None:
        raise ValueError(
            "Cannot apply inverse transform: forward_tps is present without inverse_tps."
        )
    A_inv = np.linalg.inv(A)
    out = (pts - b[None, :]) @ A_inv.T
    if tf.inverse_tps is not None:
        out = out + tf.inverse_tps.evaluate(pts)
    return out


def warp_zyx(
    pts_zyx: np.ndarray,
    tf: VolumeTransform,
    *,
    use_inverse: bool = False,
) -> np.ndarray:
    """Transform ``(M, 3)`` points in ``[z, y, x]`` coordinates."""
    pts = np.asarray(pts_zyx, dtype=np.float64).reshape(-1, 3)
    xyz = pts[:, ::-1]
    warped_xyz = warp_xyz(xyz, tf, use_inverse=use_inverse)
    return warped_xyz[:, ::-1].copy()


def verify_transform_landmarks(tf: VolumeTransform) -> dict[str, float | int]:
    """Compute forward/inverse landmark residuals in target voxels."""
    if len(tf.fixed_landmarks) == 0 or len(tf.moving_landmarks) == 0:
        return {"n_landmarks": 0, "fwd_rms": 0.0, "fwd_max": 0.0, "inv_rms": 0.0, "inv_max": 0.0}

    fwd_pred = warp_xyz(tf.moving_landmarks, tf, use_inverse=False)
    fwd_err = np.linalg.norm(fwd_pred - tf.fixed_landmarks, axis=1)
    inv_pred = warp_xyz(tf.fixed_landmarks, tf, use_inverse=True)
    inv_err = np.linalg.norm(inv_pred - tf.moving_landmarks, axis=1)
    return {
        "n_landmarks": int(len(tf.fixed_landmarks)),
        "fwd_rms": round(float(np.sqrt(np.mean(fwd_err**2))), 4),
        "fwd_max": round(float(np.max(fwd_err)), 4),
        "inv_rms": round(float(np.sqrt(np.mean(inv_err**2))), 4),
        "inv_max": round(float(np.max(inv_err)), 4),
    }
