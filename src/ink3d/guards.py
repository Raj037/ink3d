"""Fail-closed compliance guards enforcing Vesuvius Challenge 3D Ink Prize rules."""

from __future__ import annotations

import math
from pathlib import Path
import re

from .registry import GRAND_PRIZE_SCROLLS


class ComplianceViolationError(RuntimeError):
    """Raised when a training region or inference crop violates official prize rules."""


def assert_training_region_allowed(scroll: str | Path, z_min: float, z_max: float) -> None:
    """Reject any training region overlapping the reserved highest-z third of a GP scroll."""
    z0 = float(z_min)
    z1 = float(z_max)
    if not (math.isfinite(z0) and math.isfinite(z1)):
        raise ValueError(f"Non-finite z-range [{z_min!r}, {z_max!r}] for scroll {scroll!r}")
    if z0 < 0.0 or z1 < 0.0:
        raise ValueError(f"Negative z-range [{z_min}, {z_max}] for scroll {scroll!r}")
    if z1 < z0:
        raise ValueError(f"Invalid z-range [{z_min}, {z_max}] for scroll {scroll!r}")

    key = str(scroll).strip()
    match = GRAND_PRIZE_SCROLLS.get(key)
    if match is None:
        lower = key.lower()
        parts = set(lower.replace("\\", "/").split("/"))
        tokens = set(re.split(r"[/\\_\-.]+", lower))
        for name, spec in GRAND_PRIZE_SCROLLS.items():
            nl = name.lower()
            vid = spec.volume_id
            if (
                nl == lower
                or vid == key
                or nl in parts
                or nl in tokens
                or vid in tokens
                or any(p == vid or p.startswith(f"{vid}-") for p in parts)
            ):
                match = spec
                break

    if match is None:
        return

    limit = match.z_forbidden_start
    if z1 > float(limit) or z0 >= float(limit):
        raise ComplianceViolationError(
            f"FORBIDDEN TRAINING REGION: {match.name} z=[{z_min}, {z_max}] overlaps "
            f"reserved upper-third holdout z >= {limit} (shape_z={match.shape_zyx[0]})."
        )


def assert_inference_crop_compliant(
    crop_shape_zyx: tuple[int, int, int],
    voxel_size_um: float,
    *,
    max_mm: float = 2.5,
) -> None:
    """Enforce the official <= 2.5 mm per-side inference crop limit."""
    if isinstance(crop_shape_zyx, (str, bytes)) or len(crop_shape_zyx) != 3:
        raise ValueError(f"Invalid crop_shape_zyx={crop_shape_zyx!r}")
    dims: list[int] = []
    for s in crop_shape_zyx:
        sf = float(s)
        if not math.isfinite(sf) or sf <= 0.0:
            raise ValueError(f"Invalid crop_shape_zyx={crop_shape_zyx!r}")
        dims.append(int(sf))
    vox = float(voxel_size_um)
    lim_mm = float(max_mm)
    if not math.isfinite(vox) or vox <= 0.0:
        raise ValueError(f"Invalid voxel_size_um={voxel_size_um!r}")
    if not math.isfinite(lim_mm) or lim_mm <= 0.0:
        raise ValueError(f"Invalid max_mm={max_mm!r}")

    max_side_um = float(max(dims)) * vox
    limit_um = lim_mm * 1000.0
    if max_side_um > limit_um + 1e-6:
        raise ComplianceViolationError(
            f"INFERENCE CROP TOO LARGE: shape={tuple(dims)} at {vox:.3f} um/vx "
            f"spans {max_side_um / 1000.0:.3f} mm > {lim_mm:.3f} mm limit."
        )
