"""Fail-closed compliance guards enforcing Vesuvius Challenge 3D Ink Prize rules."""

from __future__ import annotations

from .registry import GRAND_PRIZE_SCROLLS


class ComplianceViolationError(RuntimeError):
    """Raised when a training region or inference crop violates official prize rules."""


def assert_training_region_allowed(scroll: str, z_min: float, z_max: float) -> None:
    """Reject any training region overlapping the reserved highest-z third of a GP scroll."""
    if z_max < z_min:
        raise ValueError(f"Invalid z-range [{z_min}, {z_max}] for scroll {scroll!r}")

    key = scroll.strip()
    match = GRAND_PRIZE_SCROLLS.get(key)
    if match is None:
        lower = key.lower()
        for name, spec in GRAND_PRIZE_SCROLLS.items():
            if name.lower() == lower or spec.volume_id == key:
                match = spec
                break

    if match is None:
        return

    limit = match.z_forbidden_start
    if float(z_max) > float(limit) or float(z_min) >= float(limit):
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
    if len(crop_shape_zyx) != 3 or any(int(s) <= 0 for s in crop_shape_zyx):
        raise ValueError(f"Invalid crop_shape_zyx={crop_shape_zyx!r}")
    if voxel_size_um <= 0:
        raise ValueError(f"Invalid voxel_size_um={voxel_size_um!r}")

    max_side_um = float(max(crop_shape_zyx)) * float(voxel_size_um)
    limit_um = float(max_mm) * 1000.0
    if max_side_um > limit_um + 1e-6:
        raise ComplianceViolationError(
            f"INFERENCE CROP TOO LARGE: shape={crop_shape_zyx} at {voxel_size_um:.3f} um/vx "
            f"spans {max_side_um / 1000.0:.3f} mm > {max_mm:.3f} mm limit."
        )
