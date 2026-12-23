"""Fail-closed tests guaranteeing zero leakage from the 13 reserved Grand Prize upper-1/3 regions."""

from __future__ import annotations

import pytest

from ink3d.guards import (
    ComplianceViolationError,
    assert_inference_crop_compliant,
    assert_training_region_allowed,
)
from ink3d.registry import GRAND_PRIZE_SCROLLS, TRAINING_SCROLLS


def test_all_13_grand_prize_scrolls_block_upper_third() -> None:
    assert len(GRAND_PRIZE_SCROLLS) == 13
    for name, spec in GRAND_PRIZE_SCROLLS.items():
        z_lim = spec.z_forbidden_start
        # Strictly inside allowed lower 2/3 -> passes
        assert_training_region_allowed(name, 0, z_lim)
        # Touching or entering upper 1/3 -> MUST raise
        with pytest.raises(ComplianceViolationError):
            assert_training_region_allowed(name, z_lim - 10, z_lim + 1)
        with pytest.raises(ComplianceViolationError):
            assert_training_region_allowed(spec.volume_id, z_lim, spec.shape_zyx[0])


def test_training_scrolls_are_disjoint_from_grand_prize() -> None:
    gp_names = {n.lower() for n in GRAND_PRIZE_SCROLLS}
    for name in TRAINING_SCROLLS:
        assert name.lower() not in gp_names
        assert_training_region_allowed(name, 0, 100000)


def test_inference_crop_2p5mm_rule() -> None:
    # 256^3 at 9.362um = 2.397mm <= 2.5mm -> allowed
    assert_inference_crop_compliant((256, 256, 256), 9.362)
    # 256^3 at 8.640um = 2.212mm <= 2.5mm -> allowed
    assert_inference_crop_compliant((256, 256, 256), 8.640)
    # 300^3 at 9.362um = 2.809mm > 2.5mm -> rejected
    with pytest.raises(ComplianceViolationError):
        assert_inference_crop_compliant((300, 256, 256), 9.362)


def test_guards_reject_nonfinite_inputs() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            assert_training_region_allowed("PHerc0125", bad, 100.0)
        with pytest.raises(ValueError):
            assert_training_region_allowed("PHerc0125", 0.0, bad)
        with pytest.raises(ValueError):
            assert_inference_crop_compliant((128, 128, 128), bad)
        with pytest.raises(ValueError):
            assert_inference_crop_compliant((128, 128, 128), 9.362, max_mm=bad)
    with pytest.raises(ValueError):
        assert_inference_crop_compliant((128, 128, 128), 9.362, max_mm=0.0)
    # GP S3 path must also be blocked (not just bare scroll name / volume ID)
    with pytest.raises(ComplianceViolationError):
        assert_training_region_allowed(
            "vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr",
            15000,
            16000,
        )


def test_train_dataset_enforces_gp_guard_and_infer_locks_voxel_size(tmp_path) -> None:
    import json
    import numpy as np
    from ink3d.train import CropDataset3D
    from ink3d import infer

    cache_dir = tmp_path / "bad_cache"
    cache_dir.mkdir()
    np.savez_compressed(
        cache_dir / "crop.npz",
        ct=np.zeros((8, 8, 8), dtype=np.uint8),
        label_map=np.zeros((8, 8, 8), dtype=np.int8),
    )
    (cache_dir / "manifest.json").write_text(
        json.dumps(
            {
                "crops": [
                    {
                        "path": "crop.npz",
                        "split": "train",
                        "scroll": "PHerc0125",
                        "origin_zyx": [18000, 4000, 4000],
                        "shape_zyx": [8, 8, 8],
                    }
                ]
            }
        )
    )
    with pytest.raises(ComplianceViolationError):
        CropDataset3D(cache_dir, "train")

    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"")
    with pytest.raises(ValueError, match="voxel-size-um"):
        infer.main(
            [
                "--ckpt", str(dummy_ckpt),
                "--scroll", "PHerc0125",
                "--voxel-size-um", "4.0",
                "--crop-size", "192",
                "--out", str(tmp_path / "out.npz"),
            ]
        )


def test_guards_block_filename_tokens_and_string_crops() -> None:
    with pytest.raises(ComplianceViolationError):
        assert_training_region_allowed("PHerc0125_z15000_y0_x0_s128.npz", 15000, 16000)
    with pytest.raises(ComplianceViolationError):
        assert_training_region_allowed("20250821151825.zarr", 15000, 16000)
    with pytest.raises(ValueError, match="Negative"):
        assert_training_region_allowed("PHerc0125", -5, 100)
    with pytest.raises(ComplianceViolationError):
        assert_inference_crop_compliant(("300", "90", "90"), 9.362)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        assert_inference_crop_compliant("123", 9.362)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        assert_inference_crop_compliant((float("inf"), 128, 128), 9.362)  # type: ignore[arg-type]
