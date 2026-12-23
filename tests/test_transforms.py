"""Unit tests for affine + TPS 3D registration transforms."""

from __future__ import annotations

import numpy as np

from ink3d.transforms import load_transform_json, verify_transform_landmarks, warp_xyz, warp_zyx


def test_affine_only_transform_and_zyx_order() -> None:
    raw = {
        "schema_version": "1.0.0",
        "fixed_volume": "fixed.zarr",
        "transformation_matrix": [
            [0.25, 0.0, 0.0, 10.0],
            [0.0, 0.25, 0.0, 20.0],
            [0.0, 0.0, 0.25, 30.0],
        ],
        "fixed_landmarks": [[10.0, 20.0, 30.0], [35.0, 45.0, 55.0]],
        "moving_landmarks": [[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]],
    }
    tf = load_transform_json(raw)
    stats = verify_transform_landmarks(tf)
    assert stats["fwd_max"] < 1e-6
    assert stats["inv_max"] < 1e-6

    # zyx input [z=100, y=200, x=40] -> xyz [40, 200, 100] -> fixed xyz [20, 70, 55] -> zyx [55, 70, 20]
    pts_zyx = np.array([[100.0, 200.0, 40.0]])
    warped = warp_zyx(pts_zyx, tf)
    np.testing.assert_allclose(warped, [[55.0, 70.0, 20.0]], atol=1e-6)
    roundtrip = warp_zyx(warped, tf, use_inverse=True)
    np.testing.assert_allclose(roundtrip, pts_zyx, atol=1e-6)


def test_tps_residual_matches_analytic_shift() -> None:
    raw = {
        "schema_version": "1.3.0",
        "fixed_volume": "fixed.zarr",
        "transformation_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "centre": [0.0, 0.0, 0.0],
            "scale": 10.0,
            "control_points": [[0.0, 0.0, 0.0]],
            "weights": [[0.0, 0.0, 0.0]],
            "affine": [[1.5, -2.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "inverse": {
                "centre": [0.0, 0.0, 0.0],
                "scale": 10.0,
                "control_points": [[0.0, 0.0, 0.0]],
                "weights": [[0.0, 0.0, 0.0]],
                "affine": [[-1.5, 2.0, -0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
        },
        "fixed_landmarks": [[11.5, 18.0, 30.5]],
        "moving_landmarks": [[10.0, 20.0, 30.0]],
    }
    tf = load_transform_json(raw)
    stats = verify_transform_landmarks(tf)
    assert stats["fwd_max"] < 1e-6
    assert stats["inv_max"] < 1e-6
    np.testing.assert_allclose(warp_xyz([[10.0, 20.0, 30.0]], tf), [[11.5, 18.0, 30.5]], atol=1e-6)


def test_inverse_without_inverse_tps_raises() -> None:
    import pytest

    raw = {
        "schema_version": "1.3.0",
        "fixed_volume": "fixed.zarr",
        "transformation_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "centre": [0.0, 0.0, 0.0],
            "scale": 10.0,
            "control_points": [[0.0, 0.0, 0.0]],
            "weights": [[0.0, 0.0, 0.0]],
            "affine": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    }
    tf = load_transform_json(raw)
    with pytest.raises(ValueError, match="inverse_tps"):
        warp_xyz([[1.0, 2.0, 3.0]], tf, use_inverse=True)


def test_load_transform_rejects_bad_4x4_row_and_invalid_tps_scale() -> None:
    import pytest

    bad_4x4 = {
        "schema_version": "1.0.0",
        "fixed_volume": "fixed.zarr",
        "transformation_matrix": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.5, 1.0],
        ],
    }
    with pytest.raises(ValueError, match="bottom row"):
        load_transform_json(bad_4x4)

    for bad_scale in (0.0, -2.0, float("nan"), float("inf")):
        bad_tps = {
            "schema_version": "1.3.0",
            "fixed_volume": "fixed.zarr",
            "transformation_matrix": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            "deformation": {
                "model": "thin-plate-spline",
                "kernel": "-r",
                "centre": [0.0, 0.0, 0.0],
                "scale": bad_scale,
                "control_points": [[0.0, 0.0, 0.0]],
                "weights": [[0.0, 0.0, 0.0]],
                "affine": [[0.0, 0.0, 0.0]] * 4,
            },
        }
        with pytest.raises(ValueError, match="scale"):
            load_transform_json(bad_tps)


def test_tps_rejects_bad_chunk_size_and_unknown_deformation_model() -> None:
    import pytest
    from ink3d.transforms import TPSResidual

    tps = TPSResidual(np.zeros(3), 1.0, np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((4, 3)))
    for bad_cs in (0, -1):
        with pytest.raises(ValueError, match="chunk_size"):
            tps.evaluate(np.ones((2, 3)), chunk_size=bad_cs)

    with pytest.raises(ValueError, match="Unsupported deformation model"):
        load_transform_json(
            {
                "schema_version": "1.3.0",
                "fixed_volume": "fixed.zarr",
                "transformation_matrix": np.eye(4)[:3].tolist(),
                "deformation": {"model": "bspline"},
            }
        )
