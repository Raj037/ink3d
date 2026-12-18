"""End-to-end unit and smoke tests for Phase 1 & Phase 2 modules."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from ink3d.dataset_builder import _rasterize_labels, load_umbilicus_interpolator, select_crop_origins
from ink3d.dinovol_adapter import DummyDinoExtractor, robust_normalize_ct_3d
from ink3d.eval import (
    compute_neighbor_bleed_ratio,
    compute_pr_auc,
    compute_roc_auc,
    plot_qualitative_overlays,
    plot_shootout_metrics,
)
from ink3d.guards import ComplianceViolationError
from ink3d.infer import infer_volume_tiled, make_blend_window_3d
from ink3d.losses import LABEL_AIR, LABEL_IGNORE, LABEL_INK, LABEL_NO_INK, LABEL_VERSO
from ink3d.train import apply_3d_spatial_aug, build_aux_sheet_label_map


def test_robust_normalize_ct_3d_preserves_zero_mask() -> None:
    ct = torch.zeros((2, 1, 16, 16, 16), dtype=torch.float32)
    rng = torch.Generator().manual_seed(0)
    ct[0, 0, 2:14, 2:14, 2:14] = torch.randint(10, 240, (12, 12, 12), generator=rng).float()
    out = robust_normalize_ct_3d(ct)
    assert out.shape == ct.shape
    # Masked zero voxels stay strictly zero
    assert torch.all(out[ct == 0] == 0.0)
    # Entirely zero crop stays strictly zero (no NaN/Inf)
    assert torch.isfinite(out).all()
    assert torch.all(out[1] == 0.0)
    nz = out[0, 0, 2:14, 2:14, 2:14]
    assert abs(float(torch.median(nz).item())) < 0.05


def test_apply_3d_spatial_aug_radial_consistency() -> None:
    d, h, w = 8, 8, 8
    ct = np.arange(d * h * w, dtype=np.float32).reshape(d, h, w)
    lbl = np.full((d, h, w), LABEL_IGNORE, dtype=np.int8)
    lbl[2, 1, 6] = LABEL_INK
    # Radial vector pointing strictly +X (r_z=0, r_y=0, r_x=1)
    rad = np.zeros((3, d, h, w), dtype=np.float32)
    rad[2] = 1.0

    # k_rot=1 CCW in (Y, X): (y, x) -> (-x, y), so (r_y, r_x) = (0, 1) -> (-1, 0)
    _, lbl_r, rad_r = apply_3d_spatial_aug(ct, lbl, rad, k_rot=1, flip_z=False, flip_y=False, flip_x=False)
    assert rad_r is not None
    assert np.allclose(rad_r[0], 0.0)
    assert np.allclose(rad_r[1], -1.0)
    assert np.allclose(rad_r[2], 0.0)
    assert int((lbl_r == LABEL_INK).sum()) == 1

    # Flipping Y negates r_y
    _, _, rad_f = apply_3d_spatial_aug(ct, lbl, rad_r, k_rot=0, flip_z=False, flip_y=True, flip_x=False)
    assert rad_f is not None
    assert np.allclose(rad_f[1], 1.0)


def test_umbilicus_interpolator_and_rasterizer() -> None:
    umb = {
        "control_points": [
            {"x": 400.0, "y": 800.0, "z": 0.0, "score": 100},
            {"x": 440.0, "y": 840.0, "z": 400.0, "score": 100},
        ]
    }
    fn = load_umbilicus_interpolator(umb, pyramid_scale=0.25)
    yx = fn(np.array([0.0, 50.0, 100.0]))
    assert yx.shape == (3, 2)
    assert np.allclose(yx[0], [200.0, 100.0])
    assert np.allclose(yx[1], [205.0, 105.0])
    assert np.allclose(yx[2], [210.0, 110.0])

    # Priority: seed INK must win over grown NO_INK on the same voxel
    pts = np.array([[4.0, 4.0, 4.0], [4.0, 4.0, 4.0], [5.0, 5.0, 5.0]], dtype=np.float64)
    labels = np.array([LABEL_NO_INK, LABEL_INK, LABEL_VERSO], dtype=np.int8)
    grown = np.array([True, False, False], dtype=bool)
    lmap, counts = _rasterize_labels(pts, labels, grown, (0, 0, 0), 16)
    assert lmap[4, 4, 4] == LABEL_INK
    assert lmap[5, 5, 5] == LABEL_VERSO
    assert counts["ink"] == 1 and counts["verso"] == 1

    origins = select_crop_origins(pts, labels, crop_size=16, max_crops=2, seed=7)
    assert len(origins) >= 1


def test_metrics_and_neighbor_bleed_ratio() -> None:
    y = np.array([1, 1, 0, 0], dtype=np.int8)
    s_perfect = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32)
    assert abs(compute_roc_auc(y, s_perfect) - 1.0) < 1e-9
    assert abs(compute_pr_auc(y, s_perfect) - 1.0) < 1e-9

    # Tied scores give exactly 0.5 ROC-AUC
    s_tied = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    assert abs(compute_roc_auc(y, s_tied) - 0.5) < 1e-9

    # Synthetic sheet at z=16 with CT ridge along z
    ct = np.zeros((32, 32, 32), dtype=np.float32)
    zz = np.arange(32, dtype=np.float32)[:, None, None]
    ct += np.exp(-((zz - 16.0) ** 2) / (2.0 * 1.5**2)) * 200.0
    lbl = np.full((32, 32, 32), LABEL_IGNORE, dtype=np.int8)
    lbl[15, 16, 16] = LABEL_INK

    sharp = np.exp(-((zz - 15.0) ** 2) / (2.0 * 1.0**2)) * np.ones_like(ct)
    blurry = np.full_like(ct, 0.8)
    r_sharp = compute_neighbor_bleed_ratio(ct, sharp, lbl, offsets=(6, 8))
    r_blur = compute_neighbor_bleed_ratio(ct, blurry, lbl, offsets=(6, 8))
    assert r_sharp < 0.05
    assert abs(r_blur - 1.0) < 0.05


def test_infer_tiled_blending_and_compliance_guard() -> None:
    win = make_blend_window_3d(16)
    assert win.shape == (16, 16, 16)
    assert float(win.min()) > 0.0

    # Constant predictor -> exact 0.73 everywhere (partition of unity)
    vol = np.full((28, 30, 26), 120, dtype=np.uint8)
    out = infer_volume_tiled(
        vol,
        lambda crop, origin: np.full(crop.shape, 0.73, dtype=np.float32),
        crop_size=16,
        overlap=8,
        voxel_size_um=9.362,
    )
    assert out.shape == vol.shape
    assert float(np.max(np.abs(out - 0.73))) < 1e-5

    # Exceeding 2.5 mm limit raises ComplianceViolationError
    with pytest.raises(ComplianceViolationError):
        infer_volume_tiled(
            vol,
            lambda crop, origin: np.zeros(crop.shape, dtype=np.float32),
            crop_size=280,  # 280 * 9.362 um = 2.621 mm > 2.5 mm
            overlap=16,
            voxel_size_um=9.362,
        )


def test_smoke_train_eval_infer_pipeline(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    runs_dir = tmp_path / "runs"
    eval_dir = tmp_path / "eval"
    cache_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    records = []
    for split, scroll in [("train", "PHerc0139"), ("val_unseen", "PHerc0814"), ("val_unseen", "PHerc0009B")]:
        sc_dir = cache_dir / split / scroll
        sc_dir.mkdir(parents=True)
        for i in range(2 if split == "train" else 1):
            ct = rng.integers(10, 230, size=(32, 32, 32), dtype=np.uint8)
            lbl = np.full((32, 32, 32), LABEL_IGNORE, dtype=np.int8)
            lbl[16, 10:18, 12] = LABEL_INK
            lbl[16, 20:28, 12] = LABEL_NO_INK
            lbl[22, 10:16, 12] = LABEL_VERSO
            # Make ink slightly brighter so tiny smoke test learns a signal
            ct[lbl == LABEL_INK] = 245
            rad = np.zeros((3, 32, 32, 32), dtype=np.float16)
            rad[2] = 1.0
            rel = f"{split}/{scroll}/c{i}.npz"
            np.savez_compressed(cache_dir / rel, ct=ct, label_map=lbl, radial_zyx=rad)
            records.append(
                {
                    "path": rel,
                    "scroll": scroll,
                    "split": split,
                    "voxel_size_um": 8.640 if scroll == "PHerc0009B" else 9.362,
                    "energy_kev": 116 if scroll == "PHerc0009B" else 113,
                    "origin_zyx": [0, 0, 0],
                    "shape_zyx": [32, 32, 32],
                    "label_counts": {"ink": 8, "no_ink": 8, "verso": 6},
                    "has_radial": True,
                    "phase_variants": [],
                }
            )
    (cache_dir / "manifest.json").write_text(
        json.dumps({"crop_size": 32, "num_crops": len(records), "crops": records})
    )

    # Verify aux sheet label map helper keeps ink untouched
    with np.load(cache_dir / records[0]["path"]) as d:
        s_lbl = build_aux_sheet_label_map(d["ct"], d["label_map"], max_air_samples=32)
    assert int((s_lbl == LABEL_INK).sum()) == 8
    assert int((s_lbl == LABEL_AIR).sum()) >= 1

    # Verify DummyDinoExtractor shape contract
    dummy = DummyDinoExtractor(embed_dim=480)
    tok = dummy(torch.randn(1, 1, 32, 32, 32))
    assert tok.shape == (1, 480, 4, 4, 4)

    # Train 1 epoch each of M2, M3, M4 using CLI subprocesses on CPU
    for model_name in ["m2_dino_probe", "m3_resunet", "m4_rectodino"]:
        out_dir = runs_dir / model_name
        cmd = [
            sys.executable, "-m", "ink3d.train",
            "--model", model_name,
            "--cache-dir", str(cache_dir),
            "--out-dir", str(out_dir),
            "--epochs", "1",
            "--batch-size", "1",
            "--num-workers", "0",
            "--widths", "8", "16", "24", "32",
            "--device", "cpu",
        ]
        if model_name != "m3_resunet":
            cmd.append("--dummy-dino")
        subprocess.run(cmd, check=True)
        assert (out_dir / "best.pt").is_file()
        assert (out_dir / "latest.pt").is_file()
        assert (out_dir / "history.jsonl").is_file()

    # Evaluate M2, M3, M4
    subprocess.run(
        [
            sys.executable, "-m", "ink3d.eval",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(eval_dir),
            "--m2-ckpt", str(runs_dir / "m2_dino_probe" / "best.pt"),
            "--m3-ckpt", str(runs_dir / "m3_resunet" / "best.pt"),
            "--m4-ckpt", str(runs_dir / "m4_rectodino" / "best.pt"),
            "--dummy-dino",
            "--device", "cpu",
        ],
        check=True,
    )
    assert (eval_dir / "shootout_summary.json").is_file()
    assert (eval_dir / "shootout_table.md").is_file()
    assert (eval_dir / "shootout_metrics.png").is_file()
    assert (eval_dir / "shootout_qualitative_overlays.png").is_file()

    # Test compliant tiled inference CLI on local .npz
    pred_out = tmp_path / "pred.npz"
    preview_out = tmp_path / "pred_preview.png"
    subprocess.run(
        [
            sys.executable, "-m", "ink3d.infer",
            "--ckpt", str(runs_dir / "m4_rectodino" / "best.pt"),
            "--volume", str(cache_dir / records[1]["path"]),
            "--out", str(pred_out),
            "--crop-size", "32",
            "--overlap", "8",
            "--dummy-dino",
            "--device", "cpu",
            "--preview-png", str(preview_out),
        ],
        check=True,
    )
    assert pred_out.is_file() and preview_out.is_file()
    with np.load(pred_out) as p:
        assert p["ink_prob"].shape == (32, 32, 32)

    # Also test plot helpers directly with synthetic realistic data (for visual QA outside tmp)
    plot_dir = Path(__file__).resolve().parent.parent / "outputs" / "smoke_qa"
    plot_dir.mkdir(parents=True, exist_ok=True)
    demo_summary = {
        "models": {
            "M1_stos_zero_shot": {
                "overall": {"roc_auc": 0.72, "pr_auc": 0.58, "neighbor_bleed_ratio": 0.61},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.70, "pr_auc": 0.54, "neighbor_bleed_ratio": 0.64},
                    "PHerc0814": {"roc_auc": 0.74, "pr_auc": 0.61, "neighbor_bleed_ratio": 0.58},
                },
            },
            "M2_dino_probe": {
                "overall": {"roc_auc": 0.81, "pr_auc": 0.70, "neighbor_bleed_ratio": 0.48},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.79, "pr_auc": 0.67, "neighbor_bleed_ratio": 0.51},
                    "PHerc0814": {"roc_auc": 0.83, "pr_auc": 0.72, "neighbor_bleed_ratio": 0.45},
                },
            },
            "M3_resunet": {
                "overall": {"roc_auc": 0.84, "pr_auc": 0.75, "neighbor_bleed_ratio": 0.31},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.82, "pr_auc": 0.73, "neighbor_bleed_ratio": 0.34},
                    "PHerc0814": {"roc_auc": 0.86, "pr_auc": 0.77, "neighbor_bleed_ratio": 0.28},
                },
            },
            "M4_rectodino": {
                "overall": {"roc_auc": 0.90, "pr_auc": 0.83, "neighbor_bleed_ratio": 0.19},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.88, "pr_auc": 0.81, "neighbor_bleed_ratio": 0.21},
                    "PHerc0814": {"roc_auc": 0.92, "pr_auc": 0.85, "neighbor_bleed_ratio": 0.17},
                },
            },
        }
    }
    plot_shootout_metrics(demo_summary, plot_dir / "layout_check_metrics.png")
    demo_ex = [
        {
            "scroll": "PHerc0814",
            "z_local": 16,
            "ct_slice": rng.integers(30, 220, size=(32, 32), dtype=np.uint8),
            "ink_yx": np.array([[10, 12], [11, 12], [12, 12]]),
            "neg_yx": np.array([[22, 12], [23, 12]]),
            "preds": {m: rng.random((32, 32)).astype(np.float32) for m in demo_summary["models"]},
        }
    ]
    plot_qualitative_overlays(demo_ex, list(demo_summary["models"].keys()), plot_dir / "layout_check_overlays.png")
