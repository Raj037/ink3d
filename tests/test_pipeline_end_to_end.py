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

    # Redirect visual QA plot outputs into tmp_path so pytest never pollutes the working tree
    plot_dir = tmp_path / "smoke_qa"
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


def test_phase3_rectodino_v2_loss_air_mining_and_cli(tmp_path: Path) -> None:
    from ink3d.eval import compute_air_fp_rate
    from ink3d.infer import extract_tangential_slab, save_tangential_preview_png
    from ink3d.losses import ScribbleInkLoss
    from ink3d.models import RectoDINOv2
    from ink3d.train import compute_physics_balanced_weights, inject_air_negatives

    # 1. Multi-scale DummyDinoExtractor + RectoDINOv2 shapes & sheet-gating behavior
    dummy = DummyDinoExtractor(embed_dim=128, skip_channels=(16, 32, 64))
    x = torch.randn(1, 1, 32, 32, 32)
    ms = dummy.forward_multiscale(x)
    assert ms["tokens"].shape == (1, 128, 4, 4, 4)
    assert [s.shape for s in ms["skips"]] == [
        (1, 16, 32, 32, 32),
        (1, 32, 16, 16, 16),
        (1, 64, 8, 8, 8),
    ]
    model = RectoDINOv2(
        dino_dim=128,
        dino_skip_channels=(16, 32, 64),
        widths=(8, 16, 24, 32),
        dropout_p=0.15,
    )
    out = model(x, dino_tokens=ms["tokens"], dino_skips=ms["skips"], radial_zyx=torch.zeros(1, 3, 32, 32, 32))
    assert set(out.keys()) == {"ink_logits", "raw_ink_logits", "sheet_logits"}
    # Sheet gate must strictly suppress ink_logits when sheet_logits < 0
    assert torch.all(out["ink_logits"][out["sheet_logits"] < 0] < out["raw_ink_logits"][out["sheet_logits"] < 0])

    # 2. Label smoothing & air_bleed_weight in ScribbleInkLoss
    crit = ScribbleInkLoss(bleed_weight=0.5, air_bleed_weight=0.5, sheet_aux_weight=0.25, label_smoothing=0.08)
    lbl_t = torch.full((1, 4, 4, 4), LABEL_IGNORE, dtype=torch.long)
    lbl_t[0, 0, 0, 0] = LABEL_INK
    lbl_t[0, 0, 0, 1] = LABEL_NO_INK
    lbl_t[0, 0, 0, 2] = LABEL_AIR
    lbl_t[0, 0, 0, 3] = LABEL_VERSO
    fake_logits = torch.full((1, 1, 4, 4, 4), 2.0, requires_grad=True)
    ld = crit(fake_logits, lbl_t)
    assert float(ld["air_bleed_loss"].item()) > 0.7
    assert float(ld["bleed_loss"].item()) > 0.7
    ld["total_loss"].backward()

    # 3. Conservative air mining ignores border zeros & preserves labeled ink
    ct_air = np.full((24, 24, 24), 150, dtype=np.uint8)
    ct_air[0:2, :, :] = 0  # masked border
    ct_air[10:16, 10:16, 10:16] = 15  # dark air cavity
    lbl_air = np.full((24, 24, 24), LABEL_IGNORE, dtype=np.int8)
    lbl_air[12, 12, 12] = LABEL_INK
    mined = inject_air_negatives(ct_air, lbl_air, max_air_samples=50)
    assert mined[12, 12, 12] == LABEL_INK
    assert int((mined[0:2, :, :] == LABEL_AIR).sum()) == 0
    assert int((mined == LABEL_AIR).sum()) > 0

    prob_bad = np.full_like(ct_air, 0.9, dtype=np.float32)
    assert abs(compute_air_fp_rate(ct_air, prob_bad, lbl_air) - 0.9) < 1e-5

    # 4. Physics-balanced weights sum to 1.0
    recs = [
        {"scroll": "PHerc0139"},
        {"scroll": "PHerc0500P2"},
        {"scroll": "PHerc1667"},
        {"scroll": "PHercParis4"},
    ]
    ws = compute_physics_balanced_weights(recs, include_val_scrolls=False)
    assert abs(sum(ws) - 1.0) < 1e-9
    assert abs(ws[0] + ws[1] - 0.50) < 1e-9
    assert abs(ws[2] - 0.35) < 1e-9

    # 5. CLI smoke: train M5 (--ram-cache, --grad-accum, --mine-air-negatives, --physics-balanced, --ema-decay)
    cache_dir = tmp_path / "cache_v3"
    runs_dir = tmp_path / "runs_v3"
    eval_dir = tmp_path / "eval_v3"
    rng = np.random.default_rng(7)
    records = []
    for split, scroll in [
        ("train", "PHerc0139"),
        ("train", "PHerc1667"),
        ("val_unseen", "PHerc0814"),
        ("val_unseen", "PHerc0009B"),
    ]:
        sc_dir = cache_dir / split / scroll
        sc_dir.mkdir(parents=True)
        ct = rng.integers(100, 200, size=(32, 32, 32), dtype=np.uint8)
        ct[2:8, 2:8, 2:8] = 12  # air cavity
        lbl = np.full((32, 32, 32), LABEL_IGNORE, dtype=np.int8)
        lbl[16, 10:18, 12] = LABEL_INK
        lbl[16, 20:28, 12] = LABEL_NO_INK
        lbl[22, 10:16, 12] = LABEL_VERSO
        ct[lbl == LABEL_INK] = 245
        rel = f"{split}/{scroll}/c0.npz"
        np.savez_compressed(cache_dir / rel, ct=ct, label_map=lbl)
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
                "has_radial": False,
                "phase_variants": [],
            }
        )
    (cache_dir / "manifest.json").write_text(json.dumps({"crop_size": 32, "num_crops": len(records), "crops": records}))

    m5_dir = runs_dir / "m5"
    subprocess.run(
        [
            sys.executable, "-m", "ink3d.train",
            "--model", "m5_rectodino_v2",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(m5_dir),
            "--epochs", "1",
            "--batch-size", "1",
            "--grad-accum", "2",
            "--num-workers", "0",
            "--widths", "8", "16", "24", "32",
            "--label-smoothing", "0.08",
            "--air-bleed-weight", "0.50",
            "--dropout", "0.15",
            "--ema-decay", "0.99",
            "--ram-cache",
            "--mine-air-negatives",
            "--physics-balanced",
            "--dummy-dino",
            "--device", "cpu",
        ],
        check=True,
    )
    assert (m5_dir / "best.pt").is_file()

    # Warm-start --init-from smoke test
    m5b_dir = runs_dir / "m5b"
    subprocess.run(
        [
            sys.executable, "-m", "ink3d.train",
            "--model", "m5_rectodino_v2",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(m5b_dir),
            "--init-from", str(m5_dir / "best.pt"),
            "--epochs", "1",
            "--batch-size", "1",
            "--num-workers", "0",
            "--widths", "8", "16", "24", "32",
            "--ram-cache",
            "--dummy-dino",
            "--device", "cpu",
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable, "-m", "ink3d.eval",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(eval_dir),
            "--m5-ckpt", str(m5_dir / "best.pt"),
            "--m5b-ckpt", str(m5b_dir / "best.pt"),
            "--dummy-dino",
            "--tta",
            "--device", "cpu",
        ],
        check=True,
    )
    ev_summary = json.loads((eval_dir / "shootout_summary.json").read_text())
    assert ev_summary["tta"] is True
    assert "air_fp_rate" in ev_summary["models"]["M5_rectodino_v2"]["overall"]
    assert "M5_M5b_ensemble" in ev_summary["models"]
    assert "air_fp_rate" in ev_summary["models"]["M5_M5b_ensemble"]["overall"]

    # Tangential slab extractor & infer CLI --tta --tangential-preview-png
    zz = np.arange(32, dtype=np.float32)[:, None, None]
    sheet_ct = (np.exp(-((zz - 16.0) ** 2) / (2.0 * 1.5**2)) * 200.0 + 20.0) * np.ones((32, 32, 32), dtype=np.float32)
    sheet_pr = np.exp(-((zz - 16.0) ** 2) / (2.0 * 1.0**2)) * np.ones((32, 32, 32), dtype=np.float32)
    tan_ct, tan_pr, normal = extract_tangential_slab(sheet_ct, sheet_pr)
    assert tan_ct.shape == tan_pr.shape == (32, 32)
    assert abs(float(normal[0])) > 0.95  # normal points along Z

    tan_png = tmp_path / "tan.png"
    subprocess.run(
        [
            sys.executable, "-m", "ink3d.infer",
            "--ckpt", str(m5_dir / "best.pt"),
            "--volume", str(cache_dir / records[2]["path"]),
            "--out", str(tmp_path / "pred_v3.npz"),
            "--crop-size", "32",
            "--overlap", "8",
            "--tta",
            "--dummy-dino",
            "--device", "cpu",
            "--tangential-preview-png", str(tan_png),
        ],
        check=True,
    )
    assert tan_png.is_file()

    # Visual QA plots for Phase 3 6-model 2x2 layout and tangential slab view
    plot_dir = tmp_path / "smoke_qa"
    plot_dir.mkdir(parents=True, exist_ok=True)
    demo_v3 = {
        "models": {
            "M1_stos_zero_shot": {
                "overall": {"roc_auc": 0.59, "pr_auc": 0.32, "neighbor_bleed_ratio": 1.30, "air_fp_rate": 0.14},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.80, "pr_auc": 0.58, "neighbor_bleed_ratio": 0.96, "air_fp_rate": 0.12},
                    "PHerc0814": {"roc_auc": 0.50, "pr_auc": 0.28, "neighbor_bleed_ratio": 1.50, "air_fp_rate": 0.16},
                },
            },
            "M2_dino_probe": {
                "overall": {"roc_auc": 0.76, "pr_auc": 0.56, "neighbor_bleed_ratio": 0.78, "air_fp_rate": 0.22},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.83, "pr_auc": 0.67, "neighbor_bleed_ratio": 0.91, "air_fp_rate": 0.20},
                    "PHerc0814": {"roc_auc": 0.74, "pr_auc": 0.54, "neighbor_bleed_ratio": 0.70, "air_fp_rate": 0.24},
                },
            },
            "M3_resunet": {
                "overall": {"roc_auc": 0.69, "pr_auc": 0.50, "neighbor_bleed_ratio": 0.97, "air_fp_rate": 0.18},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.81, "pr_auc": 0.68, "neighbor_bleed_ratio": 0.87, "air_fp_rate": 0.16},
                    "PHerc0814": {"roc_auc": 0.64, "pr_auc": 0.44, "neighbor_bleed_ratio": 1.03, "air_fp_rate": 0.20},
                },
            },
            "M4_rectodino": {
                "overall": {"roc_auc": 0.80, "pr_auc": 0.57, "neighbor_bleed_ratio": 1.17, "air_fp_rate": 0.42},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.87, "pr_auc": 0.69, "neighbor_bleed_ratio": 0.83, "air_fp_rate": 0.40},
                    "PHerc0814": {"roc_auc": 0.78, "pr_auc": 0.53, "neighbor_bleed_ratio": 1.36, "air_fp_rate": 0.44},
                },
            },
            "M5_rectodino_v2": {
                "overall": {"roc_auc": 0.88, "pr_auc": 0.71, "neighbor_bleed_ratio": 0.62, "air_fp_rate": 0.03},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.91, "pr_auc": 0.78, "neighbor_bleed_ratio": 0.58, "air_fp_rate": 0.02},
                    "PHerc0814": {"roc_auc": 0.86, "pr_auc": 0.67, "neighbor_bleed_ratio": 0.66, "air_fp_rate": 0.04},
                },
            },
            "M5b_rectodino_v2_ft": {
                "overall": {"roc_auc": 0.90, "pr_auc": 0.74, "neighbor_bleed_ratio": 0.55, "air_fp_rate": 0.02},
                "per_scroll": {
                    "PHerc0009B": {"roc_auc": 0.92, "pr_auc": 0.80, "neighbor_bleed_ratio": 0.52, "air_fp_rate": 0.02},
                    "PHerc0814": {"roc_auc": 0.88, "pr_auc": 0.70, "neighbor_bleed_ratio": 0.59, "air_fp_rate": 0.03},
                },
            },
        }
    }
    plot_shootout_metrics(demo_v3, plot_dir / "layout_check_metrics_v3.png")
    save_tangential_preview_png(sheet_ct, sheet_pr, plot_dir / "layout_check_tangential.png", "Demo Sheet (9.362 um)")

    demo_rel = {"models": dict(demo_v3["models"])}
    demo_rel["models"]["M5_M5b_ensemble"] = {
        "overall": {"roc_auc": 0.91, "pr_auc": 0.76, "neighbor_bleed_ratio": 0.54, "air_fp_rate": 0.02},
        "per_scroll": {
            "PHerc0009B": {"roc_auc": 0.93, "pr_auc": 0.81, "neighbor_bleed_ratio": 0.50, "air_fp_rate": 0.01},
            "PHerc0814": {"roc_auc": 0.89, "pr_auc": 0.72, "neighbor_bleed_ratio": 0.58, "air_fp_rate": 0.02},
        },
    }
    plot_shootout_metrics(demo_rel, plot_dir / "layout_check_metrics_release.png")
    demo_ov = [
        {
            "scroll": sc,
            "z_local": 16,
            "ct_slice": rng.integers(30, 220, size=(32, 32), dtype=np.uint8),
            "ink_yx": np.array([[10, 12], [11, 12], [12, 12]]),
            "neg_yx": np.array([[22, 12], [23, 12]]),
            "preds": {m: rng.random((32, 32)).astype(np.float32) for m in demo_rel["models"]},
        }
        for sc in ["PHerc0009B", "PHerc0814"]
    ]
    plot_qualitative_overlays(demo_ov, list(demo_rel["models"].keys()), plot_dir / "layout_check_overlays_release.png")


def test_pr_auc_and_roc_auc_tie_order_invariance() -> None:
    # All-tied scores must return exact prevalence (0.5) regardless of ordering
    y_a, s_all = np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])
    y_b = np.array([0, 0, 1, 1])
    assert abs(compute_pr_auc(y_a, s_all) - 0.5) < 1e-12
    assert abs(compute_pr_auc(y_b, s_all) - 0.5) < 1e-12
    assert abs(compute_roc_auc(y_a, s_all) - 0.5) < 1e-12
    assert abs(compute_roc_auc(y_b, s_all) - 0.5) < 1e-12

    # Partially tied scores: reordering tied examples cannot change AP or ROC-AUC
    s_part = np.array([0.9, 0.5, 0.5, 0.1])
    y_p1 = np.array([1, 0, 1, 0])
    y_p2 = np.array([1, 1, 0, 0])
    # Threshold 0.9: tp=1, fp=0, p=1.0, dr=0.5; threshold 0.5: tp=2, fp=1, p=2/3, dr=0.5 -> AP=5/6
    assert abs(compute_pr_auc(y_p1, s_part) - (5.0 / 6.0)) < 1e-12
    assert abs(compute_pr_auc(y_p2, s_part) - (5.0 / 6.0)) < 1e-12
    assert abs(compute_roc_auc(y_p1, s_part) - compute_roc_auc(y_p2, s_part)) < 1e-12

    # Non-finite prediction scores must fail closed instead of being silently dropped
    for bad in (float("nan"), float("inf"), float("-inf")):
        s_bad = np.array([0.9, bad, 0.2, 0.1])
        with pytest.raises(ValueError, match="Non-finite"):
            compute_pr_auc(y_p1, s_bad)
        with pytest.raises(ValueError, match="Non-finite"):
            compute_roc_auc(y_p1, s_bad)
    # Non-binary labels must fail closed
    with pytest.raises(ValueError, match="binary"):
        compute_roc_auc(np.array([0, 2, 1]), np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="binary"):
        compute_pr_auc(np.array([0, 2, 1]), np.array([0.1, 0.2, 0.3]))


def test_infer_npz_respects_bbox_and_origin(tmp_path: Path) -> None:
    from ink3d.models import ResUNet3D

    vol = np.full((12, 12, 12), 100, dtype=np.uint8)
    vol_path = tmp_path / "input.npz"
    np.savez_compressed(vol_path, ct=vol)

    model = ResUNet3D(in_channels=1, widths=(8, 16, 24, 32))
    ckpt_path = tmp_path / "m3_tiny.pt"
    torch.save(
        {
            "model_type": "m3_resunet",
            "model_state_dict": model.state_dict(),
            "widths": [8, 16, 24, 32],
            "dropout_p": 0.0,
        },
        ckpt_path,
    )

    out_path = tmp_path / "out.npz"
    cmd = [
        sys.executable,
        "-m",
        "ink3d.infer",
        "--volume",
        str(vol_path),
        "--ckpt",
        str(ckpt_path),
        "--bbox",
        "2", "3", "4", "8", "10", "11",
        "--crop-size",
        "8",
        "--overlap",
        "0",
        "--voxel-size-um",
        "9.362",
        "--device",
        "cpu",
        "--out",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    with np.load(out_path) as d:
        assert tuple(d["ink_prob"].shape) == (6, 7, 7)
        assert tuple(d["origin_zyx"].tolist()) == (2, 3, 4)


def test_eval_batch_parity_and_crop_counts(tmp_path: Path) -> None:
    from ink3d.eval import _predict_ink3d, _predict_ink3d_batch, main as eval_main
    from ink3d.models import ResUNet3D

    rng = np.random.default_rng(7)
    ct_list = [rng.integers(20, 220, size=(16, 16, 16), dtype=np.uint8) for _ in range(3)]
    rad_list: list[np.ndarray | None] = [None, None, None]

    torch.manual_seed(11)
    model = ResUNet3D(in_channels=1, widths=(8, 16, 24, 32)).eval()
    device = torch.device("cpu")

    for tta in (False, True):
        singles = [
            _predict_ink3d("m3_resunet", model, c, r, dino_extractor=None, device=device, tta=tta)
            for c, r in zip(ct_list, rad_list)
        ]
        batched = _predict_ink3d_batch(
            "m3_resunet", model, ct_list, rad_list, dino_extractor=None, device=device, tta=tta
        )
        assert len(batched) == len(singles)
        for s_p, b_p in zip(singles, batched):
            np.testing.assert_allclose(b_p, s_p, atol=1e-5)

    # Verify eval.main writes n_bleed_crops & n_air_crops in shootout_summary.json
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    crops_meta = []
    for idx, ct in enumerate(ct_list):
        lbl = np.full(ct.shape, -1, dtype=np.int8)
        lbl[4:8, 4:8, 4:8] = 1
        lbl[10:14, 10:14, 10:14] = 0
        rel_name = f"crop_{idx}.npz"
        np.savez_compressed(cache_dir / rel_name, ct=ct, label_map=lbl)
        crops_meta.append(
            {
                "path": rel_name,
                "split": "val_unseen",
                "scroll": "PHerc0009B" if idx < 2 else "PHerc0814",
                "voxel_size_um": 9.362,
            }
        )
    (cache_dir / "manifest.json").write_text(json.dumps({"crops": crops_meta}))

    ckpt_path = tmp_path / "m3_tiny.pt"
    torch.save(
        {
            "model_type": "m3_resunet",
            "model_state_dict": model.state_dict(),
            "widths": [8, 16, 24, 32],
            "dropout_p": 0.0,
        },
        ckpt_path,
    )
    out_dir = tmp_path / "eval_out"
    eval_main(
        [
            "--cache-dir", str(cache_dir),
            "--out-dir", str(out_dir),
            "--m3-ckpt", str(ckpt_path),
            "--batch-size", "2",
            "--device", "cpu",
        ]
    )
    summary = json.loads((out_dir / "shootout_summary.json").read_text())
    ov = summary["models"]["M3_resunet"]["overall"]
    assert ov["n_bleed_crops"] == 3
    assert "n_air_crops" in ov
    assert summary["models"]["M3_resunet"]["per_scroll"]["PHerc0009B"]["n_bleed_crops"] == 2
    assert summary["models"]["M3_resunet"]["per_scroll"]["PHerc0814"]["n_bleed_crops"] == 1


def test_infer_multi_checkpoint_ensemble_matches_mean(tmp_path: Path) -> None:
    from ink3d.models import ResUNet3D

    vol = np.random.default_rng(3).integers(20, 220, size=(12, 12, 12), dtype=np.uint8)
    vol_path = tmp_path / "input.npz"
    np.savez_compressed(vol_path, ct=vol)

    ckpts = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        m = ResUNet3D(in_channels=1, widths=(8, 16, 24, 32))
        cp = tmp_path / f"m3_{seed}.pt"
        torch.save(
            {
                "model_type": "m3_resunet",
                "model_state_dict": m.state_dict(),
                "widths": [8, 16, 24, 32],
                "dropout_p": 0.0,
            },
            cp,
        )
        ckpts.append(cp)

    def _run_infer(ckpt_args: list[str], out_p: Path) -> np.ndarray:
        res = subprocess.run(
            [
                sys.executable, "-m", "ink3d.infer",
                "--volume", str(vol_path),
                "--ckpt", *ckpt_args,
                "--crop-size", "8",
                "--overlap", "0",
                "--voxel-size-um", "9.362",
                "--device", "cpu",
                "--out", str(out_p),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
        with np.load(out_p) as d:
            return d["ink_prob"].astype(np.float32)

    p1 = _run_infer([str(ckpts[0])], tmp_path / "p1.npz")
    p2 = _run_infer([str(ckpts[1])], tmp_path / "p2.npz")
    pe = _run_infer([str(ckpts[0]), str(ckpts[1])], tmp_path / "pe.npz")
    np.testing.assert_allclose(pe, 0.5 * (p1 + p2), atol=2e-3)


def test_metrics_reject_nan_and_wrapped_labels_and_tangential_guards() -> None:
    from ink3d.infer import extract_tangential_slab

    with pytest.raises(ValueError, match="Non-finite"):
        compute_roc_auc(np.array([float("nan"), 1.0]), np.array([0.1, 0.9]))
    with pytest.raises(ValueError, match="binary"):
        compute_pr_auc(np.array([256, 257]), np.array([0.1, 0.9]))

    ct_nan = np.ones((8, 8, 8), dtype=np.float32)
    ct_nan[4, 4, 4] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        extract_tangential_slab(ct_nan, np.zeros((8, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="axes >= 2"):
        extract_tangential_slab(np.ones((1, 8, 8), dtype=np.float32), np.zeros((1, 8, 8), dtype=np.float32))

