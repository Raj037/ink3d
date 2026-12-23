"""Unit tests for M2/M3/M4 architectures, radial field, and anti-bleed scribble loss."""

from __future__ import annotations

import numpy as np
import torch

from ink3d.losses import (
    LABEL_AIR,
    LABEL_IGNORE,
    LABEL_INK,
    LABEL_NO_INK,
    LABEL_VERSO,
    ScribbleInkLoss,
)
from ink3d.models import (
    DinoLinearProbe3D,
    RectoDINO3D,
    ResUNet3D,
    compute_radial_field_zyx,
)


def test_radial_field_points_outward_from_umbilicus() -> None:
    rad = compute_radial_field_zyx((100.0, 50.0, 50.0), (2, 3, 3), lambda zs: np.zeros((len(zs), 2)))
    assert rad.shape == (3, 2, 3, 3)
    np.testing.assert_allclose(rad[0], 0.0)
    norms = np.sqrt(rad[1] ** 2 + rad[2] ** 2)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert np.all(rad[1] > 0) and np.all(rad[2] > 0)


def test_models_stride1_shapes_and_backward() -> None:
    ct = torch.randn(2, 1, 16, 16, 16)
    dino = torch.randn(2, 32, 2, 2, 2)
    radial = torch.randn(2, 3, 16, 16, 16)

    m2 = DinoLinearProbe3D(dino_dim=32, hidden_dim=16)
    out2 = m2(dino, (16, 16, 16))
    assert out2.shape == (2, 1, 16, 16, 16)
    out2.mean().backward()

    m3 = ResUNet3D(in_channels=1, widths=(8, 16, 24, 32))
    out3 = m3(ct)
    assert out3["ink_logits"].shape == (2, 1, 16, 16, 16)
    out3["ink_logits"].mean().backward()

    m4 = RectoDINO3D(dino_dim=32, widths=(8, 16, 24, 32), radial_dropout_p=0.5)
    m4.train()
    out4_full = m4(ct, dino_tokens=dino, radial_zyx=radial)
    assert out4_full["ink_logits"].shape == (2, 1, 16, 16, 16)
    assert out4_full["sheet_logits"].shape == (2, 1, 16, 16, 16)
    (out4_full["ink_logits"].mean() + out4_full["sheet_logits"].mean()).backward()

    # Modality-missing fallback (no umbilicus & no DINO tokens)
    m4.eval()
    out4_min = m4(ct, dino_tokens=None, radial_zyx=None)
    assert torch.isfinite(out4_min["ink_logits"]).all()


def test_anti_bleed_loss_penalizes_verso_predictions() -> None:
    labels = torch.full((1, 4, 4, 4), LABEL_IGNORE, dtype=torch.long)
    labels[0, 0, 0, 0] = LABEL_INK
    labels[0, 0, 0, 1] = LABEL_NO_INK
    labels[0, 0, 0, 2] = LABEL_VERSO
    labels[0, 0, 0, 3] = LABEL_AIR

    logits_clean = torch.zeros((1, 1, 4, 4, 4))
    logits_clean[0, 0, 0, 0, 0] = 3.0
    logits_clean[0, 0, 0, 0, 2] = -3.0

    logits_bleed = logits_clean.clone()
    logits_bleed[0, 0, 0, 0, 2] = 3.0  # false ink bleeding onto verso!

    sheet_logits = torch.zeros((1, 1, 4, 4, 4))
    crit = ScribbleInkLoss(bleed_weight=0.5, sheet_aux_weight=0.25)
    l_clean = crit(logits_clean, labels, sheet_logits=sheet_logits)
    l_bleed = crit(logits_bleed, labels, sheet_logits=sheet_logits)

    assert float(l_bleed["bleed_loss"]) > float(l_clean["bleed_loss"]) * 10.0
    assert float(l_bleed["total_loss"]) > float(l_clean["total_loss"])


def test_scribble_loss_finite_on_float16_and_ignored_inf() -> None:
    crit = ScribbleInkLoss()
    lbl = torch.full((1, 16, 16, 16), LABEL_IGNORE, dtype=torch.long)
    lbl[0, 0, 0, 0] = LABEL_INK
    lbl[0, 0, 0, 1] = LABEL_NO_INK
    logits_f16 = torch.full((1, 1, 16, 16, 16), 20.0, dtype=torch.float16)
    out_f16 = crit(logits_f16, lbl)
    assert torch.isfinite(out_f16["total_loss"])

    logits_f32 = torch.zeros((1, 1, 4, 4, 4), dtype=torch.float32)
    logits_f32[0, 0, 3, 3, 3] = float("inf")
    lbl2 = torch.full((1, 4, 4, 4), LABEL_IGNORE, dtype=torch.long)
    lbl2[0, 0, 0, 0] = LABEL_INK
    lbl2[0, 0, 0, 1] = LABEL_NO_INK
    out_inf = crit(logits_f32, lbl2)
    assert torch.isfinite(out_inf["total_loss"])
