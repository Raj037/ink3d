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
