"""Scribble-balanced BCE loss with explicit anti-bleed penalty against verso / neighbor sheets."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# Integer class taxonomy matching ScrollPrize ``stos`` parquet labels
LABEL_IGNORE = -1
LABEL_INK = 1
LABEL_NO_INK = 0
LABEL_VERSO = 2
LABEL_VERSO_FIBRE = 3
LABEL_AIR = 4

DEFAULT_CLASS_SHARES: dict[int, float] = {
    LABEL_INK: 0.50,
    LABEL_NO_INK: 0.30,
    LABEL_VERSO: 0.10,
    LABEL_VERSO_FIBRE: 0.05,
    LABEL_AIR: 0.05,
}


class ScribbleInkLoss(nn.Module):
    """Balanced sparse-voxel loss favoring single-sheet recto localization without verso bleed."""

    def __init__(
        self,
        *,
        bleed_weight: float = 0.50,
        air_bleed_weight: float = 0.0,
        sheet_aux_weight: float = 0.25,
        label_smoothing: float = 0.0,
        class_shares: dict[int, float] | None = None,
    ) -> None:
        super().__init__()
        self.bleed_weight = float(bleed_weight)
        self.air_bleed_weight = float(air_bleed_weight)
        self.sheet_aux_weight = float(sheet_aux_weight)
        self.label_smoothing = float(label_smoothing)
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing!r}")
        self.class_shares = dict(DEFAULT_CLASS_SHARES if class_shares is None else class_shares)

    def forward(
        self,
        ink_logits: torch.Tensor,
        label_map: torch.Tensor,
        *,
        sheet_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total and component losses on sparse labeled voxels.

        Parameters
        ----------
        ink_logits:
            ``(B, 1, D, H, W)`` raw ink logits.
        label_map:
            ``(B, D, H, W)`` integer taxonomy (``-1`` ignored, ``1`` ink, ``0/2/3/4`` negatives).
        sheet_logits:
            Optional ``(B, 1, D, H, W)`` logits predicting papyrus sheet presence (``ink|no_ink|verso|verso_fibre`` vs ``air``).
        """
        logits = ink_logits[:, 0]
        device = logits.device
        # Avoid summing all voxels in float16 or touching inf/nan on LABEL_IGNORE voxels.
        zero = logits.reshape(-1)[:0].float().sum()

        present_classes = [c for c in self.class_shares if bool((label_map == c).any())]
        if not present_classes:
            return {
                "total_loss": zero,
                "bce_loss": zero,
                "bleed_loss": zero,
                "air_bleed_loss": zero,
                "sheet_loss": zero,
            }

        share_sum = sum(self.class_shares[c] for c in present_classes)
        bce_total = zero
        eps = self.label_smoothing
        for cls_id in present_classes:
            mask = label_map == cls_id
            if cls_id == LABEL_INK:
                target_val = 1.0 - 0.5 * eps
            elif cls_id == LABEL_NO_INK:
                target_val = 0.5 * eps
            else:
                # Hard negatives (verso, verso_fibre, air) stay strictly 0.0
                target_val = 0.0
            cls_logits = logits[mask].float()
            cls_targets = torch.full_like(cls_logits, target_val)
            w = self.class_shares[cls_id] / max(share_sum, 1e-9)
            bce_total = bce_total + w * F.binary_cross_entropy_with_logits(cls_logits, cls_targets)

        # Explicit anti-bleed penalty: suppress confident ink predictions on verso / verso_fibre voxels
        bleed_mask = (label_map == LABEL_VERSO) | (label_map == LABEL_VERSO_FIBRE)
        if bool(bleed_mask.any()) and self.bleed_weight > 0.0:
            probs = torch.sigmoid(logits[bleed_mask].float())
            bleed_loss = (probs * probs).mean()
        else:
            bleed_loss = zero

        # Explicit air suppression penalty: suppress ink false positives inside empty air cavities
        air_mask = label_map == LABEL_AIR
        if bool(air_mask.any()) and self.air_bleed_weight > 0.0:
            air_probs = torch.sigmoid(logits[air_mask].float())
            air_bleed_loss = (air_probs * air_probs).mean()
        else:
            air_bleed_loss = zero

        # Auxiliary sheet-presence supervision (papyrus vs air) using ONLY known classes from this crop
        if sheet_logits is not None and self.sheet_aux_weight > 0.0:
            known_mask = torch.zeros_like(label_map, dtype=torch.bool)
            for cls_id in self.class_shares:
                known_mask = known_mask | (label_map == cls_id)
            if bool(known_mask.any()):
                s_logits = sheet_logits[:, 0][known_mask].float()
                s_targets = (label_map[known_mask] != LABEL_AIR).float()
                sheet_loss = F.binary_cross_entropy_with_logits(s_logits, s_targets)
            else:
                sheet_loss = zero
        else:
            sheet_loss = zero

        total = (
            bce_total
            + self.bleed_weight * bleed_loss
            + self.air_bleed_weight * air_bleed_loss
            + self.sheet_aux_weight * sheet_loss
        )
        return {
            "total_loss": total,
            "bce_loss": bce_total.to(device=device),
            "bleed_loss": bleed_loss.to(device=device),
            "air_bleed_loss": air_bleed_loss.to(device=device),
            "sheet_loss": sheet_loss.to(device=device),
        }
