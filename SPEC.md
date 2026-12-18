# `ink3d` Specification — Vesuvius Challenge 3D Ink Detection Prize (`$150,000`)

**Deadline:** January 10, 2027 (11:59 PM Pacific)  
**Target Architecture:** `RectoDINO-3D` (M4) — dual-stream native `8.64–9.36 µm` 3D ResUNet (`stride=1`) fused with whitelisted `DINOVOL-8um` semantic features, optional umbilicus radial unit vector `r_hat` (Exception 1, 30% modality dropout), auxiliary local sheet head, and explicit anti-bleed loss.

## 1. Frozen Compliance Rules (`scrollprize.org/prizes`)

1. **Inference crop bound:** Single 3D crop `<= 2.5 mm` per side (e.g. `256^3` at `9.362 µm` = `2.40 mm`; `256^3` at `8.640 µm` = `2.21 mm`).
2. **Permitted exceptions:**
   - **Exception 1:** Umbilicus control-point file providing scroll center per Z slice.
   - **Exception 2:** Weighted overlap blending across adjacent inference tiles.
   - **Intermediate predictions:** Local sheet/normal prediction from inside the same crop.
3. **Universal weights:** Identical model weights & hyperparameters across all 13 Grand Prize evaluation scrolls.
4. **Forbidden training regions (strict fail-closed guard):** Highest-Z third `z >= (2 * Z_max) // 3` of all 13 eligible 2027 Grand Prize 8–9 µm volumes (and any scan covering the same physical region):
   - **9.362 µm / 1.2 m / 113 keV:** `PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0358`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1545`.
   - **8.640 µm / 1.2 m / 116 keV:** `PHerc0268`, `PHerc0800`, `PHerc1218`, `PHerc1447`.
5. **Whitelisted pretrained models:** `scrollprize/dinovol_8um_ps192_102126`, `scrollprize/dinovol_ps8_9.6um_101626`, `scrollprize/ink_9um`, `m7` surface model, `reader-v3`/`v4`, and non-scroll pretrained backbones.

## 2. Training & Leave-One-Scroll-Out CV Corpus (Zero GP Overlap)

| Scroll | `stos` Labeled Scan | Native 8–9 µm Target Scan | S3 Transform | CV Split |
|---|---|---|---|---|
| `PHerc0139` | `20260102150214` (`2.399 µm`) | `20250728140407` (`9.362 µm, 1.2 m, 113 keV`) + `pag0` / `pag50` | `20260102150214-to-20250728140407-r2` (forward) | `train` |
| `PHerc0500P2` | `20250526151718` (`2.215 µm`) | `20250820143440` (`9.362 µm, 1.2 m, 113 keV`) | `20250526151718-to-20250820143440-r2` (forward) | `train` |
| `PHerc1667` | `20251217075048` (`2.399 µm`) | same volume level 2 (`9.596 µm`) | identity (`scale=0.25`) | `train` |
| `PHercParis4` | `20260411134726` (`2.400 µm`) | same volume level 2 (`9.600 µm`) | identity (`scale=0.25`) | `train` |
| **`PHerc0814`** | `20260309142202` (`2.399 µm`) | `20250804134230` (`9.362 µm, 1.2 m, 113 keV`) | `20260309142202-to-20250804134230-r2` (forward) | **`val_unseen`** |
| **`PHerc0009B`** | `20250820154339` (`2.401 µm`) | `20250521125136` (`8.640 µm, 1.2 m, 116 keV`) | `20250521125136-to-20250820154339-r2` (**inverse**) | **`val_unseen`** |

## 3. Controlled Shootout Criteria (M1–M4, Stage-2 M5)

- **M1 (Baseline Floor):** Zero-shot `scrollprize/stos` (`field_stride=4`).
- **M2 (Diagnostic Probe):** Frozen `DINOVOL-8um` linear/MLP probe (`DinoLinearProbe3D`).
- **M3 (Ablation Control):** From-scratch `stride=1` 3D ResUNet (`ResUNet3D`).
- **M4 (Primary Bet):** `RectoDINO-3D` (`stride=1` 3D ResUNet + `DINOVOL-8um` multi-scale fusion + umbilicus `r_hat` w/ 30% dropout + auxiliary sheet head + anti-bleed loss).
- **M5 (Conditional Stage-2):** M4 + lower-2/3 Grand Prize distillation (only after M4 beats M1–M3 on unseen CV).

Metrics: ROC-AUC, PR-AUC (`ink` vs `no_ink`/`verso`/`verso_fibre`/`air`), single-sheet localization / bleed ratio (recto logit vs `verso`/`verso_fibre`), and visual letter clarity.
