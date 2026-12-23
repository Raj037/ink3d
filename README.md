# ink3d — RectoDINO-v2: Native 8.64–9.36 µm 3D Ink Detection for Herculaneum Scrolls

Rule-compliant, segmentation-free **3D ink detection** operating directly at native **8.64–9.36 µm** voxel resolution for the [Vesuvius Challenge](https://scrollprize.org/) **3D Ink Detection Prize** and **December 2026 Monthly Progress Prize**.

On a fixed **4-scroll train / 2-unseen-scroll validation split** (**78 unseen crops** from `PHerc0814` `9.362 µm / 113 keV` and `PHerc0009B` `8.640 µm / 116 keV`; `50,962` ink + `144,770` negative voxels; also used for `best.pt` checkpoint selection), the **`RectoDINO-v2` ensemble (`M5_M5b_ensemble`)** achieves:

- **+0.2330 ROC-AUC over official `stos-25.57m-linear-fs4`** (`0.8195` vs `0.5865` overall; **`0.8220` (`M5b`) / `0.8165` (ensemble) vs `0.5003` on `PHerc0814`**, matching 9 of 13 Grand Prize scans).
- **2.7–2.9× lower Neighbor-Sheet Bleed Ratio on `PHerc0814`** (`0.5151` `M5b` / `0.5480` ensemble vs `1.5051` `stos`).
- **3.0–3.8× lower Mean Air-Cavity Ink Probability than `stos`** (`0.0134` `M5b` / `0.0167` ensemble vs `0.0505` `stos`; **7.5× lower** [`M5b`] / **6.0× lower** [ensemble] than Phase 2 `M4` `0.1008`).

![Unseen-Scroll Validation Shootout Metrics](docs/figures/shootout_metrics.png)

---

## 1. Motivation: The Scan-Physics & Resolution Gap

All 13 eligible 2027 Grand Prize scroll volumes were scanned at **`9.362 µm / 1.2 m / 113 keV`** (9 scrolls) or **`8.640 µm / 1.2 m / 116 keV`** (4 scrolls). The existing public 3D ink checkpoint (`scrollprize/stos`, `stos-25.57m-linear-fs4.pt`) was trained primarily on `2.4 µm / 0.2 m / 77–78 keV` data and predicts at `field_stride = 4` (`~37.4 µm` spatial stride at `9.362 µm`), causing two failure modes:

1. **Cross-energy domain collapse:** Zero-shot `stos` drops to `0.5003` ROC-AUC (chance) on `PHerc0814` (`9.362 µm / 113 keV`).
2. **Inter-sheet bleed:** Predicting at `stride=4` spreads ink activations onto adjacent papyrus wraps (`Bleed Ratio = 1.5051` on `PHerc0814`).

To bridge this cleanly with zero segmentation at inference time, `ink3d` warps public `stos_ink_labels.parquet` 3D scribbles via verified S3 affine+TPS (`r2`, schema `1.3.0`) transforms directly onto native `8.64–9.36 µm` volumes (sub-voxel landmark RMS `0.31–0.33` vx).

![Verified TPS Warp Alignment](docs/figures/phase0_warp_alignment.png)

---

## 2. Benchmark Results (Fixed 4-Train / 2-Val Unseen-Scroll Split, No TTA)

Evaluated on the exact same 78 unseen validation crops (`PHerc0009B`: `33` crops, `16,677` ink / `49,579` negative; `PHerc0814`: `45` crops, `34,285` ink / `95,191` negative). Full machine-readable output: [`docs/results/shootout_summary.json`](docs/results/shootout_summary.json) and [`docs/results/shootout_table.md`](docs/results/shootout_table.md).

| Model | Overall ROC-AUC | Overall PR-AUC | `PHerc0009B` (`8.64 µm`) ROC | `PHerc0814` (`9.36 µm`) ROC | Bleed Ratio *(lower better)* | Mean Air-Cavity Ink Prob *(lower better)* |
|---|---:|---:|---:|---:|---:|---:|
| `M1_stos_zero_shot` *(official baseline)* | 0.5865 | 0.3206 | 0.8026 | 0.5003 | 1.3053 | 0.0505 |
| `M3_resunet` *(native `stride=1` 3D CNN)* | 0.6877 | 0.4983 | 0.8142 | 0.6412 | 0.9680 | 0.3053 |
| `M2_dino_probe` *(frozen `DINOVOL-8µm` probe)* | 0.7602 | 0.5621 | 0.8305 | 0.7388 | 0.7761 | 0.2548 |
| `M4_rectodino` *(Phase 2: token fusion)* | 0.8038 | **0.5716** | **0.8726** | 0.7753 | 1.1639 | 0.1008 |
| `M5_rectodino_v2` *(Phase 3: frozen multi-scale)* | 0.8083 | 0.5714 | 0.8487 | 0.7873 | 0.6535 | 0.0199 |
| `M5b_rectodino_v2_ft` *(Phase 3: last 2 ViT blocks unfrozen)* | 0.8136 | 0.5441 | 0.8210 | **0.8220** | **0.5993** *(0.5151 on 0814)* | **0.0134** |
| **`M5_M5b_ensemble`** *(50/50 blend)* | **0.8195** | 0.5578 | 0.8381 | 0.8165 | 0.6215 *(0.5480 on 0814)* | 0.0167 |

![Qualitative Overlays on Unseen Validation Scrolls](docs/figures/shootout_qualitative_overlays.png)

### Evaluation Disclosures & Metric Fix

> [!NOTE]
> 1. **Fixed split & checkpoint selection:** Training used 4 non-GP scrolls (`PHerc0139`, `PHerc0500P2`, `PHerc1667`, `PHercParis4`) and evaluation used the remaining 2 non-GP scrolls (`PHerc0814`, `PHerc0009B`). Those 2 unseen validation scrolls also selected `best.pt` during training; this is not 6-fold leave-one-scroll-out cross-validation or a separate untouched third test split.
> 2. **Average-Precision tie-order fix:** In the initial `v0.1.0` commit (`ac5be73`), `compute_pr_auc` did not collapse tied prediction scores before accumulating precision, so reordering equally scored examples could change PR-AUC. `src/ink3d/eval.py` now collapses tied thresholds (matching `sklearn.metrics.average_precision_score`), rejects non-finite prediction scores in both `compute_pr_auc` and `compute_roc_auc`, and is verified by unit tests. `compute_roc_auc`, `Bleed Ratio`, and `Mean Air-Cavity Ink Prob` were unaffected by the tie bug (`compute_roc_auc` already averaged tied ranks). All metrics in the table above were re-scored on 2026-12-19 with the fixed code (`main` @ `218fefb`) on a Colab L4 GPU (bf16, batch size 4, no TTA). Compared with the archived `v0.1.0` A100 run, overall PR-AUC changed by at most `0.0007` and overall ROC-AUC by at most `0.0006` (per-scroll `≤ 0.0010`), consistent with bf16/hardware numerical differences. The model ranking is unchanged, except that `M4` (`0.5716`) now edges `M5` (`0.5714`) on overall PR-AUC.
> 3. **Metric naming note (`air_fp_rate`):** The JSON field `air_fp_rate` in `docs/results/shootout_summary.json` stores `compute_air_fp_rate`, which is the **mean predicted ink probability** in selected conservative dark air-cavity voxels — *not* a thresholded false-positive rate. Display labels now reflect this accurately while keeping the JSON key for backwards compatibility.
> 4. **Bleed-ratio coverage:** The Neighbor-Sheet Bleed Ratio is averaged over the 44 of 78 crops (16 `PHerc0009B`, 28 `PHerc0814`) that contain ink voxels with a valid smoothed-CT normal; Mean Air-Cavity Ink Prob is averaged over all 78 crops. Both counts are recorded as `n_bleed_crops` / `n_air_crops` in `shootout_summary.json`.
> 5. **Phase 2 vs. Phase 3 training-set & recipe confound:** `M2`–`M4` were trained on Phase 2 `cache_128` (`475` train crops, `widths=(24, 48, 96, 160)`, 25 epochs, without air-negative mining, EMA, dropout, label smoothing, or physics-balanced sampling), whereas `M5`/`M5b` trained on `cache_128_v3` (`1,666` train crops, `widths=(32, 64, 128, 192)`, 35 epochs). Differences from `M4` to `M5`/`M5b` therefore reflect the **combined** architecture + 3.5× data + recipe upgrade rather than a fixed-data ablation.
> 6. **Air-cavity metric coupling:** `compute_air_fp_rate` scores every model on `mine_conservative_air_mask(ct_raw, label_map)` — the same heuristic mask used by `--mine-air-negatives` during `M5`/`M5b` training (`M1`–`M4` did not train with that mask).
> 7. **Umbilicus prior & validation crop overlap:** `UMBILICUS_S3_PATHS` covers only training scrolls (`PHerc0139`, `PHercParis4`), so **`0` of `78` validation crops** had `radial_zyx`; the Exception-1 umbilicus prior used by `--auto-umbilicus` on Grand Prize previews is therefore unmeasured on unseen validation scrolls. In addition, `dataset_builder.py` centers `128³` crops on per-cell scribble medians and `eval.py` does not deduplicate overlapping global `(z, y, x)` voxels across adjacent crops.

### Key Empirical Findings

1. **Multi-scale `DINOVOL-8µm` skip fusion + sheet gating fixes both bleed and air voids.** Adding pretrained `stride=1/2/4` `embed_skips` from `scrollprize/dinovol_8um_ps192_102126` (`teacher_step_640000.pt`) alongside `stride=8` ViT tokens, plus direct conservative dark-air negative supervision (`ct > 0`, `ct <= min(p05, 0.5 * median_nz)`), cut `PHerc0814` Bleed Ratio from `1.3573` (`M4`) to `0.5151` (`M5b`) and Mean Air-Cavity Ink Prob from `0.1008` overall / `0.1041` on `PHerc0814` (`M4`) to `0.0134` overall / `0.0158` on `PHerc0814` (`M5b`).
2. **Orientation sensitivity (4-fold `rot90` TTA hurts every learned model).** In the archived `v0.1.0` A100 evaluation (ROC-AUC was unaffected by the PR-AUC tie bug), running identical evaluations with 4-fold YX `rot90` test-time augmentation *lowered* overall ROC-AUC on every single model:
   - `M2_dino_probe`: `0.7601 → 0.7361` (`-0.0240`)
   - `M3_resunet`: `0.6876 → 0.6682` (`-0.0194`)
   - `M4_rectodino`: `0.8037 → 0.7815` (`-0.0222`)
   - `M5_rectodino_v2`: `0.8084 → 0.7951` (`-0.0134`)
   - `M5b_rectodino_v2_ft`: `0.8136 → 0.8008` (`-0.0128`)
   Inference therefore disables `rot90` TTA by default.
3. **Frozen vs. unfrozen resolution trade-off.** Unfreezing the last 2 ViT blocks (`M5b`) improved `PHerc0814` (`9.362 µm / 113 keV`: `0.7873 → 0.8220`) while dropping `PHerc0009B` (`8.640 µm / 116 keV`: `0.8487 → 0.8210`), because the 4-scroll training split contained zero `8.640 µm` scrolls. The 50/50 ensemble recovered both, and the final release checkpoint (`rectodino_v2_all6_ema.pt`) includes all 6 non-Grand-Prize `stos` scrolls (`PHerc0139`, `PHerc0500P2`, `PHerc1667`, `PHercParis4`, `PHerc0814`, `PHerc0009B`).

---

## 3. Architecture & Training Recipe (`RectoDINO-v2`)

- **Native `stride=1` 3D Residual U-Net** (`widths=(32, 64, 128, 192)`, `GroupNorm + SiLU`, `Dropout3d=0.15`) operating on robust-MAD-normalized CT (matching `dinovol_2/eval/embed_volume.py`) concatenated with an optional 3-channel outward radial unit vector `[0, r_y, r_x]` computed from the scroll's umbilicus (**Exception 1**, with 30% radial dropout so the model also works cleanly when no umbilicus file exists).
- **Multi-scale gated `DINOVOL-8µm` fusion:** Uses pure-PyTorch `DinoVolFeatureExtractor` (no `vc_reader` C++ build required) to fuse `embed_skips` (`32, 64, 128` ch at `stride=1, 2, 4`) and ViT patch tokens (`480` ch at `stride=8`) into the encoder via learned sigmoid gates.
- **Sheet-gated ink head:** Outputs `ink_logits = raw_ink_logits + softplus(s) * logsigmoid(sheet_logits)`, suppressing empty air while preserving papyrus sheet logits unmodified.
- **Loss & regularization:** `ScribbleInkLoss` combining category-weighted BCE (`label_smoothing=0.08` on `ink`/`no_ink`, hard `0.0` on `verso`/`verso_fibre`/`air`), quadratic anti-bleed penalty on `verso`/`verso_fibre` (`bleed_weight=0.50`), quadratic air-cavity penalty (`air_bleed_weight=0.50`), auxiliary papyrus-vs-air head (`sheet_aux_weight=0.25`), physics-balanced scroll sampling, `PHerc0139` `pag0`/`pag50` phase-contrast swapping, and EMA (`decay=0.992`).
- **Dataset cache (`cache_128_v3`, `1,744` native `128³` crops):** `PHerc0139` (`556`), `PHerc1667` (`700`), `PHercParis4` (`395`), `PHerc0500P2` (`15`), `PHerc0814` (`45`), `PHerc0009B` (`33`).

---

## 4. Strict 3D Ink Prize Compliance

- **Zero Grand Prize training data:** `src/ink3d/guards.py::assert_training_region_allowed` fails closed on the reserved highest-`z` third (`z >= (2 * Z_max) // 3`) of all 13 eligible 2027 Grand Prize scrolls listed in `src/ink3d/registry.py`. All training, validation, and hyperparameter selection in this release used **only the 6 non-Grand-Prize public `stos` scrolls** — zero voxels from any Grand Prize scroll were used for training.
- **Whitelisted pretrained weights only:** `scrollprize/dinovol_8um_ps192_102126` (`teacher_step_640000.pt`).
- **Inference crop constraint (`<= 2.5 mm`):** `src/ink3d/guards.py::assert_inference_crop_compliant` enforces `max(crop_shape_zyx) * voxel_size_um <= 2500 µm` before running inference (default `crop_size=192` → `1.80 mm` at `9.362 µm`, `1.66 mm` at `8.640 µm`). No segmentation or mesh input is used; only optional umbilicus JSON (**Exception 1**) and separable 3D Hann overlap blending (**Exception 2**).

---

## 5. Grand Prize Inference Previews (Strictly Inference-Only)

Below are `192³` (`<= 2.5 mm`) off-umbilicus (`+1200 px` radial offset) upper-1/3 previews generated with the final release weights (`rectodino_v2_all6_ema.pt`), showing cross-section CT+ink, face-on tangential CT (via 3D CT gradient structure tensor), and face-on tangential ink MIP.

| `PHerc0125` (`9.362 µm / 113 keV`, off-umbilicus) | `PHerc0800` (`8.640 µm / 116 keV`, off-umbilicus) |
|---|---|
| ![PHerc0125 Preview](docs/figures/gp_preview_PHerc0125.png) | ![PHerc0800 Preview](docs/figures/gp_preview_PHerc0800.png) |

---

## 6. Release Weights & Integrity

- **GitHub Release (`v0.1.0`):** https://github.com/Raj037/ink3d/releases/tag/v0.1.0
- **Release checkpoint:** [`rectodino_v2_all6_ema.pt`](https://github.com/Raj037/ink3d/releases/download/v0.1.0/rectodino_v2_all6_ema.pt) (EMA weights trained across all 6 non-GP `stos` scrolls, warm-started from `M5_rectodino_v2/best.pt`, 6 epochs at `lr=1e-4`; **no held-out validation score** because both validation scrolls are included in this final all-6-scroll checkpoint. The headline `0.8195` ROC-AUC comes from the 4-train / 2-val `M5_M5b_ensemble`, runnable via `ink3d.infer --ckpt m5.pt m5b.pt`.)
- **Size:** `23,221,903` bytes (`22.1 MiB`)
- **SHA-256:** `b65b8483ea07230935a024861475c49dd1fcd6acee1b7cc63cd7fb564dace3df`
- **Base backbone & public assets:**
  - `scrollprize/dinovol_8um_ps192_102126` (`teacher_step_640000.pt`)
  - `scrollprize/stos` (`stos-25.57m-linear-fs4.pt`)
  - `stos_ink_labels.parquet` (`https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/stos_ink_labels.parquet`)

```bash
# Download release checkpoint + required public Hugging Face assets
curl -L -o rectodino_v2_all6_ema.pt \
  https://github.com/Raj037/ink3d/releases/download/v0.1.0/rectodino_v2_all6_ema.pt
python -c '
from huggingface_hub import hf_hub_download
print(hf_hub_download("scrollprize/dinovol_8um_ps192_102126", "teacher_step_640000.pt", local_dir="."))
print(hf_hub_download("scrollprize/stos", "stos-25.57m-linear-fs4.pt", local_dir="."))
'
curl -L -o stos_ink_labels.parquet \
  https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/stos_ink_labels.parquet
```

---

## 7. Quickstart

### Install
```bash
git clone https://github.com/Raj037/ink3d.git && cd ink3d
git clone https://github.com/ScrollPrize/villa.git /path/to/villa
pip install -e ".[dinovol,dev]"
pytest -v
```

### Run compliant `<= 2.5 mm` 3D inference on a Grand Prize scroll bbox
```bash
python -u -m ink3d.infer \
  --ckpt rectodino_v2_all6_ema.pt \
  --scroll PHerc0125 \
  --bbox 16000 4000 5200 16192 4192 5392 \
  --crop-size 192 \
  --overlap 32 \
  --auto-umbilicus \
  --villa-dir /path/to/villa \
  --dino-ckpt teacher_step_640000.pt \
  --out pherc0125_ink.npz \
  --tangential-preview-png pherc0125_tangential.png
```

### Reproduce dataset cache, training, and unseen-scroll validation benchmark
```bash
# 1. Build native 8.64-9.60 um 128^3 crop cache
python -u -m ink3d.dataset_builder \
  --parquet stos_ink_labels.parquet \
  --transforms-dir ./transforms \
  --out-dir ./cache_128_v3 \
  --crop-size 128 \
  --max-crops-map PHerc0139:556,PHerc1667:700,PHercParis4:395 \
  --include-phase-variants

# 2. Train RectoDINO-v2 (M5)
python -u -m ink3d.train \
  --model m5_rectodino_v2 \
  --cache-dir ./cache_128_v3 \
  --out-dir ./runs/m5_rectodino_v2 \
  --villa-dir /path/to/villa \
  --dino-ckpt teacher_step_640000.pt \
  --epochs 35 --batch-size 4 --grad-accum 4 \
  --lr 3e-4 --weight-decay 1e-2 --label-smoothing 0.08 \
  --bleed-weight 0.50 --air-bleed-weight 0.50 --dropout 0.15 --ema-decay 0.992 \
  --ram-cache --mine-air-negatives --physics-balanced --resume

# 3. Evaluate unseen-scroll validation shootout (fixed 4-train / 2-val split, no TTA)
python -u -m ink3d.eval \
  --cache-dir ./cache_128_v3 \
  --out-dir ./eval_release \
  --m1-stos-ckpt stos-25.57m-linear-fs4.pt \
  --m2-ckpt ./runs/m2_dino_probe/best.pt \
  --m3-ckpt ./runs/m3_resunet/best.pt \
  --m4-ckpt ./runs/m4_rectodino/best.pt \
  --m5-ckpt ./runs/m5_rectodino_v2/best.pt \
  --m5b-ckpt ./runs/m5b_rectodino_v2_ft/best.pt \
  --villa-dir /path/to/villa \
  --dino-ckpt teacher_step_640000.pt
```

See [`notebooks/ink3d_release_a100.ipynb`](notebooks/ink3d_release_a100.ipynb) for the full Colab A100 reproduction notebook.

---

## 8. Limitations & Phase 4 Roadmap

- **Current limitation (patchy vs. stroke-width predictions):** Because public `stos` labels consist of sparse wide scribble annotations rather than dense pixel-level letter masks, `RectoDINO-v2` accurately separates inked regions from uninked papyrus, neighboring wraps, and empty air (`0.8195` ROC-AUC, `0.515` bleed, `0.013` mean air-cavity ink prob), **but** Grand Prize previews still show broad ink patches rather than crisp, consecutively legible Greek letter strokes required for the `$150,000` 3D Ink Detection Prize.
- **Next step (Phase 4):** Cross-modal 2D-to-3D dense letter distillation — projecting dense aligned letter ink labels (e.g., `ink_9um` and legal lower-2/3 `z < (2 * Z_max) // 3` Grand Prize surface segments) into native `8.64–9.36 µm` 3D coordinates, scaling context to `192³–256³` (`1.8–2.4 mm`), and ensembling both whitelisted `DINOVOL` backbones (`dinovol_8um_ps192_102126` + `dinovol_ps8_9.6um_101626`).

---

## License

MIT — see [`LICENSE`](LICENSE).
