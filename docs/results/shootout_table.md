# Unseen-Scroll Validation Shootout Results (Fixed 4-Train / 2-Val Split)

| Model | Overall ROC-AUC | Overall PR-AUC *(archived)* | Bleed Ratio | Mean Air-Cavity Ink Prob | Per-Scroll ROC-AUC |
|---|---:|---:|---:|---:|---|
| `M1_stos_zero_shot` | 0.5859 | 0.3201 | 1.3034 | 0.0506 | PHerc0009B: 0.8028, PHerc0814: 0.4993 |
| `M2_dino_probe` | 0.7601 | 0.5620 | 0.7763 | 0.2548 | PHerc0009B: 0.8306, PHerc0814: 0.7386 |
| `M3_resunet` | 0.6876 | 0.4988 | 0.9680 | 0.3053 | PHerc0009B: 0.8142, PHerc0814: 0.6412 |
| `M4_rectodino` | 0.8037 | 0.5709 | 1.1666 | 0.1008 | PHerc0009B: 0.8728, PHerc0814: 0.7752 |
| `M5_rectodino_v2` | 0.8084 | 0.5715 | 0.6535 | 0.0199 | PHerc0009B: 0.8488, PHerc0814: 0.7874 |
| `M5b_rectodino_v2_ft` | 0.8136 | 0.5441 | 0.5993 | 0.0134 | PHerc0009B: 0.8209, PHerc0814: 0.8220 |
| `M5_M5b_ensemble` | 0.8195 | 0.5577 | 0.6215 | 0.0167 | PHerc0009B: 0.8381, PHerc0814: 0.8166 |
