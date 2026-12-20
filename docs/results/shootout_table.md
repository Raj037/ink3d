# Unseen-Scroll Validation Shootout Results

| Model | Overall ROC-AUC | Overall PR-AUC | Bleed Ratio | Mean Air-Cavity Ink Prob | Per-Scroll ROC-AUC |
|---|---:|---:|---:|---:|---|
| `M1_stos_zero_shot` | 0.5865 | 0.3206 | 1.3053 | 0.0505 | PHerc0009B: 0.8026, PHerc0814: 0.5003 |
| `M2_dino_probe` | 0.7602 | 0.5621 | 0.7761 | 0.2548 | PHerc0009B: 0.8305, PHerc0814: 0.7388 |
| `M3_resunet` | 0.6877 | 0.4983 | 0.9680 | 0.3053 | PHerc0009B: 0.8142, PHerc0814: 0.6412 |
| `M4_rectodino` | 0.8038 | 0.5716 | 1.1639 | 0.1008 | PHerc0009B: 0.8726, PHerc0814: 0.7753 |
| `M5_rectodino_v2` | 0.8083 | 0.5714 | 0.6535 | 0.0199 | PHerc0009B: 0.8487, PHerc0814: 0.7873 |
| `M5b_rectodino_v2_ft` | 0.8136 | 0.5441 | 0.5993 | 0.0134 | PHerc0009B: 0.8210, PHerc0814: 0.8220 |
| `M5_M5b_ensemble` | 0.8195 | 0.5578 | 0.6215 | 0.0167 | PHerc0009B: 0.8381, PHerc0814: 0.8165 |
