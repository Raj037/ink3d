# `ink3d` — Native `8–9 µm` 3D Ink Detection (`RectoDINO-3D`)

MIT-licensed research repository targeting the **Vesuvius Challenge `$150,000` 3D Ink Detection Prize** (deadline: **January 10, 2027**).

## Key Design Decisions
1. **Exact native `8.64–9.36 µm / 1.2 m / 113–116 keV` physics:** Warps public non-Grand-Prize `stos` 3D scribble labels onto their real low-res ESRF scans via S3 `r2` affine + thin-plate-spline (`TPS`) transforms (sub-voxel RMS).
2. **Fail-closed compliance guards (`src/ink3d/guards.py`):** Hard-blocks the reserved highest-Z third (`z >= (2 * Z_max) // 3`) of all 13 eligible 2027 Grand Prize scroll volumes and enforces the `<= 2.5 mm` per-side inference crop limit.
3. **Controlled Leave-One-Scroll-Out CV (`PHerc0814` @ `9.362 µm / 113 keV`, `PHerc0009B` @ `8.640 µm / 116 keV`):** Benchmarks M1 (`stos` baseline floor) vs M2 (frozen `DINOVOL-8um` probe) vs M3 (`stride=1` 3D ResUNet) vs M4 (**`RectoDINO-3D`**: `stride=1` 3D ResUNet + `DINOVOL-8um` multi-scale fusion + Exception 1 umbilicus radial vector `r_hat` w/ 30% dropout + auxiliary sheet head + anti-bleed loss).

## Local Setup & Phase 0 Verification

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python scripts/verify_phase0_warps.py
```

See [SPEC.md](SPEC.md) for the full compliance contract and shootout matrix.
