#!/usr/bin/env python3
"""Phase 0 local data audit & visual alignment check for warped stos 3D scribbles on native 8-9um CT."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import s3fs
import zarr

from ink3d.registry import TRAINING_SCROLLS
from ink3d.transforms import load_transform_json, verify_transform_landmarks, warp_zyx

STOS_PARQUET_URL = "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/stos_ink_labels.parquet"


def ensure_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size == 0:
        print(f"Downloading {url} -> {dst} ...", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


def _extract_points_np(table, scroll: str, labels: tuple[str, ...], *, seed_only: bool = True) -> np.ndarray:
    mask = pc.equal(table["scroll"], scroll)
    label_mask = None
    for lb in labels:
        m = pc.equal(table["label"], lb)
        label_mask = m if label_mask is None else pc.or_(label_mask, m)
    mask = pc.and_(mask, label_mask)
    if seed_only:
        mask = pc.and_(mask, pc.invert(table["grown"]))
    sub = table.filter(mask)["points_zyx"].combine_chunks()
    if len(sub) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    flat = sub.flatten().flatten().to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=np.float64).reshape(-1, 3)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parquet_path = ensure_file(STOS_PARQUET_URL, root / "data/stos/stos_ink_labels.parquet")
    tf_dir = root / "data/transforms"
    tf_dir.mkdir(parents=True, exist_ok=True)

    meta_table = pq.read_table(parquet_path, columns=["scroll", "label", "grown"])
    scrolls_col = meta_table["scroll"].to_pylist()
    labels_col = meta_table["label"].to_pylist()
    grown_col = meta_table["grown"].to_pylist()

    print(f"=== STOS PARQUET INVENTORY ({len(scrolls_col)} rows) ===", flush=True)
    seed_counts: dict[str, dict[str, int]] = {}
    grown_counts: dict[str, int] = {}
    for sc, lb, gr in zip(scrolls_col, labels_col, grown_col):
        if gr:
            grown_counts[sc] = grown_counts.get(sc, 0) + 1
            continue
        seed_counts.setdefault(sc, {})
        seed_counts[sc][lb] = seed_counts[sc].get(lb, 0) + 1
    for sc in sorted(set(seed_counts) | set(grown_counts)):
        d = seed_counts.get(sc, {})
        print(
            f"  {sc:12s}: seed_scribbles={sum(d.values()):5d} grown={grown_counts.get(sc, 0):5d} | {dict(sorted(d.items()))}",
            flush=True,
        )

    table = pq.read_table(parquet_path, columns=["scroll", "label", "grown", "points_zyx"])
    fs = s3fs.S3FileSystem(anon=True)
    transforms = {}
    print("\n=== S3 TRANSFORM LANDMARK ACCURACY ===", flush=True)
    for name, spec in TRAINING_SCROLLS.items():
        if not spec.transform_json_s3:
            print(f"  {name:12s}: identity (pyramid level {spec.native_level}, scale={spec.pyramid_scale_from_l0})", flush=True)
            continue
        local_tf = tf_dir / f"{name}_transform.json"
        if not local_tf.exists():
            fs.get(spec.transform_json_s3, str(local_tf))
        tf = load_transform_json(local_tf)
        stats = verify_transform_landmarks(tf)
        transforms[name] = tf
        print(
            f"  {name:12s}: schema={tf.schema_version} invert={str(spec.invert_transform):5s} "
            f"n_lm={stats['n_landmarks']:3d} fwd_rms={stats['fwd_rms']:.4f} fwd_max={stats['fwd_max']:.4f} "
            f"inv_rms={stats['inv_rms']:.4f}",
            flush=True,
        )

    # Render 3-panel publication-grade alignment check on native 9.362um & 8.640um CT!
    panel_scrolls = ["PHerc0139", "PHerc0814", "PHerc0009B"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=220, facecolor="white")
    summary_records = {}

    for ax, name in zip(axes, panel_scrolls):
        spec = TRAINING_SCROLLS[name]
        tf = transforms[name]
        ink_raw = _extract_points_np(table, name, ("ink",), seed_only=True)
        neg_raw = _extract_points_np(table, name, ("no_ink", "verso", "verso_fibre", "air"), seed_only=True)
        print(f"\n[{name}] warping seed points: ink={len(ink_raw)}, neg={len(neg_raw)}", flush=True)

        # Subsample evenly if huge solely for quick Phase 0 preview overlay
        if len(ink_raw) > 20000:
            ink_raw = ink_raw[np.linspace(0, len(ink_raw) - 1, 20000, dtype=int)]
        if len(neg_raw) > 20000:
            neg_raw = neg_raw[np.linspace(0, len(neg_raw) - 1, 20000, dtype=int)]

        ink_w = warp_zyx(ink_raw, tf, use_inverse=spec.invert_transform)
        neg_w = warp_zyx(neg_raw, tf, use_inverse=spec.invert_transform) if len(neg_raw) else np.zeros((0, 3))

        # Pick Z-slice maximizing ink points for a crystal-clear overlay
        z_bins = np.round(ink_w[:, 0]).astype(int)
        vals, freqs = np.unique(z_bins, return_counts=True)
        z_pick = int(vals[np.argmax(freqs)])
        ink_sl = ink_w[np.abs(ink_w[:, 0] - z_pick) <= 1.5]
        neg_sl = neg_w[np.abs(neg_w[:, 0] - z_pick) <= 1.5] if len(neg_w) else np.zeros((0, 3))

        cy = int(round(float(np.median(ink_sl[:, 1]))))
        cx = int(round(float(np.median(ink_sl[:, 2]))))
        half = 128
        y0, y1 = max(0, cy - half), cy + half
        x0, x1 = max(0, cx - half), cx + half

        store = s3fs.S3Map(root=f"{spec.native_lowres_volume_s3}/{spec.native_level}", s3=fs, check=False)
        arr = zarr.open(store, mode="r")
        y1 = min(y1, arr.shape[1])
        x1 = min(x1, arr.shape[2])
        ct_slice = np.asarray(arr[z_pick, y0:y1, x0:x1], dtype=np.float32)

        lo, hi = np.percentile(ct_slice, [1.0, 99.5])
        ax.imshow(ct_slice, cmap="gray", vmin=lo, vmax=max(hi, lo + 1.0), extent=[x0, x1, y1, y0], interpolation="nearest")

        in_ink = ink_sl[(ink_sl[:, 1] >= y0) & (ink_sl[:, 1] <= y1) & (ink_sl[:, 2] >= x0) & (ink_sl[:, 2] <= x1)]
        in_neg = neg_sl[(neg_sl[:, 1] >= y0) & (neg_sl[:, 1] <= y1) & (neg_sl[:, 2] >= x0) & (neg_sl[:, 2] <= x1)] if len(neg_sl) else np.zeros((0, 3))

        if len(in_neg):
            ax.scatter(in_neg[:, 2], in_neg[:, 1], s=14, c="#56B4E9", marker="x", linewidths=1.1, label="Warped neg/verso/air", zorder=3)
        if len(in_ink):
            ax.scatter(in_ink[:, 2], in_ink[:, 1], s=16, c="#E69F00", edgecolors="#111827", linewidths=0.4, label="Warped ink (|dz|<=1.5)", zorder=4)

        ax.set_title(
            f"{name} ({spec.cv_split})\n{spec.native_voxel_size_um:.3f} um, {spec.native_energy_kev} keV, z={z_pick}",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("x (native vx)", fontsize=9)
        ax.set_ylabel("y (native vx)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.9)

        summary_records[name] = {
            "z_pick": z_pick,
            "crop_yx": [y0, y1, x0, x1],
            "ink_pts_in_crop": int(len(in_ink)),
            "neg_pts_in_crop": int(len(in_neg)),
            "ct_p50": round(float(np.median(ct_slice)), 1),
            "ink_ct_p50": round(
                float(np.median([ct_slice[min(ct_slice.shape[0]-1, max(0, int(round(p[1]-y0)))), min(ct_slice.shape[1]-1, max(0, int(round(p[2]-x0))))] for p in in_ink])),
                1,
            ) if len(in_ink) else None,
        }

    fig.suptitle(
        "Phase 0 Verification: S3 r2 TPS-Warped stos 3D Scribbles on Native 8.64-9.36 um / 1.2 m / 113-116 keV CT",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.11, top=0.83, wspace=0.22)
    fig_path = root / "docs/figures/phase0_warp_alignment.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    out_json = root / "outputs/phase0_warp_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_records, indent=2) + "\n")
    print(f"\nSaved {fig_path} and {out_json}")
    print(json.dumps(summary_records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
