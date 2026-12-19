"""Resumable native 8.64-9.60 um 3D crop cache builder from public ``stos`` scribble labels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .guards import assert_training_region_allowed
from .losses import (
    LABEL_AIR,
    LABEL_IGNORE,
    LABEL_INK,
    LABEL_NO_INK,
    LABEL_VERSO,
    LABEL_VERSO_FIBRE,
)
from .models import compute_radial_field_zyx
from .registry import S3_BUCKET, TRAINING_SCROLLS, TrainingScrollSpec
from .transforms import VolumeTransform, load_transform_json, warp_zyx

LABEL_STR_TO_INT: dict[str, int] = {
    "no_ink": LABEL_NO_INK,
    "ink": LABEL_INK,
    "verso": LABEL_VERSO,
    "verso_fibre": LABEL_VERSO_FIBRE,
    "air": LABEL_AIR,
}

# Higher priority overwrites lower priority if two points land in the same native voxel.
LABEL_PRIORITY: dict[int, int] = {
    LABEL_AIR: 1,
    LABEL_NO_INK: 2,
    LABEL_VERSO_FIBRE: 3,
    LABEL_VERSO: 4,
    LABEL_INK: 5,
}

# Known S3 umbilicus files for training scrolls (Exception 1).
UMBILICUS_S3_PATHS: dict[str, str] = {
    "PHerc0139": f"{S3_BUCKET}/PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
    "PHercParis4": f"{S3_BUCKET}/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json",
}

DEFAULT_MAX_CROPS: dict[str, int | None] = {
    "PHerc0139": 160,
    "PHerc0814": None,
    "PHerc0009B": None,
    "PHerc0500P2": None,
    "PHerc1667": 180,
    "PHercParis4": 140,
}


def load_umbilicus_interpolator(
    source: str | Path | dict,
    *,
    pyramid_scale: float = 1.0,
    transform: VolumeTransform | None = None,
    invert_transform: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a ``z_to_umbilicus_yx(zs)`` callable from a Villa umbilicus JSON."""
    raw = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    cps = raw.get("control_points") or []
    if len(cps) < 2:
        raise ValueError(f"Umbilicus JSON has too few control_points: {len(cps)}")

    pts_zyx = np.array(
        [[float(cp["z"]), float(cp["y"]), float(cp["x"])] for cp in cps],
        dtype=np.float64,
    )
    if transform is not None:
        pts_zyx = warp_zyx(pts_zyx, transform, use_inverse=invert_transform)
    elif pyramid_scale != 1.0:
        pts_zyx = pts_zyx * float(pyramid_scale)

    order = np.argsort(pts_zyx[:, 0], kind="mergesort")
    pts_zyx = pts_zyx[order]
    # Deduplicate identical z coordinates by averaging
    uz, inv = np.unique(pts_zyx[:, 0], return_inverse=True)
    if len(uz) != len(pts_zyx):
        uy = np.zeros_like(uz)
        ux = np.zeros_like(uz)
        counts = np.bincount(inv)
        np.add.at(uy, inv, pts_zyx[:, 1])
        np.add.at(ux, inv, pts_zyx[:, 2])
        uy /= counts
        ux /= counts
    else:
        uy = pts_zyx[:, 1]
        ux = pts_zyx[:, 2]

    def z_to_umbilicus_yx(zs: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(zs, dtype=np.float64)
        ys = np.interp(z_arr, uz, uy)
        xs = np.interp(z_arr, uz, ux)
        return np.stack([ys, xs], axis=-1).astype(np.float32)

    return z_to_umbilicus_yx


def extract_scroll_points_vectorized(
    table: pa.Table,
    scroll: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract all ``(points_zyx, label_ids, grown_flags)`` for one scroll without ``to_pylist()``."""
    sub = table.filter(pc.equal(table["scroll"], scroll))
    if sub.num_rows == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int8),
            np.zeros((0,), dtype=bool),
        )

    pts_list_col = sub["points_zyx"].combine_chunks()
    # offsets gives point count per scribble row
    offsets = pts_list_col.offsets.to_numpy(zero_copy_only=False)
    row_counts = np.diff(offsets).astype(np.int64)
    total_pts = int(row_counts.sum())
    if total_pts == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int8),
            np.zeros((0,), dtype=bool),
        )

    flat_coords = (
        pts_list_col.flatten()
        .flatten()
        .to_numpy(zero_copy_only=False)
        .astype(np.float32, copy=False)
        .reshape(total_pts, 3)
    )

    label_strs = sub["label"].to_pylist()
    label_row_ids = np.array([LABEL_STR_TO_INT[s] for s in label_strs], dtype=np.int8)
    grown_row = sub["grown"].to_numpy(zero_copy_only=False).astype(bool)

    point_labels = np.repeat(label_row_ids, row_counts)
    point_grown = np.repeat(grown_row, row_counts)
    return flat_coords, point_labels, point_grown


def _extract_subvolume_padded(
    arr,
    origin_zyx: tuple[int, int, int],
    crop_size: int,
) -> np.ndarray:
    z0, y0, x0 = (int(v) for v in origin_zyx)
    s = int(crop_size)
    shape = tuple(int(v) for v in arr.shape)
    out = np.zeros((s, s, s), dtype=arr.dtype)

    sz0, sz1 = max(0, z0), min(shape[0], z0 + s)
    sy0, sy1 = max(0, y0), min(shape[1], y0 + s)
    sx0, sx1 = max(0, x0), min(shape[2], x0 + s)
    if sz1 <= sz0 or sy1 <= sy0 or sx1 <= sx0:
        return out

    dz0, dy0, dx0 = sz0 - z0, sy0 - y0, sx0 - x0
    dz1, dy1, dx1 = dz0 + (sz1 - sz0), dy0 + (sy1 - sy0), dx0 + (sx1 - sx0)
    out[dz0:dz1, dy0:dy1, dx0:dx1] = np.asarray(arr[sz0:sz1, sy0:sy1, sx0:sx1])
    return out


def _rasterize_labels(
    pts_zyx: np.ndarray,
    labels: np.ndarray,
    grown: np.ndarray,
    origin_zyx: tuple[int, int, int],
    crop_size: int,
) -> tuple[np.ndarray, dict[str, int]]:
    z0, y0, x0 = origin_zyx
    s = int(crop_size)
    rel = np.rint(pts_zyx - np.array([z0, y0, x0], dtype=np.float64)).astype(np.int64)
    in_bounds = (
        (rel[:, 0] >= 0) & (rel[:, 0] < s)
        & (rel[:, 1] >= 0) & (rel[:, 1] < s)
        & (rel[:, 2] >= 0) & (rel[:, 2] < s)
    )
    rel = rel[in_bounds]
    lbl = labels[in_bounds]
    grn = grown[in_bounds]

    label_map = np.full((s, s, s), LABEL_IGNORE, dtype=np.int8)
    if len(rel) == 0:
        return label_map, {}

    # Sort low-to-high priority so highest priority (and seed over grown) wins last write.
    prios = np.array([LABEL_PRIORITY.get(int(c), 0) for c in lbl], dtype=np.int32)
    rank = prios * 2 + (~grn).astype(np.int32)
    order = np.argsort(rank, kind="stable")
    rel = rel[order]
    lbl = lbl[order]

    label_map[rel[:, 0], rel[:, 1], rel[:, 2]] = lbl

    counts: dict[str, int] = {}
    name_by_id = {v: k for k, v in LABEL_STR_TO_INT.items()}
    for cid, cname in name_by_id.items():
        n = int((label_map == cid).sum())
        if n > 0:
            counts[cname] = n
    return label_map, counts


def select_crop_origins(
    pts_zyx: np.ndarray,
    labels: np.ndarray,
    *,
    crop_size: int,
    max_crops: int | None,
    seed: int = 42,
) -> list[tuple[int, int, int]]:
    """Cluster sparse points into spatial buckets, prioritizing ink and hard negatives."""
    if len(pts_zyx) == 0:
        return []

    rng = np.random.default_rng(seed)
    s = int(crop_size)
    # Cluster into non-overlapping crop-size cells for compact, diverse Drive cache.
    keys = np.floor(pts_zyx / float(s)).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx in range(len(keys)):
        k = (int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2]))
        buckets[k].append(idx)

    scored: list[tuple[float, tuple[int, int, int], tuple[int, int, int]]] = []
    for k, idxs in buckets.items():
        arr_idx = np.array(idxs, dtype=np.int64)
        b_pts = pts_zyx[arr_idx]
        b_lbl = labels[arr_idx]
        n_ink = int((b_lbl == LABEL_INK).sum())
        n_verso = int(((b_lbl == LABEL_VERSO) | (b_lbl == LABEL_VERSO_FIBRE)).sum())
        n_air = int((b_lbl == LABEL_AIR).sum())
        n_no_ink = int((b_lbl == LABEL_NO_INK).sum())

        # Center crop around bucket point centroid (shifted to include ink if mixed)
        if n_ink > 0:
            center = np.median(b_pts[b_lbl == LABEL_INK], axis=0)
        else:
            center = np.median(b_pts, axis=0)
        origin = tuple(int(np.floor(c - s / 2.0)) for c in center)

        # Prioritization: ink+verso mixed crops first, then ink-only, then verso/air, then no_ink
        score = (
            1000.0 * float(n_ink > 0 and (n_verso > 0 or n_no_ink > 0))
            + 500.0 * float(n_ink > 0)
            + 200.0 * float(n_verso > 0)
            + 50.0 * float(n_air > 0)
            + float(np.log1p(len(arr_idx)))
            + float(rng.uniform(0.0, 1.0))
        )
        scored.append((score, k, origin))

    scored.sort(key=lambda x: x[0], reverse=True)
    if max_crops is not None and len(scored) > max_crops:
        scored = scored[: int(max_crops)]
    # Return in deterministic spatial order
    return sorted({origin for _, _, origin in scored})


def _ensure_s3_json(s3_path: str, local_path: Path, fs) -> Path:
    if local_path.is_file() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    fs.get(s3_path, str(tmp))
    os.replace(tmp, local_path)
    return local_path


def _open_zarr_level(s3_path: str, level: int, fs):
    import s3fs  # noqa: F401
    import zarr

    store = fs.get_mapper(s3_path.rstrip("/"))
    root = zarr.open(store, mode="r")
    if isinstance(root, zarr.hierarchy.Group):
        return root[str(level)]
    return root


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _parse_max_crops_map(raw: str | None) -> dict[str, int]:
    if not raw:
        return {}
    out: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, val = item.split(":", 1)
        out[name.strip()] = int(val.strip())
    return out


def build_cache_for_scroll(
    spec: TrainingScrollSpec,
    table: pa.Table,
    *,
    transforms_dir: Path,
    out_dir: Path,
    seed_cache_dir: Path | None = None,
    crop_size: int,
    max_crops: int | None,
    include_phase_variants: bool,
    fs,
    seed: int = 42,
) -> list[dict]:
    pts_raw, labels, grown = extract_scroll_points_vectorized(table, spec.name)
    if len(pts_raw) == 0:
        print(f"[{spec.name}] No points found in parquet, skipping.", flush=True)
        return []

    tf: VolumeTransform | None = None
    if spec.transform_json_s3 is not None:
        tf_path = _ensure_s3_json(
            spec.transform_json_s3,
            transforms_dir / f"{spec.name}_transform.json",
            fs,
        )
        tf = load_transform_json(tf_path)
        pts_native = warp_zyx(pts_raw, tf, use_inverse=spec.invert_transform)
    else:
        pts_native = pts_raw.astype(np.float64) * float(spec.pyramid_scale_from_l0)

    origins = select_crop_origins(
        pts_native,
        labels,
        crop_size=crop_size,
        max_crops=max_crops,
        seed=seed,
    )
    print(
        f"[{spec.name}] split={spec.cv_split} pts={len(pts_native)} "
        f"selected_crops={len(origins)} (voxel={spec.native_voxel_size_um}um)",
        flush=True,
    )

    umb_interp: Callable[[np.ndarray], np.ndarray] | None = None
    if spec.name in UMBILICUS_S3_PATHS:
        try:
            umb_path = _ensure_s3_json(
                UMBILICUS_S3_PATHS[spec.name],
                transforms_dir / f"{spec.name}_umbilicus.json",
                fs,
            )
            umb_interp = load_umbilicus_interpolator(
                umb_path,
                pyramid_scale=spec.pyramid_scale_from_l0 if tf is None else 1.0,
                transform=tf,
                invert_transform=spec.invert_transform,
            )
            print(f"[{spec.name}] Loaded umbilicus radial field.", flush=True)
        except Exception as exc:
            print(f"[{spec.name}] Warning: umbilicus unavailable ({exc}); continuing without.", flush=True)

    vol_arr = _open_zarr_level(spec.native_lowres_volume_s3, spec.native_level, fs)

    phase_arrays: dict[str, tuple[object, VolumeTransform | None, bool]] = {}
    if include_phase_variants and spec.extra_phase_variants_s3:
        for vname, (v_s3, v_tf_s3, v_inv) in spec.extra_phase_variants_s3.items():
            v_tf = None
            if v_tf_s3 is not None:
                v_tf_path = _ensure_s3_json(
                    v_tf_s3,
                    transforms_dir / f"{spec.name}_{vname}_transform.json",
                    fs,
                )
                v_tf = load_transform_json(v_tf_path)
            phase_arrays[vname] = (_open_zarr_level(v_s3, 0, fs), v_tf, v_inv)
            print(f"[{spec.name}] Attached phase variant: {vname}", flush=True)

    scroll_dir = out_dir / spec.cv_split / spec.name
    scroll_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for idx, origin in enumerate(origins):
        z0, y0, x0 = origin
        assert_training_region_allowed(spec.name, float(z0), float(z0 + crop_size))

        fname = f"{spec.name}_z{z0}_y{y0}_x{x0}_s{crop_size}.npz"
        out_path = scroll_dir / fname
        rel_path = out_path.relative_to(out_dir).as_posix()

        label_map, counts = _rasterize_labels(pts_native, labels, grown, origin, crop_size)
        if not counts:
            continue

        if not out_path.is_file() and seed_cache_dir is not None:
            seed_path = seed_cache_dir / rel_path
            if seed_path.is_file() and seed_path.stat().st_size > 0:
                import shutil

                tmp_copy = out_path.with_suffix(".tmp.npz")
                shutil.copy2(seed_path, tmp_copy)
                os.replace(tmp_copy, out_path)

        if out_path.is_file() and out_path.stat().st_size > 0:
            with np.load(out_path) as existing:
                has_radial = "radial_zyx" in existing.files
                variant_keys = sorted(k for k in existing.files if k.startswith("ct_pag"))
            records.append(
                {
                    "path": rel_path,
                    "scroll": spec.name,
                    "split": spec.cv_split,
                    "voxel_size_um": float(spec.native_voxel_size_um),
                    "energy_kev": int(spec.native_energy_kev),
                    "origin_zyx": [z0, y0, x0],
                    "shape_zyx": [crop_size, crop_size, crop_size],
                    "label_counts": counts,
                    "has_radial": bool(has_radial),
                    "phase_variants": variant_keys,
                }
            )
            continue

        ct = _extract_subvolume_padded(vol_arr, origin, crop_size)
        if int((ct > 0).sum()) == 0:
            continue

        payload: dict[str, np.ndarray] = {
            "ct": ct.astype(np.uint8, copy=False) if ct.dtype == np.uint8 else ct,
            "label_map": label_map,
        }
        has_radial = False
        if umb_interp is not None:
            rad = compute_radial_field_zyx(
                (float(z0), float(y0), float(x0)),
                (crop_size, crop_size, crop_size),
                umb_interp,
            )
            payload["radial_zyx"] = rad.astype(np.float16)
            has_radial = True

        variant_keys = []
        for vname, (v_arr, v_tf, v_inv) in phase_arrays.items():
            if v_tf is not None:
                center_native = np.array(
                    [[z0 + crop_size / 2.0, y0 + crop_size / 2.0, x0 + crop_size / 2.0]],
                    dtype=np.float64,
                )
                center_var = warp_zyx(center_native, v_tf, use_inverse=v_inv)[0]
                v_origin = tuple(int(np.floor(c - crop_size / 2.0)) for c in center_var)
            else:
                v_origin = origin
            v_ct = _extract_subvolume_padded(v_arr, v_origin, crop_size)
            if int((v_ct > 0).sum()) > 0:
                key = f"ct_{vname}"
                payload[key] = v_ct.astype(np.uint8, copy=False) if v_ct.dtype == np.uint8 else v_ct
                variant_keys.append(key)

        _save_npz_atomic(out_path, **payload)
        records.append(
            {
                "path": rel_path,
                "scroll": spec.name,
                "split": spec.cv_split,
                "voxel_size_um": float(spec.native_voxel_size_um),
                "energy_kev": int(spec.native_energy_kev),
                "origin_zyx": [z0, y0, x0],
                "shape_zyx": [crop_size, crop_size, crop_size],
                "label_counts": counts,
                "has_radial": bool(has_radial),
                "phase_variants": variant_keys,
            }
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(origins):
            print(f"[{spec.name}] Cached {idx + 1}/{len(origins)} crops", flush=True)

    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True, help="Path to stos_ink_labels.parquet")
    parser.add_argument("--transforms-dir", type=Path, required=True, help="Directory to cache S3 JSONs")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output crop cache directory")
    parser.add_argument("--seed-cache-dir", type=Path, default=None, help="Existing crop cache to reuse before S3 fetch")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--max-crops-train-large", type=int, default=160)
    parser.add_argument(
        "--max-crops-map",
        type=str,
        default=None,
        help="Optional per-scroll caps, e.g. 'PHerc0139:556,PHerc1667:700,PHercParis4:395'",
    )
    parser.add_argument("--scrolls", nargs="*", default=None, help="Optional subset of training scrolls")
    parser.add_argument("--include-phase-variants", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import s3fs

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.transforms_dir.mkdir(parents=True, exist_ok=True)

    scroll_names = list(args.scrolls) if args.scrolls else list(TRAINING_SCROLLS.keys())
    print(f"Loading parquet: {args.parquet}", flush=True)
    table = pq.read_table(args.parquet, columns=["scroll", "label", "grown", "points_zyx"])
    print(f"Loaded {table.num_rows} scribble rows.", flush=True)

    fs = s3fs.S3FileSystem(anon=True)
    caps_map = _parse_max_crops_map(args.max_crops_map)
    all_records: list[dict] = []
    for name in scroll_names:
        if name not in TRAINING_SCROLLS:
            raise ValueError(f"Unknown training scroll {name!r}; expected one of {sorted(TRAINING_SCROLLS)}")
        spec = TRAINING_SCROLLS[name]
        default_cap = DEFAULT_MAX_CROPS.get(name)
        if name in caps_map:
            cap = caps_map[name]
        elif spec.cv_split == "val_unseen" or default_cap is None:
            cap = None
        elif args.max_crops_train_large is not None:
            cap = min(default_cap, int(args.max_crops_train_large))
        else:
            cap = default_cap
        all_records.extend(
            build_cache_for_scroll(
                spec,
                table,
                transforms_dir=args.transforms_dir,
                out_dir=args.out_dir,
                seed_cache_dir=args.seed_cache_dir,
                crop_size=int(args.crop_size),
                max_crops=cap,
                include_phase_variants=bool(args.include_phase_variants),
                fs=fs,
                seed=int(args.seed),
            )
        )

    manifest = {
        "crop_size": int(args.crop_size),
        "num_crops": len(all_records),
        "num_train": sum(1 for r in all_records if r["split"] == "train"),
        "num_val_unseen": sum(1 for r in all_records if r["split"] == "val_unseen"),
        "crops": all_records,
    }
    manifest_path = args.out_dir / "manifest.json"
    tmp = manifest_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, manifest_path)
    print(
        f"Done! Wrote {manifest['num_crops']} crops "
        f"(train={manifest['num_train']}, val_unseen={manifest['num_val_unseen']}) -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
