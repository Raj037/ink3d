"""Rule-compliant <=2.5 mm tiled 3D ink inference CLI with TTA and tangential sheet view."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch

from .dataset_builder import load_umbilicus_interpolator
from .dinovol_adapter import DinoVolFeatureExtractor, DummyDinoExtractor, robust_normalize_ct_3d
from .guards import assert_inference_crop_compliant
from .models import compute_radial_field_zyx
from .registry import GRAND_PRIZE_SCROLLS, S3_BUCKET
from .train import apply_3d_spatial_aug, build_ink_model

# Official S3 umbilicus files verified on Grand Prize scrolls (Exception 1).
GP_UMBILICUS_S3: dict[str, str] = {
    "PHerc0125": f"{S3_BUCKET}/PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json",
    "PHerc0211": f"{S3_BUCKET}/PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json",
    "PHerc0358": f"{S3_BUCKET}/PHerc0358/representations/umbilicus/20250821151737-umbilicus-20260922235631.json",
    "PHerc0800": f"{S3_BUCKET}/PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json",
    "PHerc0813": f"{S3_BUCKET}/PHerc0813/representations/umbilicus/20250821151723-umbilicus-20260924033203.json",
    "PHerc0826": f"{S3_BUCKET}/PHerc0826/representations/umbilicus/20250821151701-umbilicus-20260808113303.json",
    "PHerc1203": f"{S3_BUCKET}/PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json",
}


def make_blend_window_3d(crop_size: int) -> np.ndarray:
    """Create a smooth positive 3D separable Hann window for overlap blending (Exception 2)."""
    s = int(crop_size)
    if s <= 1:
        return np.ones((s, s, s), dtype=np.float32)
    w1 = np.hanning(s).astype(np.float32)
    w1 = np.maximum(w1, 1e-3)
    return w1[:, None, None] * w1[None, :, None] * w1[None, None, :]


def _compute_tile_starts(length: int, crop_size: int, stride: int) -> list[int]:
    if length <= crop_size:
        return [0]
    starts = list(range(0, length - crop_size + 1, stride))
    last = length - crop_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def infer_volume_tiled(
    volume_zyx: np.ndarray,
    predict_crop_fn: Callable[[np.ndarray, tuple[int, int, int]], np.ndarray],
    *,
    crop_size: int = 192,
    overlap: int = 32,
    voxel_size_um: float = 9.362,
    origin_offset_zyx: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Run ``<= 2.5 mm`` tiled 3D inference with Hann overlap blending."""
    s = int(crop_size)
    ov = int(overlap)
    if ov < 0 or ov >= s:
        raise ValueError(f"overlap={ov} must satisfy 0 <= overlap < crop_size={s}")
    assert_inference_crop_compliant((s, s, s), float(voxel_size_um))

    d, h, w = (int(v) for v in volume_zyx.shape)
    stride = s - ov
    zs = _compute_tile_starts(d, s, stride)
    ys = _compute_tile_starts(h, s, stride)
    xs = _compute_tile_starts(w, s, stride)

    win = make_blend_window_3d(s)
    prob_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)
    oz0, oy0, ox0 = (int(v) for v in origin_offset_zyx)

    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                z1, y1, x1 = min(d, z0 + s), min(h, y0 + s), min(w, x0 + s)
                dz, dy, dx = z1 - z0, y1 - y0, x1 - x0

                crop = np.zeros((s, s, s), dtype=volume_zyx.dtype)
                crop[:dz, :dy, :dx] = volume_zyx[z0:z1, y0:y1, x0:x1]
                if not np.isfinite(crop).all():
                    raise ValueError(f"Non-finite CT values in tile origin={(oz0 + z0, oy0 + y0, ox0 + x0)}")
                if int((crop > 0).sum()) == 0:
                    continue

                pred = np.asarray(
                    predict_crop_fn(crop, (oz0 + z0, oy0 + y0, ox0 + x0)),
                    dtype=np.float32,
                )
                if pred.shape != (s, s, s):
                    raise RuntimeError(f"predict_crop_fn returned {pred.shape}, expected {(s, s, s)}")
                if not np.isfinite(pred).all():
                    raise RuntimeError(f"Non-finite prediction returned for tile origin={(oz0 + z0, oy0 + y0, ox0 + x0)}")

                w_tile = win[:dz, :dy, :dx]
                prob_sum[z0:z1, y0:y1, x0:x1] += pred[:dz, :dy, :dx] * w_tile
                weight_sum[z0:z1, y0:y1, x0:x1] += w_tile

    out = np.zeros((d, h, w), dtype=np.float32)
    nz = weight_sum > 0
    out[nz] = prob_sum[nz] / weight_sum[nz]
    return out


def extract_tangential_slab(
    ct: np.ndarray,
    prob: np.ndarray,
    *,
    half_thickness: int = 3,
    smooth_sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract face-on tangential CT & ink MIP slab around the dominant local sheet plane.

    Uses the 3D CT gradient structure tensor eigenvector of largest eigenvalue as sheet normal.
    Returns ``(tan_ct, tan_prob_mip, normal_zyx)``.
    """
    if ct.shape != prob.shape:
        raise ValueError(f"ct shape {ct.shape} != prob shape {prob.shape}")
    if ct.ndim != 3 or min(ct.shape) < 2:
        raise ValueError(f"Expected 3D volume with all axes >= 2, got {ct.shape}")
    if half_thickness < 0:
        raise ValueError(f"half_thickness must be >= 0, got {half_thickness}")
    if not np.isfinite(ct).all() or not np.isfinite(prob).all():
        raise ValueError("Non-finite values in ct or prob are not allowed in extract_tangential_slab")
    ct_f = ct.astype(np.float32)
    d, h, w = ct_f.shape
    ct_s = gaussian_filter(ct_f, sigma=smooth_sigma)
    gz, gy, gx = np.gradient(ct_s)
    # Sample inner core to avoid zero-padding border gradients
    sz0, sz1 = d // 6, max(d // 6 + 1, d - d // 6)
    sy0, sy1 = h // 6, max(h // 6 + 1, h - h // 6)
    sx0, sx1 = w // 6, max(w // 6 + 1, w - w // 6)
    grads = np.stack(
        [
            gz[sz0:sz1, sy0:sy1, sx0:sx1].ravel(),
            gy[sz0:sz1, sy0:sy1, sx0:sx1].ravel(),
            gx[sz0:sz1, sy0:sy1, sx0:sx1].ravel(),
        ],
        axis=1,
    ).astype(np.float64)
    if grads.shape[0] > 100_000:
        grads = grads[:: max(1, grads.shape[0] // 100_000)]
    tensor = grads.T @ grads
    eigvals, eigvecs = np.linalg.eigh(tensor)
    idx_ord = np.argsort(eigvals)
    u = eigvecs[:, int(idx_ord[0])]
    v = eigvecs[:, int(idx_ord[1])]
    normal = eigvecs[:, int(idx_ord[2])]
    normal /= max(float(np.linalg.norm(normal)), 1e-8)
    u /= max(float(np.linalg.norm(u)), 1e-8)
    v /= max(float(np.linalg.norm(v)), 1e-8)

    side = min(d, h, w)
    center = np.array([(d - 1) * 0.5, (h - 1) * 0.5, (w - 1) * 0.5], dtype=np.float64)
    grid_1d = np.linspace(-0.42 * side, 0.42 * side, side, dtype=np.float64)
    uu, vv = np.meshgrid(grid_1d, grid_1d, indexing="ij")

    ct_slab = np.empty((2 * half_thickness + 1, side, side), dtype=np.float32)
    pr_slab = np.empty((2 * half_thickness + 1, side, side), dtype=np.float32)
    for idx, off in enumerate(range(-half_thickness, half_thickness + 1)):
        pts = (
            center[:, None, None]
            + u[:, None, None] * uu[None, :, :]
            + v[:, None, None] * vv[None, :, :]
            + normal[:, None, None] * float(off)
        )
        ct_slab[idx] = map_coordinates(ct_f, pts, order=1, mode="nearest")
        pr_slab[idx] = map_coordinates(prob.astype(np.float32), pts, order=1, mode="nearest")

    return ct_slab.mean(axis=0), pr_slab.max(axis=0), normal.astype(np.float32)


def _save_preview_png(ct: np.ndarray, prob: np.ndarray, out_path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zc = ct.shape[0] // 2
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=220)
    axes[0].imshow(ct[zc], cmap="gray", origin="upper")
    axes[0].set_title(f"{title}\nCT slice (z_local={zc})", fontsize=9.5, fontweight="bold")
    axes[1].imshow(prob[zc], cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
    axes[1].set_title("Predicted ink probability", fontsize=9.5, fontweight="bold")
    lo = max(0, zc - 8)
    hi = min(prob.shape[0], zc + 9)
    axes[2].imshow(prob[lo:hi].max(axis=0), cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
    axes[2].set_title(f"Thin-slab MIP (z=[{lo},{hi}))", fontsize=9.5, fontweight="bold")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_tangential_preview_png(ct: np.ndarray, prob: np.ndarray, out_path: Path, title: str) -> None:
    """Render 3-panel 220-DPI view: cross-section overlay + face-on tangential CT & ink MIP."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tan_ct, tan_prob, normal = extract_tangential_slab(ct, prob)
    zc = ct.shape[0] // 2

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.1), dpi=220)
    axes[0].imshow(ct[zc], cmap="gray", origin="upper")
    axes[0].imshow(prob[zc], cmap="magma", vmin=0.0, vmax=1.0, alpha=0.50, origin="upper")
    axes[0].set_title(f"{title}\nCross-section (z={zc}) + ink", fontsize=9.0, fontweight="bold")

    axes[1].imshow(tan_ct, cmap="gray", origin="upper")
    axes[1].set_title(
        f"Face-on tangential CT\nn=({normal[0]:.2f}, {normal[1]:.2f}, {normal[2]:.2f})",
        fontsize=9.0,
        fontweight="bold",
    )

    axes[2].imshow(tan_prob, cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
    axes[2].set_title("Face-on tangential ink MIP\n(letter-view slab)", fontsize=9.0, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        type=Path,
        nargs="+",
        required=True,
        help="One or more trained ink3d checkpoints (.pt); multiple checkpoints are probability-averaged.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .npz or .zarr path")
    parser.add_argument("--scroll", type=str, default=None, help="Grand Prize scroll name (reads S3 anon)")
    parser.add_argument("--volume", type=str, default=None, help="Local .npz/.npy/.zarr or S3 zarr path")
    parser.add_argument("--voxel-size-um", type=float, default=None)
    parser.add_argument("--z-roi", type=int, nargs=2, default=None, metavar=("Z0", "Z1"))
    parser.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--umbilicus", type=Path, default=None, help="Optional umbilicus JSON (Exception 1)")
    parser.add_argument("--auto-umbilicus", action="store_true", help="Auto-fetch official S3 umbilicus if available")
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dummy-dino", action="store_true")
    parser.add_argument("--tta", action="store_true", help="4-fold YX rot90 test-time augmentation")
    parser.add_argument("--preview-png", type=Path, default=None)
    parser.add_argument("--tangential-preview-png", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if (args.scroll is None) == (args.volume is None):
        raise ValueError("Pass exactly one of --scroll or --volume")

    if args.scroll is not None:
        if args.scroll not in GRAND_PRIZE_SCROLLS:
            raise ValueError(f"Unknown Grand Prize scroll {args.scroll!r}")
        spec = GRAND_PRIZE_SCROLLS[args.scroll]
        vol_source = spec.s3_volume_path
        if args.voxel_size_um is not None and float(args.voxel_size_um) < spec.voxel_size_um - 1e-6:
            raise ValueError(
                f"Refusing --voxel-size-um {args.voxel_size_um} < registered Grand Prize voxel size "
                f"{spec.voxel_size_um} um for {spec.name} (would weaken the <= 2.5 mm crop bound)."
            )
        voxel_um = float(spec.voxel_size_um if args.voxel_size_um is None else args.voxel_size_um)
        title = f"{spec.name} ({voxel_um:.3f} um)"
    else:
        vol_source = args.volume
        voxel_um = float(9.362 if args.voxel_size_um is None else args.voxel_size_um)
        title = Path(str(vol_source)).name

    assert_inference_crop_compliant((int(args.crop_size), int(args.crop_size), int(args.crop_size)), voxel_um)
    if args.bbox is not None and args.z_roi is not None:
        raise ValueError("Specify at most one of --bbox or --z-roi, not both.")

    def _slice_bounds(shape_zyx: tuple[int, ...]) -> tuple[int, int, int, int, int, int]:
        d_lim, h_lim, w_lim = (int(v) for v in shape_zyx)
        if args.bbox is not None:
            bz0, by0, bx0, bz1, by1, bx1 = (int(v) for v in args.bbox)
        elif args.z_roi is not None:
            bz0, bz1 = (int(v) for v in args.z_roi)
            by0, bx0, by1, bx1 = 0, 0, h_lim, w_lim
        else:
            return 0, 0, 0, d_lim, h_lim, w_lim
        if not (0 <= bz0 < bz1 <= d_lim and 0 <= by0 < by1 <= h_lim and 0 <= bx0 < bx1 <= w_lim):
            raise ValueError(
                f"Invalid crop bounds {(bz0, by0, bx0, bz1, by1, bx1)} for volume shape {(d_lim, h_lim, w_lim)}"
            )
        return bz0, by0, bx0, bz1, by1, bx1

    if str(vol_source).endswith(".npy"):
        arr = np.load(vol_source)
        z0, y0, x0, z1, y1, x1 = _slice_bounds(arr.shape)
        subvol = np.asarray(arr[z0:z1, y0:y1, x0:x1])
    elif str(vol_source).endswith(".npz"):
        with np.load(vol_source) as d:
            arr = np.asarray(d["ct"])
        z0, y0, x0, z1, y1, x1 = _slice_bounds(arr.shape)
        subvol = np.asarray(arr[z0:z1, y0:y1, x0:x1])
    else:
        import s3fs
        import zarr

        if "://" in str(vol_source) or str(vol_source).startswith("vesuvius-challenge-open-data/"):
            fs = s3fs.S3FileSystem(anon=True)
            s3_rel = str(vol_source).replace("s3://", "").rstrip("/")
            store = fs.get_mapper(s3_rel)
            root = zarr.open(store, mode="r")
        else:
            root = zarr.open(str(vol_source), mode="r")
        arr = root["0"] if isinstance(root, zarr.hierarchy.Group) else root
        z0, y0, x0, z1, y1, x1 = _slice_bounds(arr.shape)
        subvol = np.asarray(arr[z0:z1, y0:y1, x0:x1])

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_paths = list(args.ckpt) if isinstance(args.ckpt, (list, tuple)) else [args.ckpt]
    loaded_ckpts: list[tuple[str, torch.nn.Module, dict[str, torch.Tensor] | None, int, tuple[int, ...]]] = []
    need_dino = False
    for cp in ckpt_paths:
        ckpt = torch.load(cp, map_location="cpu", weights_only=True)
        mtype = str(ckpt["model_type"])
        dino_dim = int(ckpt.get("dino_dim", 480))
        skip_ch = tuple(int(c) for c in ckpt.get("dino_skip_channels", [32, 64, 128]))
        widths = tuple(int(w) for w in ckpt.get("widths", [24, 48, 96, 160]))
        dropout_p = float(ckpt.get("dropout_p", 0.0))
        m = build_ink_model(
            mtype,
            dino_dim=dino_dim,
            dino_skip_channels=skip_ch,
            widths=widths,  # type: ignore[arg-type]
            dropout_p=dropout_p,
        )
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        m.to(device).eval()
        loaded_ckpts.append((mtype, m, ckpt.get("dino_unfrozen_state_dict"), dino_dim, skip_ch))
        if mtype in ("m2_dino_probe", "m4_rectodino", "m5_rectodino_v2"):
            need_dino = True

    dino_extractor = None
    base_dino_snapshot: dict[str, torch.Tensor] = {}
    if need_dino:
        first_dino = next(it for it in loaded_ckpts if it[0] in ("m2_dino_probe", "m4_rectodino", "m5_rectodino_v2"))
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=first_dino[3], skip_channels=first_dino[4]).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required for M2/M4/M5 inference")
            dino_extractor = DinoVolFeatureExtractor(args.dino_ckpt, args.villa_dir, frozen=True, device=device)
            # Snapshot base weights for any keys overridden by unfrozen checkpoints
            bb_sd = dino_extractor.backbone.state_dict()
            for _, _, dsd, _, _ in loaded_ckpts:
                if dsd:
                    for k in dsd:
                        if k not in base_dino_snapshot and k in bb_sd:
                            base_dino_snapshot[k] = bb_sd[k].detach().cpu().clone()

    umb_interp = None
    if args.umbilicus is not None:
        umb_interp = load_umbilicus_interpolator(args.umbilicus)
    elif args.auto_umbilicus and args.scroll in GP_UMBILICUS_S3:
        import json
        import s3fs

        fs_u = s3fs.S3FileSystem(anon=True)
        with fs_u.open(GP_UMBILICUS_S3[args.scroll], "r") as f:
            umb_raw = json.load(f)
        umb_interp = load_umbilicus_interpolator(umb_raw)
        print(f"Loaded official S3 umbilicus for {args.scroll} (Exception 1).", flush=True)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model_label = loaded_ckpts[0][0] if len(loaded_ckpts) == 1 else f"ensemble({','.join(it[0] for it in loaded_ckpts)})"

    prob_acc: np.ndarray | None = None
    for idx_m, (model_type, model, dino_sd, _, _) in enumerate(loaded_ckpts):
        if dino_extractor is not None and hasattr(dino_extractor, "backbone"):
            if dino_sd:
                dino_extractor.backbone.load_state_dict(dino_sd, strict=False)
            elif base_dino_snapshot:
                dino_extractor.backbone.load_state_dict(base_dino_snapshot, strict=False)

        @torch.no_grad()
        def _run_once(
            crop: np.ndarray,
            rad_np: np.ndarray | None,
            _mt: str = model_type,
            _m: torch.nn.Module = model,
        ) -> np.ndarray:
            ct_norm = (
                robust_normalize_ct_3d(torch.from_numpy(crop.astype(np.float32)))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device)
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if _mt == "m3_resunet":
                    out = _m(ct_norm)
                else:
                    assert dino_extractor is not None
                    rad_t = None if rad_np is None else torch.from_numpy(rad_np).unsqueeze(0).to(device)
                    if _mt == "m5_rectodino_v2":
                        ms = dino_extractor.forward_multiscale(ct_norm, already_normalized=True)
                        out = _m(ct_norm, dino_tokens=ms["tokens"], dino_skips=ms["skips"], radial_zyx=rad_t)
                    else:
                        tokens = dino_extractor(ct_norm, already_normalized=True)
                        if _mt == "m2_dino_probe":
                            out = {"ink_logits": _m(tokens, target_shape_dhw=tuple(int(v) for v in crop.shape))}
                        else:
                            out = _m(ct_norm, dino_tokens=tokens, radial_zyx=rad_t)
            return torch.sigmoid(out["ink_logits"][0, 0].float()).cpu().numpy().astype(np.float32)

        def predict_crop(crop: np.ndarray, global_origin: tuple[int, int, int]) -> np.ndarray:
            rad_np = None
            if umb_interp is not None:
                rad_np = compute_radial_field_zyx(
                    tuple(float(v) for v in global_origin),
                    tuple(int(v) for v in crop.shape),
                    umb_interp,
                )
            if not args.tta:
                return _run_once(crop, rad_np)
            dummy_lbl = np.zeros(crop.shape, dtype=np.int8)
            acc = np.zeros(crop.shape, dtype=np.float32)
            for k_rot in range(4):
                c_r, _, r_r = apply_3d_spatial_aug(
                    crop, dummy_lbl, rad_np, k_rot=k_rot, flip_z=False, flip_y=False, flip_x=False
                )
                p_r = _run_once(c_r, r_r)
                acc += np.ascontiguousarray(np.rot90(p_r, k=(4 - k_rot) % 4, axes=(1, 2)))
            return acc * 0.25

        print(
            f"Running compliant tiled inference [{idx_m + 1}/{len(loaded_ckpts)}]: model={model_type} subvol={subvol.shape} "
            f"crop={args.crop_size} ({args.crop_size * voxel_um / 1000.0:.3f} mm <= 2.500 mm) "
            f"overlap={args.overlap} tta={args.tta}",
            flush=True,
        )
        p_cur = infer_volume_tiled(
            subvol,
            predict_crop,
            crop_size=int(args.crop_size),
            overlap=int(args.overlap),
            voxel_size_um=voxel_um,
            origin_offset_zyx=(z0, y0, x0),
        )
        if prob_acc is None:
            prob_acc = p_cur.astype(np.float32)
        else:
            prob_acc += p_cur.astype(np.float32)
        if dino_extractor is not None and hasattr(dino_extractor, "backbone") and base_dino_snapshot:
            dino_extractor.backbone.load_state_dict(base_dino_snapshot, strict=False)

    assert prob_acc is not None
    prob = prob_acc / float(len(loaded_ckpts))
    model_type = model_label

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".zarr":
        import zarr

        root = zarr.open_group(str(args.out), mode="w")
        root.create_dataset(
            "ink_prob",
            data=(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8),
            chunks=(min(64, prob.shape[0]), min(64, prob.shape[1]), min(64, prob.shape[2])),
            overwrite=True,
        )
        root.attrs["origin_zyx"] = [z0, y0, x0]
        root.attrs["voxel_size_um"] = voxel_um
        root.attrs["model_type"] = model_type
        root.attrs["crop_size"] = int(args.crop_size)
    else:
        np.savez_compressed(
            args.out,
            ink_prob=prob.astype(np.float16),
            origin_zyx=np.array([z0, y0, x0], dtype=np.int64),
            voxel_size_um=np.array([voxel_um], dtype=np.float32),
        )

    if args.preview_png:
        _save_preview_png(subvol, prob, args.preview_png, f"{title} | {model_type}")
    if args.tangential_preview_png:
        save_tangential_preview_png(subvol, prob, args.tangential_preview_png, f"{title} | {model_type}")
    print(f"Saved inference output -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
