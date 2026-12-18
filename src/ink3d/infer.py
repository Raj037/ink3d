"""Rule-compliant <=2.5 mm tiled 3D ink inference CLI (whole-volume, z-ROI, or bbox)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .dataset_builder import load_umbilicus_interpolator
from .dinovol_adapter import DinoVolFeatureExtractor, DummyDinoExtractor, robust_normalize_ct_3d
from .guards import assert_inference_crop_compliant
from .models import compute_radial_field_zyx
from .registry import GRAND_PRIZE_SCROLLS
from .train import build_ink_model


def make_blend_window_3d(crop_size: int) -> np.ndarray:
    """Create a smooth positive 3D separable Hann window for overlap blending (Exception 2)."""
    s = int(crop_size)
    if s <= 1:
        return np.ones((s, s, s), dtype=np.float32)
    w1 = np.hanning(s).astype(np.float32)
    # Clamp tails strictly positive so boundary voxels always receive nonzero weight.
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
                if int((crop > 0).sum()) == 0:
                    continue

                pred = np.asarray(
                    predict_crop_fn(crop, (oz0 + z0, oy0 + y0, ox0 + x0)),
                    dtype=np.float32,
                )
                if pred.shape != (s, s, s):
                    raise RuntimeError(f"predict_crop_fn returned {pred.shape}, expected {(s, s, s)}")

                w_tile = win[:dz, :dy, :dx]
                prob_sum[z0:z1, y0:y1, x0:x1] += pred[:dz, :dy, :dx] * w_tile
                weight_sum[z0:z1, y0:y1, x0:x1] += w_tile

    out = np.zeros((d, h, w), dtype=np.float32)
    nz = weight_sum > 0
    out[nz] = prob_sum[nz] / weight_sum[nz]
    return out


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
    # Maximum-intensity projection across central thin slab (+/-8 slices)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained ink3d checkpoint (.pt)")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz or .zarr path")
    parser.add_argument("--scroll", type=str, default=None, help="Grand Prize scroll name (reads S3 anon)")
    parser.add_argument("--volume", type=str, default=None, help="Local .npz/.npy/.zarr or S3 zarr path")
    parser.add_argument("--voxel-size-um", type=float, default=None)
    parser.add_argument("--z-roi", type=int, nargs=2, default=None, metavar=("Z0", "Z1"))
    parser.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--umbilicus", type=Path, default=None, help="Optional umbilicus JSON (Exception 1)")
    parser.add_argument("--villa-dir", type=Path, default=None)
    parser.add_argument("--dino-ckpt", type=Path, default=None)
    parser.add_argument("--dummy-dino", action="store_true")
    parser.add_argument("--preview-png", type=Path, default=None)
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
        voxel_um = float(args.voxel_size_um or spec.voxel_size_um)
        title = f"{spec.name} ({voxel_um:.3f} um)"
    else:
        vol_source = args.volume
        voxel_um = float(args.voxel_size_um or 9.362)
        title = Path(str(vol_source)).name

    assert_inference_crop_compliant((int(args.crop_size), int(args.crop_size), int(args.crop_size)), voxel_um)

    # Load requested region
    if str(vol_source).endswith(".npy"):
        arr = np.load(vol_source)
        z0, y0, x0 = 0, 0, 0
        if args.bbox is not None:
            z0, y0, x0, z1, y1, x1 = (int(v) for v in args.bbox)
            subvol = np.asarray(arr[z0:z1, y0:y1, x0:x1])
        elif args.z_roi is not None:
            z0, z1 = (int(v) for v in args.z_roi)
            subvol = np.asarray(arr[z0:z1])
        else:
            subvol = np.asarray(arr)
    elif str(vol_source).endswith(".npz"):
        with np.load(vol_source) as d:
            subvol = np.asarray(d["ct"])
        z0, y0, x0 = 0, 0, 0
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
        if args.bbox is not None:
            z0, y0, x0, z1, y1, x1 = (int(v) for v in args.bbox)
        elif args.z_roi is not None:
            z0, z1 = (int(v) for v in args.z_roi)
            y0, x0, y1, x1 = 0, 0, int(arr.shape[1]), int(arr.shape[2])
        else:
            z0, y0, x0 = 0, 0, 0
            z1, y1, x1 = (int(v) for v in arr.shape)
        subvol = np.asarray(arr[z0:z1, y0:y1, x0:x1])

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_type = str(ckpt["model_type"])
    dino_dim = int(ckpt.get("dino_dim", 480))
    widths = tuple(int(w) for w in ckpt.get("widths", [24, 48, 96, 160]))
    model = build_ink_model(model_type, dino_dim=dino_dim, widths=widths)  # type: ignore[arg-type]
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    dino_extractor = None
    if model_type in ("m2_dino_probe", "m4_rectodino"):
        if args.dummy_dino:
            dino_extractor = DummyDinoExtractor(embed_dim=dino_dim).to(device).eval()
        else:
            if args.villa_dir is None or args.dino_ckpt is None:
                raise ValueError("--villa-dir and --dino-ckpt are required for M2/M4 inference")
            dino_extractor = DinoVolFeatureExtractor(args.dino_ckpt, args.villa_dir, frozen=True, device=device)

    umb_interp = load_umbilicus_interpolator(args.umbilicus) if args.umbilicus else None
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def predict_crop(crop: np.ndarray, global_origin: tuple[int, int, int]) -> np.ndarray:
        ct_norm = robust_normalize_ct_3d(torch.from_numpy(crop.astype(np.float32))).unsqueeze(0).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if model_type == "m3_resunet":
                out = model(ct_norm)
            else:
                assert dino_extractor is not None
                tokens = dino_extractor(ct_norm, already_normalized=True)
                if model_type == "m2_dino_probe":
                    out = {"ink_logits": model(tokens, target_shape_dhw=tuple(int(v) for v in crop.shape))}
                else:
                    rad_t = None
                    if umb_interp is not None:
                        rad_np = compute_radial_field_zyx(
                            tuple(float(v) for v in global_origin),
                            tuple(int(v) for v in crop.shape),
                            umb_interp,
                        )
                        rad_t = torch.from_numpy(rad_np).unsqueeze(0).to(device)
                    out = model(ct_norm, dino_tokens=tokens, radial_zyx=rad_t)
        return torch.sigmoid(out["ink_logits"][0, 0].float()).cpu().numpy().astype(np.float32)

    print(
        f"Running compliant tiled inference: model={model_type} subvol={subvol.shape} "
        f"crop={args.crop_size} ({args.crop_size * voxel_um / 1000.0:.3f} mm <= 2.500 mm) "
        f"overlap={args.overlap}",
        flush=True,
    )
    prob = infer_volume_tiled(
        subvol,
        predict_crop,
        crop_size=int(args.crop_size),
        overlap=int(args.overlap),
        voxel_size_um=voxel_um,
        origin_offset_zyx=(z0, y0, x0),
    )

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
    print(f"Saved inference output -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
