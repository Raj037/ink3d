"""Frozen registry of the 13 2027 Grand Prize evaluation scrolls and 6 non-GP training scrolls."""

from __future__ import annotations

from dataclasses import dataclass

S3_BUCKET = "vesuvius-challenge-open-data"


@dataclass(frozen=True)
class GrandPrizeScrollSpec:
    """One of the 13 eligible 2027 Grand Prize 8-9 um scroll volumes."""

    name: str
    volume_id: str
    s3_volume_path: str
    voxel_size_um: float
    energy_kev: int
    shape_zyx: tuple[int, int, int]
    propagation_m: float = 1.2

    @property
    def z_forbidden_start(self) -> int:
        """Start of the reserved highest-z third (strictly forbidden for training)."""
        return (2 * self.shape_zyx[0]) // 3


@dataclass(frozen=True)
class TrainingScrollSpec:
    """A non-Grand-Prize scroll from the public ``stos`` 3D scribble corpus."""

    name: str
    stos_volume_s3: str
    native_lowres_volume_s3: str
    native_level: int
    native_voxel_size_um: float
    native_energy_kev: int
    native_propagation_m: float
    transform_json_s3: str | None
    invert_transform: bool
    pyramid_scale_from_l0: float
    cv_split: str  # "train" or "val_unseen"
    extra_phase_variants_s3: dict[str, tuple[str, str | None, bool]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.extra_phase_variants_s3 is None:
            object.__setattr__(self, "extra_phase_variants_s3", {})


GRAND_PRIZE_SCROLLS: dict[str, GrandPrizeScrollSpec] = {
    "PHerc0125": GrandPrizeScrollSpec(
        "PHerc0125", "20250821151825",
        f"{S3_BUCKET}/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (20840, 8387, 8387),
    ),
    "PHerc0191": GrandPrizeScrollSpec(
        "PHerc0191", "20250821151635",
        f"{S3_BUCKET}/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (18977, 8387, 8387),
    ),
    "PHerc0211": GrandPrizeScrollSpec(
        "PHerc0211", "20250821151803",
        f"{S3_BUCKET}/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (19416, 7948, 7948),
    ),
    "PHerc0257": GrandPrizeScrollSpec(
        "PHerc0257", "20250821151750",
        f"{S3_BUCKET}/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (18872, 8388, 8388),
    ),
    "PHerc0268": GrandPrizeScrollSpec(
        "PHerc0268", "20251110183117",
        f"{S3_BUCKET}/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr",
        8.640, 116, (14833, 12145, 12145),
    ),
    "PHerc0358": GrandPrizeScrollSpec(
        "PHerc0358", "20250821151737",
        f"{S3_BUCKET}/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (14744, 7783, 7783),
    ),
    "PHerc0800": GrandPrizeScrollSpec(
        "PHerc0800", "20250521135224",
        f"{S3_BUCKET}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr",
        8.640, 116, (24298, 9867, 9867),
    ),
    "PHerc0813": GrandPrizeScrollSpec(
        "PHerc0813", "20250821151723",
        f"{S3_BUCKET}/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (16993, 7947, 7947),
    ),
    "PHerc0826": GrandPrizeScrollSpec(
        "PHerc0826", "20250821151701",
        f"{S3_BUCKET}/PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (16920, 8169, 8169),
    ),
    "PHerc1203": GrandPrizeScrollSpec(
        "PHerc1203", "20250820131727",
        f"{S3_BUCKET}/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (18977, 6844, 6844),
    ),
    "PHerc1218": GrandPrizeScrollSpec(
        "PHerc1218", "20250521120456",
        f"{S3_BUCKET}/PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr",
        8.640, 116, (23247, 7593, 7593),
    ),
    "PHerc1447": GrandPrizeScrollSpec(
        "PHerc1447", "20250521151220",
        f"{S3_BUCKET}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        8.640, 116, (24297, 8343, 8343),
    ),
    "PHerc1545": GrandPrizeScrollSpec(
        "PHerc1545", "20250821151648",
        f"{S3_BUCKET}/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr",
        9.362, 113, (20961, 7506, 7506),
    ),
}


TRAINING_SCROLLS: dict[str, TrainingScrollSpec] = {
    "PHerc0139": TrainingScrollSpec(
        name="PHerc0139",
        stos_volume_s3=f"{S3_BUCKET}/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
        native_level=0,
        native_voxel_size_um=9.362,
        native_energy_kev=113,
        native_propagation_m=1.2,
        transform_json_s3=f"{S3_BUCKET}/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json",
        invert_transform=False,
        pyramid_scale_from_l0=1.0,
        cv_split="train",
        extra_phase_variants_s3={
            "pag0": (
                f"{S3_BUCKET}/PHerc0139/volumes/20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr",
                f"{S3_BUCKET}/PHerc0139/transforms/20251107132835-to-20250728140407-r1/fit/transform.json",
                True,
            ),
            "pag50": (
                f"{S3_BUCKET}/PHerc0139/volumes/20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr",
                f"{S3_BUCKET}/PHerc0139/transforms/20251107135911-to-20250728140407-r1/fit/transform.json",
                True,
            ),
        },
    ),
    "PHerc0814": TrainingScrollSpec(
        name="PHerc0814",
        stos_volume_s3=f"{S3_BUCKET}/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
        native_level=0,
        native_voxel_size_um=9.362,
        native_energy_kev=113,
        native_propagation_m=1.2,
        transform_json_s3=f"{S3_BUCKET}/PHerc0814/transforms/20260309142202-to-20250804134230-r2/fit/transform.json",
        invert_transform=False,
        pyramid_scale_from_l0=1.0,
        cv_split="val_unseen",
    ),
    "PHerc0009B": TrainingScrollSpec(
        name="PHerc0009B",
        stos_volume_s3=f"{S3_BUCKET}/PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr",
        native_level=0,
        native_voxel_size_um=8.640,
        native_energy_kev=116,
        native_propagation_m=1.2,
        transform_json_s3=f"{S3_BUCKET}/PHerc0009B/transforms/20250521125136-to-20250820154339-r2/fit/transform.json",
        invert_transform=True,  # r2 maps 8.640um -> 2.401um; invert to map stos labels -> 8.640um
        pyramid_scale_from_l0=1.0,
        cv_split="val_unseen",
    ),
    "PHerc0500P2": TrainingScrollSpec(
        name="PHerc0500P2",
        stos_volume_s3=f"{S3_BUCKET}/PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr",
        native_level=0,
        native_voxel_size_um=9.362,
        native_energy_kev=113,
        native_propagation_m=1.2,
        transform_json_s3=f"{S3_BUCKET}/PHerc0500P2/transforms/20250526151718-to-20250820143440-r2/fit/transform.json",
        invert_transform=False,
        pyramid_scale_from_l0=1.0,
        cv_split="train",
    ),
    "PHerc1667": TrainingScrollSpec(
        name="PHerc1667",
        stos_volume_s3=f"{S3_BUCKET}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        native_level=2,
        native_voxel_size_um=9.596,
        native_energy_kev=78,
        native_propagation_m=0.2,
        transform_json_s3=None,
        invert_transform=False,
        pyramid_scale_from_l0=0.25,
        cv_split="train",
    ),
    "PHercParis4": TrainingScrollSpec(
        name="PHercParis4",
        stos_volume_s3=f"{S3_BUCKET}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        native_lowres_volume_s3=f"{S3_BUCKET}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        native_level=2,
        native_voxel_size_um=9.600,
        native_energy_kev=78,
        native_propagation_m=0.2,
        transform_json_s3=None,
        invert_transform=False,
        pyramid_scale_from_l0=0.25,
        cv_split="train",
    ),
}
