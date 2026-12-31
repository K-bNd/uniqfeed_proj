import json
import zipfile
from pathlib import Path

import cv2
import lightning as L
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from configs.config_models import CalibrationTrainConfig
from datamodules.keypoints import extract_sportlight57_keypoints
from datamodules.soccerpitch import (
    HFLIP_CLASSES,
    IGNORED_CLASSES,
    LINES_CLASSES,
    SOCCERNET_MEAN,
    SOCCERNET_STD,
)

REPO_ID = "SoccerNet/SN-Calibration-2023"
VALID_CLASSES = [c for c in LINES_CLASSES if c not in IGNORED_CLASSES]
VALID_CLASS_TO_IDX = {name: i for i, name in enumerate(VALID_CLASSES)}


def _apply_random_affine(
    image: torch.Tensor,
    annotation: dict,
    max_angle_deg: float = 3.0,
    scale_range: tuple[float, float] = (0.85, 1.15),
    max_shift: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Apply matching mild affine warp to a (3, H, W) image and annotations.

    Args:
        image (torch.Tensor): RGB tensor of shape ``(3, H, W)``.
        annotation (dict): Frame JSON mapping class names to normalized points.
        max_angle_deg (float): Symmetric rotation range in degrees.
        scale_range (tuple[float, float]): Uniform ``(min, max)`` scale range.
        max_shift (float): Max translation as a fraction of image width/height.

    Returns:
        tuple[torch.Tensor, dict]: Warped image tensor and transformed dict.
    """
    _, h, w = image.shape
    sx, sy = float(max(w - 1, 1)), float(max(h - 1, 1))
    angle = float(torch.empty(()).uniform_(-max_angle_deg, max_angle_deg))
    scale = float(torch.empty(()).uniform_(scale_range[0], scale_range[1]))
    tx = float(torch.empty(()).uniform_(-max_shift, max_shift)) * w
    ty = float(torch.empty(()).uniform_(-max_shift, max_shift)) * h

    mat = cv2.getRotationMatrix2D((sx / 2.0, sy / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    hwc = image.permute(1, 2, 0).numpy()
    warped = cv2.warpAffine(
        hwc,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    image_out = torch.from_numpy(np.ascontiguousarray(warped)).permute(2, 0, 1)

    ann_out: dict = {}
    for name, points in annotation.items():
        if name in IGNORED_CLASSES or not points:
            continue
        new_pts = []
        for p in points:
            px = p["x"] * sx
            py = p["y"] * sy
            nx = (mat[0, 0] * px + mat[0, 1] * py + mat[0, 2]) / sx
            ny = (mat[1, 0] * px + mat[1, 1] * py + mat[1, 2]) / sy
            new_pts.append({"x": float(nx), "y": float(ny)})
        ann_out[name] = new_pts
    return image_out, ann_out


class SoccerNetCalibrationDataset(Dataset):
    """PyTorch dataset reading SoccerNet calibration frames and polylines."""

    def __init__(
        self,
        split_dir: Path,
        transform: v2.Transform,
        hflip_prob: float = 0.0,
        geom_aug_prob: float = 0.0,
        target_mode: str = "sportlight57",
    ):
        self.images = sorted(split_dir.rglob("*.jpg"))
        if not self.images:
            raise FileNotFoundError(f"No .jpg frames under {split_dir}")

        missing = [
            p for p in self.images if not p.with_suffix(".json").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} frames lack annotations, e.g. {missing[0]}"
            )
        self.transform = transform
        self.hflip_prob = hflip_prob
        self.geom_aug_prob = geom_aug_prob
        self.target_mode = target_mode

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        path = self.images[index]
        image = decode_image(str(path), mode=ImageReadMode.RGB)
        annotation = json.loads(path.with_suffix(".json").read_text())

        do_hflip = (
            self.hflip_prob > 0.0 and torch.rand(()).item() < self.hflip_prob
        )
        if do_hflip:
            image = torch.flip(image, dims=(-1,))
            flipped_ann: dict = {}
            for name, points in annotation.items():
                if name in IGNORED_CLASSES or not points:
                    continue
                flipped_ann[HFLIP_CLASSES[name]] = [
                    {"x": 1.0 - p["x"], "y": p["y"]} for p in points
                ]
            annotation = flipped_ann

        if (
            self.geom_aug_prob > 0.0
            and torch.rand(()).item() < self.geom_aug_prob
        ):
            image, annotation = _apply_random_affine(image, annotation)

        if self.target_mode == "sportlight57":
            kpts, kpt_mask = extract_sportlight57_keypoints(annotation)
            polylines = [
                kpts[i, kpt_mask[i]] for i in range(kpts.shape[0])
            ]
        else:
            # One (N, 2) tensor per class, N = 0 if not visible.
            # Coordinates are normalized, so resizing does not change them.
            # TODO: line-extremity target mode (K=2, NBJW / PnLCalib)
            # TODO: random scale/crop/affine augmentation transforming points
            polylines = [torch.zeros((0, 2)) for _ in VALID_CLASSES]
            for name, points in annotation.items():
                if name in IGNORED_CLASSES or not points:
                    continue
                polylines[VALID_CLASS_TO_IDX[name]] = torch.tensor(
                    [[p["x"], p["y"]] for p in points], dtype=torch.float32
                )

        return {
            "image": self.transform(image),
            "polylines": polylines,
            "frame_id": path.stem,
            "raw_annot": annotation,
        }


def collate_polylines(batch: list[dict]) -> dict:
    """Pad polylines to ``(B, C, P, 2)`` with a ``(B, C, P)`` validity mask.

    Args:
        batch (list[dict]): List of sample dicts from the dataset.

    Returns:
        dict: Collated dict with ``image``, ``points``, ``mask``,
            ``frame_id``, and ``raw_annot``.
    """
    num_classes = len(batch[0]["polylines"])
    max_points = max(1, max(len(p) for s in batch for p in s["polylines"]))
    points = torch.zeros(len(batch), num_classes, max_points, 2)
    mask = torch.zeros(len(batch), num_classes, max_points, dtype=torch.bool)

    for b, sample in enumerate(batch):
        for c, polyline in enumerate(sample["polylines"]):
            n = len(polyline)
            points[b, c, :n] = polyline
            mask[b, c, :n] = True

    return {
        "image": torch.stack([s["image"] for s in batch]),
        "points": points,
        "mask": mask,
        "frame_id": [s["frame_id"] for s in batch],
        "raw_annot": [s["raw_annot"] for s in batch],
    }


class SoccerNetCalibrationDataModule(L.LightningDataModule):
    """Lightning DataModule for the SoccerNet Calibration 2023 dataset."""

    def __init__(
        self,
        config: CalibrationTrainConfig,
        data_dir: str = REPO_ID,
    ):
        super().__init__()
        self.config = config
        self.data_dir = Path(data_dir)
        self.datasets: dict[str, SoccerNetCalibrationDataset] = {}

        self.train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(
                    (config.image_height, config.image_width),
                    interpolation=v2.InterpolationMode.BILINEAR,
                ),
                v2.RandomApply(
                    [
                        v2.ColorJitter(
                            brightness=0.3,
                            contrast=0.3,
                            saturation=0.3,
                            hue=0.05,
                        )
                    ],
                    p=0.8,
                ),
                v2.RandomApply([v2.JPEG(quality=(40, 95))], p=0.3),
                v2.RandomApply(
                    [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
                    p=0.2,
                ),
                v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
                v2.RandomAutocontrast(p=0.15),
                v2.RandomGrayscale(p=0.05),
                v2.ToDtype(torch.float32, scale=True),
                v2.RandomApply(
                    [v2.GaussianNoise(mean=0.0, sigma=0.03, clip=True)],
                    p=0.3,
                ),
                v2.Normalize(mean=SOCCERNET_MEAN, std=SOCCERNET_STD),
                v2.RandomErasing(
                    p=0.25, scale=(0.01, 0.05), ratio=(0.3, 3.3)
                ),
            ]
        )
        self.eval_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(
                    (config.image_height, config.image_width),
                    interpolation=v2.InterpolationMode.BILINEAR,
                ),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=SOCCERNET_MEAN, std=SOCCERNET_STD),
            ]
        )

    def prepare_data(self) -> None:
        """Download and extract only. Do not assign state here."""
        for split in ("train", "valid", "test"):
            split_dir = self.data_dir / split
            done = split_dir / ".extracted"
            if done.exists() or any(split_dir.rglob("*.jpg")):
                continue

            local_archive = self.data_dir / f"{split}.zip"
            if local_archive.exists():
                archive = local_archive
            else:
                # Uses HF_TOKEN or the token saved by `hf auth login`.
                archive = hf_hub_download(
                    repo_id=REPO_ID,
                    filename=f"{split}.zip",
                    repo_type="dataset",
                )
            # Archives already contain a top-level `{split}/` folder.
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(self.data_dir)
            done.touch()  # written last, so a partial extract is redone

    def setup(self, stage: str | None = None) -> None:
        splits = {
            "fit": ("train", "valid"),
            "validate": ("valid",),
            "test": ("test",),
            None: ("train", "valid", "test"),
        }[stage]
        for split in splits:
            is_train = split == "train"
            self.datasets[split] = SoccerNetCalibrationDataset(
                self.data_dir / split,
                self.train_transform if is_train else self.eval_transform,
                hflip_prob=0.5 if is_train else 0.0,
                geom_aug_prob=self.config.geom_aug_prob if is_train else 0.0,
                target_mode=self.config.target_mode,
            )

    def _loader(self, split: str, train: bool = False) -> DataLoader:
        return DataLoader(
            self.datasets[split],
            batch_size=self.config.batch_size,
            shuffle=train,
            drop_last=train,
            num_workers=self.config.num_workers,
            collate_fn=collate_polylines,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", train=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("valid")

    def test_dataloader(self) -> DataLoader:
        return self._loader("test")
