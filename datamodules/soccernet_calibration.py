import json
import zipfile
from pathlib import Path

import lightning as L
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import decode_image  # pyright: ignore[reportPrivateImportUsage]
from torchvision.transforms import v2

from configs.config_models import CalibrationTrainConfig
from datamodules.soccerpitch import (
    IGNORED_CLASSES,
    LINES_CLASSES,
    SOCCERNET_MEAN,
    SOCCERNET_STD,
)

REPO_ID = "SoccerNet/SN-Calibration-2023"
VALID_CLASSES = [c for c in LINES_CLASSES if c not in IGNORED_CLASSES]
VALID_CLASS_TO_IDX = {name: i for i, name in enumerate(VALID_CLASSES)}


class SoccerNetCalibrationDataset(Dataset):
    def __init__(self, split_dir: Path, transform: v2.Transform):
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

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        path = self.images[index]
        image = decode_image(str(path), mode="RGB")
        annotation = json.loads(path.with_suffix(".json").read_text())

        # One (N, 2) tensor per class, N = 0 if the class is not visible.
        # Coordinates are normalized, so resizing does not change them.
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
        }


def collate_polylines(batch: list[dict]) -> dict:
    """Pads polylines to (B, C, P, 2) with a (B, C, P) validity mask."""
    max_points = max(1, max(len(p) for s in batch for p in s["polylines"]))
    points = torch.zeros(len(batch), len(VALID_CLASSES), max_points, 2)
    mask = torch.zeros(
        len(batch), len(VALID_CLASSES), max_points, dtype=torch.bool
    )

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
    }


class SoccerNetCalibrationDataModule(L.LightningDataModule):
    def __init__(
        self,
        config: CalibrationTrainConfig,
        data_dir: str = REPO_ID,
    ):
        super().__init__()
        self.config = config
        self.data_dir = Path(data_dir)
        self.datasets: dict[str, SoccerNetCalibrationDataset] = {}

        self.transform = v2.Compose(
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
            self.datasets[split] = SoccerNetCalibrationDataset(
                self.data_dir / split, self.transform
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
