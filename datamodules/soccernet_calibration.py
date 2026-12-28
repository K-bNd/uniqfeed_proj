import json
import os
import sys

import cv2 as cv
import huggingface_hub
import lightning as L
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from configs.config_models import CalibrationTrainConfig
from datamodules.soccerpitch import SoccerPitch, SOCCERNET_MEAN, SOCCERNET_STD


class SoccerNetDataset(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        config: CalibrationTrainConfig,
    ):
        self.data_dir = data_dir
        self.config = config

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

        dataset_dir = os.path.join(datasetpath, split)
        if not os.path.exists(dataset_dir):
            print("Invalid dataset path !")
            sys.exit(-1)

        frames = [f for f in os.listdir(dataset_dir) if ".jpg" in f]

        self.data = []
        self.n_samples = 0
        for frame in frames:
            frame_index = frame.split(".")[0]
            annotation_file = os.path.join(dataset_dir, f"{frame_index}.json")
            if not os.path.exists(annotation_file):
                continue
            with open(annotation_file, "r") as f:
                groundtruth_lines = json.load(f)
            img_path = os.path.join(dataset_dir, frame)
            if groundtruth_lines:
                self.data.append(
                    {
                        "image_path": img_path,
                        "annotations": groundtruth_lines,
                    }
                )

    def prepare_data(self) -> None:
        huggingface_hub.login(add_to_git_credential=False)
        self.train_dataset = load_dataset(
            "SoccerNet/SN-Calibration-2023",
            split="train",
            data_dir=self.data_dir,
            token=True,
            streaming=False,
        ).with_format("torch")
        self.test_dataset = load_dataset(
            "SoccerNet/SN-Calibration-2023",
            split="test",
            data_dir=self.data_dir,
            token=True,
            streaming=False,
        ).with_format("torch")
        self.val_dataset = load_dataset(
            "SoccerNet/SN-Calibration-2023",
            split="valid",
            data_dir=self.data_dir,
            token=True,
            streaming=False,
        ).with_format("torch")

    def _apply_transforms(self, examples, transform):
        """
        Helper function to apply transforms to a batch of examples.
        Handles the 'image' key provided by the HF dataset.
        Converts images to RGB if they are not already.
        """
        # Check if 'image' key exists
        if "image" not in examples:
            raise KeyError("Expected 'image' key in the dataset examples.")

        transformed_images = []
        for img in examples["image"]:
            try:
                # handle RGBA images for normalization
                rgb_img = img.convert("RGB")
                transformed_images.append(transform(rgb_img))
            except Exception as e:
                print(f"Error processing image: {e}")
                transformed_images.append(None)

        # Filter out None values if any were added
        valid_indices = [
            i for i, img in enumerate(transformed_images) if img is not None
        ]

        if not valid_indices:
            # Return empty tensors if no valid images processed in the batch
            # Adjust dimensions based on your model's expected input
            return {
                "x": torch.empty(
                    (0, 3, self.config.train_res, self.config.train_res)
                ),
                "y": torch.empty(0, dtype=torch.long),
            }

        # Stack only the valid transformed images
        output_batch = {
            "x": torch.stack([transformed_images[i] for i in valid_indices]),
            # Filter labels corresponding to valid images
            "y": torch.tensor(
                [examples["label"][i] for i in valid_indices], dtype=torch.long
            ),
        }
        return output_batch

    def setup(self, stage: str | None = None):
        """
        Loads the dataset splits and applies transforms.
        Called automatically by PyTorch Lightning.
        """
        print(f"Setting up data for stage: {stage}")
        try:
            if stage == "fit":
                self.train_dataset.set_transform(
                    lambda x: self._apply_transforms(x, self.transform)
                )
                self.val_dataset.set_transform(
                    lambda x: self._apply_transforms(x, self.transform)
                )

            if stage == "test":
                # Use streaming=True for IterableDataset behavior
                self.test_dataset.set_transform(
                    lambda x: self._apply_transforms(x, self.transform)
                )

        except Exception as e:
            print(f"""ERROR loading dataset: {e}
            Potential Issues & Solutions:
                1. Authentication: Did you run `huggingface-cli login`?
                2. Network: Check your internet connection.
                3. Cache Issues: Try clearing the cache dir specified ?

            """)
            raise  # Re-raise the exception after printing help

    def __getitem__(self, index):
        item = self.data[index]

        img = cv.imread(item["image_path"])  # DONE
        img = cv.resize(
            img,
            (self.width, self.height),
            interpolation=cv.INTER_LINEAR,  # type: ignore
        )  # type: ignore # DONE

        mask = np.zeros(img.shape[:-1], dtype=np.uint8)
        img = np.asarray(img, np.float32) / 255.0  # DONE
        img -= self.mean  # DONE
        img /= self.std  # DONE
        img = img.transpose((2, 0, 1))  # NEEDED?
        for class_number, class_ in enumerate(SoccerPitch.LINES_CLASSES):
            if class_ in item["annotations"]:
                key = class_
                line = item["annotations"][key]
                prev_point = line[0]
                for i in range(1, len(line)):
                    next_point = line[i]
                    cv.line(
                        mask,
                        (
                            int(prev_point["x"] * mask.shape[1]),
                            int(prev_point["y"] * mask.shape[0]),
                        ),
                        (
                            int(next_point["x"] * mask.shape[1]),
                            int(next_point["y"] * mask.shape[0]),
                        ),
                        class_number + 1,
                        2,
                    )
                    prev_point = next_point
        return img, mask

    def train_dataloader(self):
        if self.train_dataset is None:
            raise RuntimeError(
                "Train dataset not initialized. Run setup() first."
            )
        # For IterableDataset, set shuffle=False in DataLoader; shuffling is handled by .shuffle() on the dataset itself.
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,  # Usually good for GPU training
            persistent_workers=self.config.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )
