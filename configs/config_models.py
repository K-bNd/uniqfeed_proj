from typing import Literal

from pydantic import BaseModel


class TrainConfig(BaseModel):
    image_width: int = 640
    image_height: int = 360
    num_classes: int = 10
    in_channels: int = 3
    batch_size: int = 512
    start_lr: float = 0.1
    base_lr: float = 0.1
    base_batch_size: int = 256
    linear_scaling_lr: bool = False
    epochs: int = 300
    early_stopping: bool = False
    early_stopping_patience: int = 5
    plateau_patience: int = 8
    plateau_factor: float = 0.5
    num_workers: int = 4
    optimizer: Literal["Adam", "AdamW", "SGD"] = "AdamW"
    optimizer_params: dict = {}
    lr_scheduler: Literal["step", "cosine", "plateau"] = "cosine"
    lr_scheduler_params: dict = {}
    gradient_clip_val: float = 0.0
    use_bce: bool = False


class CalibrationTrainConfig(TrainConfig):
    task: str = "calibration-2023"
    num_keypoints: int = 57
    sigma: float = 3.0  # heatmap pixels. Points: 3, lines: 4
    background: bool = True  # points: softmax. lines: False, sigmoid
    conf_threshold: float = 0.1  # tune on valid
    dist_threshold: float = 5.0  # input-image pixels
