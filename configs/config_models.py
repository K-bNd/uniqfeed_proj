from typing import Literal

from pydantic import BaseModel, computed_field

TARGET_MODE_KEYPOINTS: dict[str, int] = {
    "soccernet26": 26,
    "sportlight57": 57,
}


class TrainConfig(BaseModel):
    """Base configuration shared across training tasks."""

    image_width: int = 640
    image_height: int = 360
    num_classes: int = 10
    in_channels: int = 3
    batch_size: int = 512
    start_lr: float = 3e-4
    base_lr: float = 3e-4
    min_lr: float = 1e-6
    backbone_lr_mult: float = 0.1
    warmup_ratio: float = 0.05
    base_batch_size: int = 8
    linear_scaling_lr: bool = False
    epochs: int = 50
    early_stopping: bool = False
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.002
    plateau_patience: int = 8
    plateau_factor: float = 0.5
    num_workers: int = 4
    optimizer: Literal["Adam", "AdamW", "SGD"] = "AdamW"
    optimizer_params: dict = {"weight_decay": 1e-2}
    lr_scheduler: Literal["step", "cosine", "plateau"] = "cosine"
    gradient_clip_val: float = 1.0
    precision: str = "bf16-mixed"
    use_compile: bool = False
    use_ema: bool = True
    ema_decay: float = 0.999
    # TODO: head-only warmup epochs before unfreezing the backbone


class CalibrationTrainConfig(TrainConfig):
    """Configuration for SoccerNet camera calibration heatmap training."""

    task: str = "calibration-2023"
    target_mode: Literal["soccernet26", "sportlight57"] = "sportlight57"
    backbone: str = "hrnet_w48.ms_in1k"
    head_channels: int = 256
    output_stride: int = 4
    pretrained: bool = True
    pad_multiple: int = 32
    sigma: float = 3.0  # heatmap pixels. Points: 3, lines: 4
    background: bool = True  # points: softmax. lines: False, sigmoid
    conf_threshold: float = 0.1  # tune on valid
    dist_threshold: float = 5.0  # input-image pixels
    solver_method: Literal["homography", "pnp"] = "homography"
    pos_weight: float = 1.0  # >1 upweights positive heatmap pixels
    geom_aug_prob: float = 0.0  # random scale/shift/rotate on train split
    val_vis_every_n_epochs: int = 5  # 0 disables validation overlays
    # TODO: try Adaptive Wing Loss or focal/KL loss for sparse heatmaps

    @computed_field
    @property
    def num_keypoints(self) -> int:
        """Number of foreground channels implied by ``target_mode``."""
        return TARGET_MODE_KEYPOINTS[self.target_mode]
