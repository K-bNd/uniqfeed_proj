import torch
from torch import nn

from .model import ModelImplem


class MockNN(ModelImplem, pipeline_tag="camera-calibration"):
    """Minimal conv mock for end-to-end heatmap pipeline checks."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 16,
        out_channels: int = 27,
    ):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                hidden_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("BasicNN has no separable encoder layer")
