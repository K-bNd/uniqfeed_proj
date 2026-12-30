import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.trainer.states import TrainerFn


def _is_fitting(trainer) -> bool:
    return trainer is None or trainer.state.fn == TrainerFn.FITTING


class EMACallback(Callback):
    """Exponential Moving Average of model weights for eval/checkpointing."""

    def __init__(self, decay: float = 0.999) -> None:
        super().__init__()
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}

    def on_fit_start(self, trainer, pl_module) -> None:
        self.shadow = {
            name: param.detach().clone()
            for name, param in pl_module.named_parameters()
            if param.requires_grad and param.is_floating_point()
        }

    @torch.no_grad()
    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ) -> None:
        d = self.decay
        for name, param in pl_module.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(param.detach(), 1.0 - d)

    @torch.no_grad()
    def _apply_ema(self, pl_module) -> None:
        if not self.shadow:
            return
        self._backup = {}
        for name, param in pl_module.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def _restore(self, pl_module) -> None:
        if not self._backup:
            return
        for name, param in pl_module.named_parameters():
            if name in self._backup:
                param.copy_(self._backup[name])
        self._backup = {}

    def on_validation_start(self, trainer, pl_module) -> None:
        if _is_fitting(trainer):
            self._apply_ema(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        if _is_fitting(trainer):
            self._restore(pl_module)

    @torch.no_grad()
    def on_fit_end(self, trainer, pl_module) -> None:
        for name, param in pl_module.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name])
        self._backup = {}
