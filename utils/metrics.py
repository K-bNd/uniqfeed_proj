from __future__ import annotations

import concurrent.futures as cf
import contextlib
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torchmetrics import Metric

from utils.evaluate_camera import evaluate_camera_prediction, get_polylines
from utils.evaluate_extremities import mirror_labels, scale_points


class KeypointL2Metric(Metric):
    """TorchMetrics port of Sportlight's L2metric (PCK, precision, recall)."""

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(
        self,
        num_keypoints: int = 30,
        conf_threshold: float = 0.5,
        pck_thresholds: tuple[float, ...] = (2.0, 5.0, 10.0, 50.0),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        self.pck_thresholds = tuple(float(t) for t in pck_thresholds)

        self.add_state(
            "l2_sum",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "num_tp",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "gt_points",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "pred_points",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_fp",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_fn",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "pck_hits",
            default=torch.zeros(len(self.pck_thresholds), dtype=torch.int64),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update metric state.

        Args:
            preds (torch.Tensor): Shape ``(B, K, 3)`` with ``(x, y, conf)``.
            targets (torch.Tensor): Shape ``(B, K, 3)`` or flat ``(B, K * 3)``;
                ``-1`` x for missing points.
        """
        kpts = targets.reshape(-1, self.num_keypoints, 3).to(
            device=preds.device, dtype=preds.dtype
        )
        l2 = torch.linalg.vector_norm(preds[:, :, :2] - kpts[:, :, :2], dim=-1)
        conf = preds[:, :, 2]

        gt_valid = kpts[:, :, 0] != -1
        pred_valid = conf > self.conf_threshold
        tp_mask = gt_valid & pred_valid

        tp_errors = l2[tp_mask]
        self.num_tp += tp_mask.count_nonzero()
        self.l2_sum += tp_errors.to(torch.float64).sum()
        self.gt_points += gt_valid.count_nonzero()
        self.pred_points += pred_valid.count_nonzero()
        self.n_fp += (~gt_valid & pred_valid).count_nonzero()
        self.n_fn += (~pred_valid & gt_valid).count_nonzero()

        for i, threshold in enumerate(self.pck_thresholds):
            self.pck_hits[i] += (tp_errors < threshold).count_nonzero()

    def compute(self) -> torch.Tensor:
        if self.num_tp > 0:
            return (self.l2_sum / self.num_tp.to(torch.float64)).to(
                torch.float32
            )
        return torch.tensor(
            float("inf"), device=self.l2_sum.device, dtype=torch.float32
        )

    def compute_summary(self, prefix: str = "") -> dict[str, float]:
        """Compute summary dictionary for keypoint detection metrics.

        Args:
            prefix (str): Optional prefix prepended to metric keys.

        Returns:
            dict[str, float]: L2, accuracy, precision, recall, and PCK values.
        """
        name_prefix = f"{prefix}_" if prefix else ""
        tp = float(self.num_tp.item())
        fp = float(self.n_fp.item())
        fn = float(self.n_fn.item())
        gt = float(self.gt_points.item())

        l2_val = float(self.compute().item())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom_acc = tp + fp + fn
        accuracy = tp / denom_acc if denom_acc > 0 else 0.0

        out: dict[str, float] = {
            f"{name_prefix}l2": l2_val,
            f"{name_prefix}accuracy": accuracy,
            f"{name_prefix}precision": precision,
            f"{name_prefix}recall": recall,
        }
        for i, threshold in enumerate(self.pck_thresholds):
            hits = float(self.pck_hits[i].item())
            out[f"{name_prefix}pcks-{threshold}"] = (
                hits / gt if gt > 0 else 0.0
            )
        return out


class CameraEvaluator:
    """Picklable worker callable for parallel camera evaluation."""

    def __init__(
        self,
        pred2cam: Callable[[np.ndarray, str], Any],
        threshold: float = 5.0,
        img_size: tuple[int, int] = (960, 540),
        sampling_factor: float = 0.9,
        normalized_annots: bool = True,
    ) -> None:
        self.pred2cam = pred2cam
        self.threshold = threshold
        self.img_size = img_size
        self.sampling_factor = sampling_factor
        self.normalized_annots = normalized_annots

    def __call__(
        self, item: tuple[np.ndarray, dict[str, Any], str]
    ) -> (
        tuple[float, np.ndarray, dict[Any, np.ndarray], dict[Any, list[float]]]
        | None
    ):
        pred, annot, name = item
        cam = self.pred2cam(pred, name)
        if cam is None:
            return None

        if self.normalized_annots:
            annot = scale_points(annot, self.img_size[0], self.img_size[1])
        img_prediction = get_polylines(
            cam,
            self.img_size[0],
            self.img_size[1],
            sampling_factor=self.sampling_factor,
        )
        confusion1, per_class_conf1, reproj_errors1 = (
            evaluate_camera_prediction(img_prediction, annot, self.threshold)
        )
        confusion2, per_class_conf2, reproj_errors2 = (
            evaluate_camera_prediction(
                img_prediction, mirror_labels(annot), self.threshold
            )
        )

        acc1 = (
            float(confusion1[0, 0] / confusion1.sum())
            if confusion1.sum() > 0
            else 0.0
        )
        acc2 = (
            float(confusion2[0, 0] / confusion2.sum())
            if confusion2.sum() > 0
            else 0.0
        )

        if acc1 > acc2:
            return acc1, confusion1, per_class_conf1, reproj_errors1
        return acc2, confusion2, per_class_conf2, reproj_errors2


class EvalAIMetric(Metric):
    """TorchMetrics port of Sportlight's EvalAImetric (CR * accuracy)."""

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(
        self,
        pred2cam: Callable[[np.ndarray, str], Any],
        threshold: float = 5.0,
        img_size: tuple[int, int] = (960, 540),
        max_workers: int = 16,
        sampling_factor: float = 0.9,
        normalized_annots: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("dist_sync_on_step", False)
        super().__init__(**kwargs)
        self.pred2cam = pred2cam
        self.threshold = threshold
        self.img_size = img_size
        self.max_workers = max_workers
        self.evaluator = CameraEvaluator(
            pred2cam=pred2cam,
            threshold=threshold,
            img_size=img_size,
            sampling_factor=sampling_factor,
            normalized_annots=normalized_annots,
        )
        self._executor: cf.ProcessPoolExecutor | None = None

        self.add_state(
            "total_frames",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "missed_frames",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "tp",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_precision",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_recall",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "accuracy_sum",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_accuracy",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "l2_proj_sum",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "n_l2_proj",
            default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )
        self.per_class_confusion: dict[Any, np.ndarray] = defaultdict(
            lambda: np.zeros((2, 2), dtype=np.float64)
        )

    def _get_executor(self) -> cf.ProcessPoolExecutor | None:
        if self.max_workers <= 1:
            return None
        if self._executor is None:
            self._executor = cf.ProcessPoolExecutor(
                max_workers=self.max_workers
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __del__(self) -> None:
        with contextlib.suppress(RuntimeError, OSError):
            self.close()

    def reset(self) -> None:
        super().reset()
        self.per_class_confusion = defaultdict(
            lambda: np.zeros((2, 2), dtype=np.float64)
        )

    def update(
        self,
        preds: torch.Tensor,
        raw_annots: list[dict[str, Any]],
        img_names: list[str],
    ) -> None:
        """Update camera evaluation metric state with a batch.

        Args:
            preds (torch.Tensor): Model predictions batch tensor.
            raw_annots (list[dict[str, Any]]): Raw annotation dicts per frame.
            img_names (list[str]): Frame identifiers matching ``preds``.
        """
        preds_np = preds.detach().cpu().numpy()
        batch_size = preds_np.shape[0]
        self.total_frames += batch_size

        tasks = [
            (preds_np[i], raw_annots[i], img_names[i])
            for i in range(batch_size)
        ]
        executor = self._get_executor()
        results = (
            list(executor.map(self.evaluator, tasks))
            if executor is not None
            else [self.evaluator(t) for t in tasks]
        )

        for res in results:
            if res is None:
                self.missed_frames += 1
                continue

            accuracy, confusion, per_class_conf, reproj_errors = res
            self.accuracy_sum += float(accuracy)
            self.n_accuracy += 1

            self.tp += float(confusion[0, 0])
            self.n_precision += float(confusion[0, :].sum())
            self.n_recall += float(confusion[0, 0] + confusion[1, 0])

            for line_class, confusion_mat in per_class_conf.items():
                self.per_class_confusion[line_class] += confusion_mat

            for errors in reproj_errors.values():
                self.n_l2_proj += len(errors)
                self.l2_proj_sum += float(sum(errors))

    def _completeness(self) -> float:
        total = float(self.total_frames.item())
        if total <= 0:
            return 0.0
        missed = float(self.missed_frames.item())
        return (total - missed) / total

    def _accuracy(self) -> float:
        n_acc = int(self.n_accuracy.item())
        return float(self.accuracy_sum.item()) / n_acc if n_acc > 0 else 0.0

    def compute(self) -> torch.Tensor:
        score = self._completeness() * self._accuracy()
        return torch.tensor(
            score, device=self.total_frames.device, dtype=torch.float32
        )

    def compute_summary(
        self, prefix: str = "", log_stats: bool = False
    ) -> dict[str, float]:
        """Compute summary dictionary for camera calibration metrics.

        Args:
            prefix (str): Optional prefix prepended to metric keys.
            log_stats (bool): Whether to print ``pred2cam.stat`` if present.

        Returns:
            dict[str, float]: Reproj error, completeness, acc, prec, recall.
        """
        name_prefix = f"{prefix}_" if prefix else ""
        completeness = self._completeness()
        accuracy = self._accuracy()
        n_prec = float(self.n_precision.item())
        n_rec = float(self.n_recall.item())
        n_proj = int(self.n_l2_proj.item())

        precision = float(self.tp.item()) / n_prec if n_prec > 0 else 0.0
        recall = float(self.tp.item()) / n_rec if n_rec > 0 else 0.0
        l2_reproj = (
            float(self.l2_proj_sum.item()) / n_proj
            if n_proj > 0
            else float("inf")
        )

        if log_stats and hasattr(self.pred2cam, "stat"):
            print(self.pred2cam.stat)

        return {
            f"{name_prefix}l2_reprojection": l2_reproj,
            f"{name_prefix}completeness": completeness,
            f"{name_prefix}eval_precision": precision,
            f"{name_prefix}eval_recall": recall,
            f"{name_prefix}eval_accuracy": accuracy,
            f"{name_prefix}evalai": completeness * accuracy,
        }
