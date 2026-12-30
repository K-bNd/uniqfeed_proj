from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch

from datamodules.soccerpitch import SOCCERNET_MEAN, SOCCERNET_STD


def unnormalize_image(
    image: torch.Tensor,
    mean: list[float] = SOCCERNET_MEAN,
    std: list[float] = SOCCERNET_STD,
) -> np.ndarray:
    """Unnormalize (3, H, W) tensor to (H, W, 3) float image in [0, 1]."""
    m = torch.tensor(mean, device=image.device, dtype=image.dtype).view(
        3, 1, 1
    )
    s = torch.tensor(std, device=image.device, dtype=image.dtype).view(
        3, 1, 1
    )
    img = (image.detach() * s + m).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).cpu().numpy()


def plot_prediction_overlays(
    images: torch.Tensor,
    probs: torch.Tensor,
    points: torch.Tensor,
    mask: torch.Tensor,
    conf_threshold: float = 0.1,
    frame_ids: list[str] | None = None,
    max_samples: int = 4,
) -> plt.Figure:
    """Plot GT points vs predicted peaks on up to ``max_samples`` images.

    Args:
        images: ``(B, 3, H, W)`` normalized image tensor.
        probs: ``(B, C, H_hm, W_hm)`` foreground channel probabilities.
        points: ``(B, C, P, 2)`` normalized GT coordinates.
        mask: ``(B, C, P)`` boolean validity mask.
        conf_threshold: Minimum peak probability to draw a prediction.
        frame_ids: Optional list of frame IDs for subplot titles.
        max_samples: Maximum number of frames to include.
    """
    n = min(max_samples, images.shape[0])
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    img_h, img_w = images.shape[-2:]
    hm_h, hm_w = probs.shape[-2:]
    conf_all, idx_all = probs.flatten(2).max(dim=-1)
    pred_x = ((idx_all % hm_w).float() / hm_w) * img_w
    pred_y = ((idx_all // hm_w).float() / hm_h) * img_h

    for b in range(n):
        ax = axes_flat[b]
        ax.imshow(unnormalize_image(images[b]))

        # Draw all valid GT points
        gt_mask_b = mask[b]
        if gt_mask_b.any():
            gt_pts = points[b][gt_mask_b].detach().cpu().numpy()
            ax.scatter(
                gt_pts[:, 0] * img_w,
                gt_pts[:, 1] * img_h,
                s=22,
                c="lime",
                marker="o",
                edgecolors="black",
                linewidths=0.4,
                label="GT",
                zorder=3,
            )

        # Draw predicted peaks above conf_threshold and error lines
        dists: list[float] = []
        drawn_pred = False
        for c in range(probs.shape[1]):
            conf = float(conf_all[b, c].item())
            if conf <= conf_threshold:
                continue
            px = float(pred_x[b, c].item())
            py = float(pred_y[b, c].item())
            ax.scatter(
                [px],
                [py],
                s=40,
                c="red",
                marker="x",
                linewidths=1.5,
                label="Pred" if not drawn_pred else None,
                zorder=4,
            )
            drawn_pred = True

            if gt_mask_b[c].any():
                c_gt = points[b, c][gt_mask_b[c]].detach().cpu().numpy()
                gx = c_gt[:, 0] * img_w
                gy = c_gt[:, 1] * img_h
                d = np.hypot(gx - px, gy - py)
                j = int(np.argmin(d))
                dists.append(float(d[j]))
                ax.plot(
                    [px, gx[j]],
                    [py, gy[j]],
                    color="yellow",
                    linewidth=1.0,
                    alpha=0.85,
                    zorder=2,
                )

        title = frame_ids[b] if frame_ids else f"Sample {b}"
        if dists:
            mean_l2 = float(np.mean(dists))
            pck5 = 100.0 * sum(d < 5.0 for d in dists) / len(dists)
            title += f" | L2: {mean_l2:.1f}px | PCK@5: {pck5:.0f}%"
        else:
            title += " | no preds > thr"
        ax.set_title(title, fontsize=10)
        ax.axis("off")

        if b == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.tight_layout()
    return fig
