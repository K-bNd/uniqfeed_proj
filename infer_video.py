from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from configs import CalibrationTrainConfig
from datamodules.soccerpitch import (
    IGNORED_CLASSES,
    SOCCERNET_MEAN,
    SOCCERNET_STD,
)
from utils.heatmaps import extract_peaks, logits_to_probs
from utils.runtime import (
    build_model,
    load_checkpoint_into_model,
    load_config,
    resolve_amp_dtype,
)


def _iter_video_frames(
    video_path: Path,
) -> tuple[Iterator[tuple[np.ndarray, str, dict | None]], float]:
    """Stream BGR frames from a video file (e.g. full-game .mp4/.mkv)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    def _gen() -> Iterator[tuple[np.ndarray, str, dict | None]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, f"frame_{idx:06d}", None
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def _resolve_match_frames(
    match_dir: Path, match_query: str | None
) -> tuple[str, list[Path]]:
    """Select one match from per_match_info.json sorted chronologically."""
    info_path = match_dir / "per_match_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}")
    per_match: dict[str, dict[str, dict]] = json.loads(info_path.read_text())

    if match_query:
        matches = [k for k in per_match if match_query.lower() in k.lower()]
        if not matches:
            raise ValueError(f"No match matching '{match_query}'")
        key = max(matches, key=lambda k: len(per_match[k]))
    else:
        key = max(per_match, key=lambda k: len(per_match[k]))

    entries = sorted(
        per_match[key].items(),
        key=lambda kv: (
            kv[1].get("half", 0),
            kv[1].get("ms_time", 0),
            kv[1].get("replay_time", 0),
        ),
    )
    paths = [match_dir / fname for fname, _ in entries]
    return key, paths


def _iter_match_frames(
    match_dir: Path, match_query: str | None, fps: float = 5.0
) -> tuple[str, Iterator[tuple[np.ndarray, str, dict | None]], float]:
    """Yield BGR frames for a single match from per_match_info.json."""
    match_key, paths = _resolve_match_frames(match_dir, match_query)

    def _gen() -> Iterator[tuple[np.ndarray, str, dict | None]]:
        for p in paths:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            ann_path = p.with_suffix(".json")
            ann = (
                json.loads(ann_path.read_text()) if ann_path.exists() else None
            )
            yield frame, p.stem, ann

    return match_key, _gen(), fps


def _preprocess(
    frame_bgr: np.ndarray,
    width: int,
    height: int,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(rgb).to(device=device, non_blocking=True)
    t = t.permute(2, 0, 1).float().div_(255.0)
    return ((t - mean_t) / std_t).unsqueeze(0)


def _draw_points(
    frame: np.ndarray,
    probs: torch.Tensor,
    conf_threshold: float,
    ann: dict | None = None,
) -> int:
    """Draw predicted peaks (red X) and optional GT points (green circles).

    Args:
        frame (np.ndarray): OpenCV BGR image array modified in place.
        probs (torch.Tensor): Foreground probability maps ``(C, H, W)``.
        conf_threshold (float): Minimum peak confidence to draw.
        ann (dict | None): Optional SoccerNet annotation dict (normalized).

    Returns:
        int: Number of predicted peaks drawn.
    """
    h, w = frame.shape[:2]
    sx, sy = w - 1, h - 1

    if ann is not None:
        for name, pts in ann.items():
            if name in IGNORED_CLASSES or not pts:
                continue
            for p in pts:
                gx = round(p["x"] * sx)
                gy = round(p["y"] * sy)
                cv2.circle(frame, (gx, gy), 3, (0, 255, 0), -1, cv2.LINE_AA)

    pred_norm, conf_t = extract_peaks(probs.unsqueeze(0))
    pred_norm = pred_norm[0]
    conf_all = conf_t[0]
    n_pred = 0
    for c in range(probs.shape[0]):
        if float(conf_all[c].item()) <= conf_threshold:
            continue
        px = round(float(pred_norm[c, 0].item()) * sx)
        py = round(float(pred_norm[c, 1].item()) * sy)
        cv2.drawMarker(
            frame,
            (px, py),
            (0, 0, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        n_pred += 1
    return n_pred


def _compute_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    fps = 1000.0 / np.maximum(arr, 1e-6)
    return {
        "avg_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p99_ms": float(np.percentile(arr, 99)),
        "avg_fps": float(fps.mean()),
        "min_fps": float(fps.min()),
        "max_fps": float(fps.max()),
        "low1_fps": float(np.percentile(fps, 1)),
    }


def _draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    n_pred: int,
    stats: dict[str, float],
    label: str,
) -> None:
    lines = [
        f"{label} | frame {frame_idx} | preds {n_pred}",
    ]
    if stats:
        lines.extend(
            [
                (
                    f"FPS avg {stats['avg_fps']:.1f} | "
                    f"1% low {stats['low1_fps']:.1f} | "
                    f"min {stats['min_fps']:.1f} | max {stats['max_fps']:.1f}"
                ),
                (
                    f"ms  avg {stats['avg_ms']:.1f} | "
                    f"p99 {stats['p99_ms']:.1f} | "
                    f"min {stats['min_ms']:.1f} | max {stats['max_ms']:.1f}"
                ),
            ]
        )

    pad = 8
    line_h = 20
    box_h = pad * 2 + line_h * len(lines)
    box_w = min(frame.shape[1] - 20, 560)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    y = 10 + pad + 14
    for line in lines:
        cv2.putText(
            frame,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += line_h


def _load_model(args, config: CalibrationTrainConfig, device: torch.device):
    model = build_model(args.model, config, pretrained=False)
    if args.ckpt:
        load_checkpoint_into_model(model, args.ckpt)
    model.to(device).eval()
    return model


def _download_hf_video(
    repo_id: str,
    filename: str,
    revision: str = "videos-720p",
    cache_dir: str | None = None,
) -> Path:
    """Download a single video file from a gated Hugging Face dataset repo.

    Args:
        repo_id (str): Hugging Face dataset repo identifier.
        filename (str): Path to the video file inside the repo branch.
        revision (str): Dataset branch/revision (e.g. ``"videos-720p"``).
        cache_dir (str | None): Optional local cache directory override.

    Returns:
        Path: Local path to the downloaded video file.
    """
    from huggingface_hub import hf_hub_download

    print(
        f"Downloading {filename} from {repo_id}@{revision}...",
        flush=True,
    )
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=revision,
        cache_dir=cache_dir,
    )
    return Path(local_path)


def _list_hf_videos(
    repo_id: str, revision: str = "videos-720p", limit: int = 30
) -> None:
    """Print available ``.mkv`` video paths in a Hugging Face dataset branch.

    Args:
        repo_id (str): Hugging Face dataset repo identifier.
        revision (str): Dataset branch/revision to inspect.
        limit (int): Maximum number of matching file paths to print.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    files = api.list_repo_files(
        repo_id=repo_id, repo_type="dataset", revision=revision
    )
    mkvs = [f for f in files if f.endswith(".mkv")]
    for f in mkvs[:limit]:
        print(f)
    if len(mkvs) > limit:
        print(f"... ({len(mkvs) - limit} more .mkv files)")


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    """Stream frames from a match or video and benchmark inference."""
    parser = ArgumentParser(
        description="Streaming video inference & benchmark harness."
    )
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument(
        "--hf_repo",
        type=str,
        default="SoccerNet/SoccerNet_raw_HQ",
        help="Gated HF dataset repo ID for NDA SoccerNet videos.",
    )
    parser.add_argument(
        "--hf_file",
        type=str,
        default=None,
        help="Single video file path in --hf_repo (e.g. .../1_720p.mkv).",
    )
    parser.add_argument(
        "--hf_revision",
        type=str,
        default="videos-720p",
        help="HF dataset branch to download from (default: videos-720p).",
    )
    parser.add_argument("--hf_cache_dir", type=str, default=None)
    parser.add_argument("--list_hf_files", action="store_true")
    parser.add_argument(
        "--match_dir",
        type=str,
        default="SoccerNet/SN-Calibration-2023/test",
    )
    parser.add_argument("--match", type=str, default=None)
    parser.add_argument("--list_matches", action="store_true")
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--output", type=str, default="inference_out.mp4")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Wrap the model with torch.compile for benchmarking.",
    )
    parser.add_argument(
        "--compile_mode",
        type=str,
        default="default",
        help="torch.compile mode (e.g. default, reduce-overhead).",
    )
    parser.add_argument("--no_hud", action="store_true")
    args = parser.parse_args()

    if args.list_hf_files:
        if not args.hf_repo:
            parser.error("--list_hf_files requires --hf_repo.")
        _list_hf_videos(args.hf_repo, revision=args.hf_revision)
        return

    if args.list_matches:
        info = json.loads(
            (Path(args.match_dir) / "per_match_info.json").read_text()
        )
        for n, k in sorted(
            ((len(v), k) for k, v in info.items()), reverse=True
        ):
            print(f"{n:4d} frames | {k}")
        return

    config = load_config(args.dataset, config_path=args.config)
    assert isinstance(config, CalibrationTrainConfig)
    if args.backbone:
        config.backbone = args.backbone
    conf_thr = (
        args.conf_threshold
        if args.conf_threshold is not None
        else config.conf_threshold
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.precision, device)

    model = _load_model(args, config, device)
    if args.compile:
        print(
            f"Compiling model with torch.compile(mode='{args.compile_mode}')",
            flush=True,
        )
        model = torch.compile(model, mode=args.compile_mode)
    mean_t = torch.tensor(SOCCERNET_MEAN, device=device).view(3, 1, 1)
    std_t = torch.tensor(SOCCERNET_STD, device=device).view(3, 1, 1)

    if args.hf_file:
        if not args.hf_repo:
            parser.error("--hf_file requires --hf_repo.")
        video_path = _download_hf_video(
            repo_id=args.hf_repo,
            filename=args.hf_file,
            revision=args.hf_revision,
            cache_dir=args.hf_cache_dir,
        )
        source_name = video_path.name
        frames, out_fps = _iter_video_frames(video_path)
    elif args.video:
        source_name = Path(args.video).name
        frames, out_fps = _iter_video_frames(Path(args.video))
    else:
        source_name, frames, out_fps = _iter_match_frames(
            Path(args.match_dir), args.match, fps=args.fps
        )
    print(f"Source: {source_name}")

    prec_label = str(amp_dtype).replace("torch.", "") if amp_dtype else "fp32"
    name = config.backbone if args.model == "timm" else args.model
    mode_tag = f"+compile:{args.compile_mode}" if args.compile else "+eager"
    hud_label = f"{name}{mode_tag} ({device.type}/{prec_label})"

    writer: cv2.VideoWriter | None = None
    latencies_ms: list[float] = []
    frame_idx = 0

    try:
        with torch.inference_mode():
            for frame_bgr, _fid, ann in frames:
                if args.max_frames and frame_idx >= args.max_frames:
                    break
                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        args.output, fourcc, out_fps, (w, h)
                    )

                _sync_if_cuda(device)
                t0 = time.perf_counter()
                inp = _preprocess(
                    frame_bgr,
                    config.image_width,
                    config.image_height,
                    device,
                    mean_t,
                    std_t,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_dtype is not None,
                ):
                    logits = model(inp)
                probs = logits_to_probs(
                    logits, config.background, config.num_keypoints
                )[0]
                _sync_if_cuda(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if frame_idx >= args.warmup:
                    latencies_ms.append(dt_ms)

                n_pred = _draw_points(frame_bgr, probs, conf_thr, ann=ann)
                if not args.no_hud:
                    _draw_hud(
                        frame_bgr,
                        frame_idx,
                        n_pred,
                        _compute_stats(latencies_ms),
                        hud_label,
                    )
                writer.write(frame_bgr)
                frame_idx += 1
    finally:
        if writer is not None:
            writer.release()

    stats = _compute_stats(latencies_ms)
    print(f"Processed {frame_idx} frames -> {args.output}")
    if stats:
        print(
            f"Benchmark ({len(latencies_ms)} timed frames, "
            f"warmup={args.warmup}):"
        )
        print(
            f"  FPS     avg={stats['avg_fps']:.2f} | "
            f"1% low={stats['low1_fps']:.2f} | "
            f"min={stats['min_fps']:.2f} | max={stats['max_fps']:.2f}"
        )
        print(
            f"  Latency avg={stats['avg_ms']:.2f}ms | "
            f"p99={stats['p99_ms']:.2f}ms | "
            f"min={stats['min_ms']:.2f}ms | max={stats['max_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
