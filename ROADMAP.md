# Project Roadmap — SoccerNet Camera Calibration & Tracking

Goal: Build a clean, reusable, real-time camera calibration and temporal tracking pipeline targeting live sports broadcast scenarios (virtual advertising / camera tracking), with reproducible benchmarks and deployment tooling.

## 1. Completed Foundation
- [x] SoccerNet `SN-Calibration-2023` data pipeline (`960×540`, zip extraction, ignored-class filtering)
- [x] Two target modes: `soccernet26` (raw line points) and `sportlight57` (57 geometric keypoints)
- [x] Task-appropriate augmentations: annotation-safe photometric/JPEG/blur/noise + affine & `HFLIP_CLASSES` flips
- [x] Config-driven `TimmHeatmap` with pyramid validation (`validate_timm_backbone`)
- [x] Training recipe: `bf16-mixed` AMP, `torch.compile`, EMA, differential LRs, cosine schedule, `pos_weight`, WandB logging, ERF analysis, HF Hub upload + model cards (`pipeline_tag: keypoint-detection`)
- [x] Baseline run #1: `hrnet_w48` / `soccernet26` / `background=true` (softmax) / stride-4 → `val/pcks-5.0 ≈ 0.65`, `val/pcks-2.0 ≈ 0.24`
- [x] Run #2: `hrnet_w48` / `soccernet26` / `background=false` (sigmoid) / stride-4 → diagnosed softmax overlap conflict, jumped to `val/pcks-5.0 ≈ 0.85`, `val/pcks-2.0 ≈ 0.42`
- [x] `KeypointCameraSolver` (`homography` + `pnp`/LM) — fixed discarded H&Z principal-point shift; 100-frame GT `EvalAIMetric` jumped from `0.114 / 0.259` → `0.601 / 0.597` (`2.25 / 2.71 ms/f`)
- [x] Wired live `EvalAIMetric` into `val`/`test` (for `sportlight57`) and HF model card uploads
- [x] VRAM-safe stride-2 stem-skip decoder (`480×270` heatmaps, pyramid fused at stride-4 before 2× upsample + stem skip)
- [x] Switched `ModelCheckpoint` & `EarlyStopping` to `val/pcks-2.0` (`mode="max"`)
- [x] Streaming video harness (`infer_video.py`) with FPS / p99 / 1%-low HUD + single-half `SoccerNet/SoccerNet_raw_HQ` (`videos-720p`) download
- [x] ONNX + TensorRT benchmarking script (`export_benchmark.py`)
- [x] Google-style docstrings + Ruff (`E501`, `D`) enforced repo-wide

## 2. Current Focus — `sportlight57` Stride-2 Baseline
- [ ] Finish `hrnet_w48.ms_in1k` / `sportlight57` / `output_stride: 2` / `background: false` training run
- [ ] Upload best checkpoint & model card (with `EvalAIMetric` + ERF) to Hugging Face Hub
- [ ] Run post-training `conf_threshold` sweep on `valid` split

## 3. Video Analysis & BroadTrack-Style Temporal Tracking
- [ ] Run trained `sportlight57` model on a `videos-720p` half from `SoccerNet/SoccerNet_raw_HQ`
- [ ] Log and categorize real broadcast failure modes (motion blur, tight zooms, occlusions, cuts, replays, jitter)
- [ ] Implement `BroadTrackFilter` wrapper around `KeypointCameraSolver`:
  - [ ] Fixed-position tripod constraint (4 DoF: `pan, tilt, roll, focal_length`)
  - [ ] Sparse Lucas-Kanade optical flow frame-to-frame prediction / warm-start
  - [ ] RANSAC / reprojection outlier gating (reject moving players)
  - [ ] Online confidence score + scene-cut detection & automatic reinitialization
- [ ] Render side-by-side demo clip: **raw frame-by-frame vs. smoothed** pitch lines + virtual ad strip overlay

## 4. Architecture, Loss & Latency Ablations
- [ ] Compare `hrnet_w48` against a faster/modern backbone (`fastvit_*` or `convnext_tiny.dinov3_lvd1689m`) on `sportlight57`
- [ ] Plot `EvalAI` accuracy vs. latency (ms/frame) trade-off curve
- [ ] Optional: `background: true` (softmax) vs. `false` (sigmoid) A/B on `sportlight57`
- [ ] Optional: Adaptive Wing Loss (AWL) fine-tuning stage (Sportlight §4.2.1)
- [ ] Optional: Point + line fusion (using `sportlight57` + `soccernet26` checkpoints first; dual-head shared backbone later)

## 5. Real-Time Deployment (ONNX / TensorRT / C++)
- [ ] Export best `sportlight57` model to ONNX and FP16 TensorRT `.engine` via `export_benchmark.py`
- [ ] Record GPU latency benchmarks (avg, p99, 1% lows, VRAM)
- [ ] Build a minimal C++ inference demo (OpenCV + TensorRT C++ API + ported `KeypointCameraSolver`)

## 6. Engineering Polish (Tests & CI)
- [ ] Add `pytest` unit tests:
  - [ ] Synthetic 3D→2D projection + known camera recovery test for `KeypointCameraSolver`
  - [ ] `KeypointL2Metric` sanity checks
  - [ ] `TimmHeatmap` shape tests (stride-2 stem skip, stride-4 fallback)
  - [ ] `HFLIP_CLASSES` symmetry / involution check
- [ ] Add lightweight GitHub Actions CI running `ruff check` and `pytest`

## 7. Optional Stretch — `sn-gamestate` / TrackLab
- [ ] Wrap calibrated model + `BroadTrackFilter` as a custom TrackLab module and evaluate `GS-HOTA`
