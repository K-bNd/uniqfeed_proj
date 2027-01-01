# OpenCV Camera-Tracking & Homography Rehearsal

Hands-on sandbox to build a **self-contained classical CV toolbox** (no neural network required) before the 4-hour MP4 coding challenge and before integrating BroadTrack-style temporal smoothing into this repo.

## Test Clip

- **`practice/sample_clip_30s.mp4`** — `752` frames (`1280×720`, `25.00 fps`, `30.08 s`, `8.5 MB`, lossless stream-copy of the first 30 s of `practice/1_720p.mkv` from `Zenit Petersburg - Bayer Leverkusen`). Verified readable with `cv2.VideoCapture`. Features a clean continuous broadcast camera pan — ideal for testing optical flow, homography chaining, drift, and temporal smoothing.
- Keep `practice/1_720p.mkv` around as a stress test later for hard cuts, replays, close-ups, and long-horizon drift across a full 45-minute half.

## Final Goal

Given a single `.mp4` video as input, produce:
1. An output `.mp4` with a **virtual quadrilateral / "ad strip"** anchored on the pitch plane at frame 0 (or re-anchored after a scene cut) and tracked frame-to-frame with minimal drift and jitter.
2. A **per-frame HUD** showing: frame index, tracking status (`TRACKING` / `CUT` / `LOST`), inlier count & ratio, reprojection error (px), and processing time (ms/frame).
3. A **summary metrics printout** comparing baseline (raw frame-to-frame) vs. improved (outlier-rejected + filtered):
   - Success / completeness rate (% of frames tracked)
   - Median & p95 forward-backward flow error (px)
   - Median & p95 homography inlier ratio
   - Corner jitter (mean magnitude of frame-to-frame **second derivative** `||p_{t+1} - 2p_t + p_{t-1}||` of the projected quad corners — pure jitter ignores smooth panning!)
   - Avg & p99 latency (ms/frame)

## Step-by-Step Roadmap (Build It Yourself)

### Phase 1 — Video I/O & Sanity Check
- [ ] Read `practice/sample_clip_30s.mp4` with `cv2.VideoCapture` and write an annotated output with `cv2.VideoWriter`.
- [ ] Verify frame count, resolution, fps, and clean resource release (`cap.release()`, `writer.release()`).
- [ ] Add a minimal HUD overlay helper (`cv2.putText`) and per-frame timing (`time.perf_counter()`).

### Phase 2 — Feature Extraction & Masking
- [ ] Detect corners/features on frame `t-1` with `cv2.goodFeaturesToTrack` (Shi-Tomasi) — optionally compare against `cv2.ORB_create` / `cv2.SIFT_create`.
- [ ] Build a **static background / pitch mask** in HSV space (`cv2.cvtColor(..., cv2.COLOR_BGR2HSV)` + `cv2.inRange` + morphology) so features land on the pitch/lines instead of players, crowds, or scorebugs.
- [ ] Handle **re-seeding**: detect when active feature count drops below a threshold (or spread collapses into one corner) and replenish features inside the masked area.

### Phase 3 — Optical Flow & Forward-Backward Check
- [ ] Track features `t-1 → t` with pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`).
- [ ] Add a **forward-backward consistency check**: track `t → t-1` back and reject any point with `||p_{t-1} - p_{fb}|| > τ` (e.g. `1.0–1.5 px`).
- [ ] Notice the gotcha: LK flow works on **grayscale** (`cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`), and you need to tune `winSize`, `maxLevel`, and `criteria` for fast pans / motion blur.

### Phase 4 — Robust Frame-to-Frame Homography
- [ ] Estimate `H_{t-1 → t}` with `cv2.findHomography(..., cv2.RANSAC)` — then compare against `cv2.USAC_MAGSAC`.
- [ ] Filter points using the returned `inlier_mask` and track **inlier count** and **inlier ratio** per frame.
- [ ] Check for **degenerate homographies** (e.g. huge determinant swing, inverted/non-convex warped quad, tiny warped area, or extreme perspective tilt).
- [ ] Chain cumulative homography `H_{0 → t} = H_{t-1 → t} @ H_{0 → t-1}` and observe **drift** over time.

### Phase 5 — Scene-Cut Detection & Reinitialization
- [ ] Detect hard cuts using HSV histogram correlation/distance (`cv2.calcHist` + `cv2.compareHist`) **and/or** tracking failure signals (inlier ratio collapse, median residual spike).
- [ ] Reset the tracker, cumulative homography, and any temporal filter cleanly on a cut.
- [ ] Log which frame indices triggered cuts and verify visually on the output video.

### Phase 6 — Temporal Smoothing & Drift Reduction
- [ ] Smooth either the **projected quad corners** or the **homography / camera parameters** using:
  - A **One-Euro filter** (low jitter when stationary, low lag during fast pans) — tiny, ~25 lines of math.
  - A **constant-velocity Kalman filter** (`cv2.KalmanFilter` or NumPy) for short occlusion/blur bridging.
- [ ] Compare **raw vs. smoothed** corner jitter and visual lag on a side-by-side clip.
- [ ] *BroadTrack connection:* once comfortable here, think about replacing cumulative `H_{0→t}` with a **reference keyframe anchor** or our `KeypointCameraSolver` (`utils/solver.py`) + a fixed-position tripod constraint (4 DoF: `pan, tilt, roll, f`).

### Phase 7 — Debrief-Ready Write-Up
- [ ] Write a short summary of:
  - What broke on this clip and why (blur, players, cuts, low texture, drift).
  - Exact parameter choices & trade-offs (speed vs. stability vs. lag).
  - Before/after metrics table (baseline vs. FB-check + MAGSAC + smoothing).
  - What you would do next with more time (e.g. keypoint anchor / BroadTrack tripod model / player detector mask).

## Classical Pre-Deep-Learning Foundations (Books & Papers)

- **Hartley & Zisserman — *Multiple View Geometry in Computer Vision*** (2nd ed., Cambridge University Press): The standard reference for planar homographies, DLT, Algorithm 8.2 (recovering `K` from a planar homography — the exact method cited in `utils/camera.py`), RANSAC, and non-linear refinement.
- **Richard Szeliski — *Computer Vision: Algorithms and Applications*** (2nd ed., free PDF at <https://szeliski.org/Book/>): Especially Ch. 4 (edges/lines), Ch. 7 (features & matching), Ch. 8 (image alignment, homographies, RANSAC), and Ch. 9 (optical flow). Best practical intuition for classical video pipelines.
- **Bouguet (2000) — *Pyramidal Implementation of the Lucas Kanade Feature Tracker***: Short, concrete derivation of the exact algorithm behind `cv2.calcOpticalFlowPyrLK`.
- **Fischler & Bolles (1981) — *Random Sample Consensus (RANSAC)***: The original paper behind outlier-robust geometric fitting (and why inlier threshold + iteration count matter).
- **Farin, Krabbe, de With & Effelsberg (2003) — *Robust Camera Calibration for Sport Videos Using Court Models*** (SPIE/VCIP): Classic pre-DL blueprint for sports broadcast calibration — color-based court/pitch segmentation, Hough/line extraction, combinatorial line-to-model matching, and camera tracking across frames.
- **Homayounfar, Fidler & Urtasun (CVPR 2017) — *Sports Field Localization via Deep Structured Models***: Great bridge paper explaining why classical vanishing-point / Hough pipelines struggled with blur/occlusion and how geometric energy minimization pairs with learned cues.

## Key Documentation & Reading List

- **OpenCV Optical Flow (Lucas-Kanade):** <https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html>
- **OpenCV `findHomography` & `USAC_MAGSAC`:** <https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html>
- **OpenCV `goodFeaturesToTrack`:** <https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html>
- **OpenCV HSV Color Space & Histograms:** <https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html>
- **OpenCV `KalmanFilter`:** <https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html>
- **One-Euro Filter (Casiez et al., CHI 2012):** <https://gery.casiez.net/1euro/>
- **BroadTrack (Magera et al., WACV 2025):** <https://arxiv.org/abs/2412.01721>
- **Sequential Bayesian Homography / Kalman (Claasen & de Villiers, 2023):** <https://arxiv.org/abs/2311.10361>
