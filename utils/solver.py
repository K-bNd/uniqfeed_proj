"""Camera calibration solvers mapping 57 pitch keypoints to 3D poses.

Provides two ``pred2cam`` strategies compatible with ``EvalAIMetric``:
- ``method="homography"``: Planar ``Z = 0`` RANSAC homography followed by
  centered-principal-point, square-pixel ``cv2.calibrateCamera`` refinement.
- ``method="pnp"``: Same planar initialization followed by
  ``cv2.solvePnPRefineLM`` over all inlier planar points plus elevated 3D goal
  crossbar corners.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from datamodules.keypoints import MIDPOINT_PAIRS, NUM_SPORTLIGHT_KEYPOINTS
from datamodules.soccerpitch import SoccerPitch
from utils.camera import Camera

# Elevated goal crossbar corners (Z != 0) excluded from planar homography.
_NON_PLANAR_INDICES = {22, 23, 26, 27}
# View-dependent circle extreme points (51..54) excluded from planar init.
_CIRCLE_EXTREME_INDICES = {51, 52, 53, 54}
# Derived 2D midpoints and circle/arc anchors (36..56) for optional ablation.
_DERIVED_INDICES = set(range(36, NUM_SPORTLIGHT_KEYPOINTS))

# Single-parameter pinhole calibration flags: fixed centered principal point,
# square pixels, zero skew, and zero lens distortion.
_PLANAR_CALIB_FLAGS = (
    cv2.CALIB_USE_INTRINSIC_GUESS
    | cv2.CALIB_FIX_PRINCIPAL_POINT
    | cv2.CALIB_FIX_ASPECT_RATIO
    | cv2.CALIB_ZERO_TANGENT_DIST
    | cv2.CALIB_FIX_K1
    | cv2.CALIB_FIX_K2
    | cv2.CALIB_FIX_K3
    | cv2.CALIB_FIX_K4
    | cv2.CALIB_FIX_K5
    | cv2.CALIB_FIX_K6
)


def get_sportlight57_world_points(
    pitch: SoccerPitch | None = None,
) -> np.ndarray:
    """Return 3D world coordinates ``(57, 3)`` matching ``keypoints.py``.

    Args:
        pitch (SoccerPitch | None): Optional pitch model (defaults to standard
            105m x 68m FIFA pitch).

    Returns:
        np.ndarray: Float64 array of shape ``(57, 3)`` in meters.
    """
    p = pitch or SoccerPitch()
    d = p.point_dict
    r = SoccerPitch.CENTER_CIRCLE_RADIUS
    world = np.zeros((NUM_SPORTLIGHT_KEYPOINTS, 3), dtype=np.float64)

    # 0..29: 30 line-line intersections
    keys_0_29 = (
        "TL_PITCH_CORNER",
        "BL_PITCH_CORNER",
        "TR_PITCH_CORNER",
        "BR_PITCH_CORNER",
        "T_TOUCH_AND_HALFWAY_LINES_INTERSECTION",
        "B_TOUCH_AND_HALFWAY_LINES_INTERSECTION",
        "L_PENALTY_AREA_TL_CORNER",
        "L_PENALTY_AREA_TR_CORNER",
        "L_PENALTY_AREA_BL_CORNER",
        "L_PENALTY_AREA_BR_CORNER",
        "R_PENALTY_AREA_TR_CORNER",
        "R_PENALTY_AREA_TL_CORNER",
        "R_PENALTY_AREA_BR_CORNER",
        "R_PENALTY_AREA_BL_CORNER",
        "L_GOAL_AREA_TL_CORNER",
        "L_GOAL_AREA_TR_CORNER",
        "L_GOAL_AREA_BL_CORNER",
        "L_GOAL_AREA_BR_CORNER",
        "R_GOAL_AREA_TR_CORNER",
        "R_GOAL_AREA_TL_CORNER",
        "R_GOAL_AREA_BR_CORNER",
        "R_GOAL_AREA_BL_CORNER",
        "L_GOAL_TL_POST",
        "L_GOAL_TR_POST",
        "L_GOAL_BL_POST",
        "L_GOAL_BR_POST",
        "R_GOAL_TL_POST",
        "R_GOAL_TR_POST",
        "R_GOAL_BL_POST",
        "R_GOAL_BR_POST",
    )
    for idx, key in enumerate(keys_0_29):
        world[idx] = d[key]

    # 30..35: 6 line-circle intersections
    keys_30_35 = (
        "T_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION",
        "B_HALFWAY_LINE_AND_CENTER_CIRCLE_INTERSECTION",
        "TL_16M_LINE_AND_PENALTY_ARC_INTERSECTION",
        "BL_16M_LINE_AND_PENALTY_ARC_INTERSECTION",
        "TR_16M_LINE_AND_PENALTY_ARC_INTERSECTION",
        "BR_16M_LINE_AND_PENALTY_ARC_INTERSECTION",
    )
    for offset, key in enumerate(keys_30_35, start=30):
        world[offset] = d[key]

    # 36..50: 15 segment midpoints
    for offset, (i1, i2) in enumerate(MIDPOINT_PAIRS, start=36):
        world[offset] = 0.5 * (world[i1] + world[i2])

    # 51..54: center circle cardinals (left, right, top, bottom)
    world[51] = np.array([-r, 0.0, 0.0])
    world[52] = np.array([r, 0.0, 0.0])
    world[53] = np.array([0.0, -r, 0.0])
    world[54] = np.array([0.0, r, 0.0])

    # 55..56: left / right penalty arc apexes
    world[55] = d["L_PENALTY_MARK"] + np.array([r, 0.0, 0.0])
    world[56] = d["R_PENALTY_MARK"] + np.array([-r, 0.0, 0.0])
    return world


def _is_plausible_camera(cam: Camera) -> bool:
    if not np.isfinite(cam.xfocal_length) or not np.isfinite(
        cam.yfocal_length
    ):
        return False
    if cam.xfocal_length < 100.0 or cam.yfocal_length < 100.0:
        return False
    if cam.xfocal_length > 20000.0 or cam.yfocal_length > 20000.0:
        return False
    return bool(np.all(np.isfinite(cam.position)))


def _mean_reproj_error(
    cam: Camera, world_pts: np.ndarray, img_pts: np.ndarray
) -> float:
    errs: list[float] = []
    for w_pt, i_pt in zip(world_pts, img_pts, strict=True):
        proj = cam.project_point(w_pt, distort=False)
        if proj[2] <= 0.0:
            return float("inf")
        errs.append(float(np.linalg.norm(proj[:2] - i_pt)))
    return float(np.mean(errs)) if errs else float("inf")


class KeypointCameraSolver:
    """Picklable ``pred2cam`` solver for 57-keypoint predictions.

    Supports both planar homography decomposition with centered-principal-point
    calibration (``method="homography"``) and planar initialization followed by
    Levenberg-Marquardt PnP refinement over all 3D correspondences including
    elevated goal crossbar corners (``method="pnp"``).
    """

    def __init__(
        self,
        method: Literal["homography", "pnp"] = "homography",
        img_size: tuple[int, int] = (960, 540),
        conf_threshold: float = 0.1,
        ransac_reproj_px: float = 5.0,
        min_inliers: int = 4,
        focal_prior_scale: float = 2.0,
        exclude_derived: bool = False,
    ) -> None:
        self.method = method
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.ransac_reproj_px = ransac_reproj_px
        self.min_inliers = min_inliers
        self.focal_prior_scale = focal_prior_scale
        self.exclude_derived = exclude_derived
        self.world_points = get_sportlight57_world_points()

    def _calibrate_planar_centered(
        self, inlier_planar: list[int], pred: np.ndarray, f_init: float
    ) -> Camera | None:
        w, h = self.img_size
        k_init = np.array(
            [[f_init, 0.0, w / 2.0], [0.0, f_init, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        obj_p = self.world_points[inlier_planar].astype(np.float32)
        obj_p = obj_p.reshape(1, -1, 3)
        img_p = pred[inlier_planar, :2].astype(np.float32).reshape(1, -1, 2)
        try:
            _ret, k_mat, _dist, rvecs, tvecs = cv2.calibrateCamera(
                obj_p, img_p, (w, h), k_init, None, flags=_PLANAR_CALIB_FLAGS
            )
        except cv2.error:
            return None

        f_est = float(k_mat[0, 0])
        if not np.isfinite(f_est) or not (100.0 <= f_est <= 20000.0):
            return None

        rot, _ = cv2.Rodrigues(rvecs[0])
        tvec = tvecs[0].ravel()
        cam = Camera(w, h)
        cam.xfocal_length = f_est
        cam.yfocal_length = float(k_mat[1, 1])
        cam.principal_point = (w / 2.0, h / 2.0)
        cam.calibration = np.array(
            [
                [cam.xfocal_length, 0.0, w / 2.0],
                [0.0, cam.yfocal_length, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cam.rotation = rot
        cam.position = -rot.T @ tvec
        return cam if _is_plausible_camera(cam) else None

    def _solve_planar(
        self, planar_idx: list[int], pred: np.ndarray
    ) -> tuple[Camera | None, list[int]]:
        if len(planar_idx) < self.min_inliers:
            return None, []
        obj_xy = self.world_points[planar_idx, :2].astype(np.float64)
        img_xy = pred[planar_idx, :2].astype(np.float64)
        h_mat, inliers = cv2.findHomography(
            obj_xy,
            img_xy,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_px,
        )
        if h_mat is None or inliers is None:
            return None, []
        if int(inliers.sum()) < self.min_inliers:
            return None, []

        inlier_planar = [
            idx
            for idx, ok in zip(
                planar_idx, inliers.ravel().astype(bool), strict=True
            )
            if ok
        ]
        cam_hz = Camera(self.img_size[0], self.img_size[1])
        hz_ok = cam_hz.from_homography(h_mat) and _is_plausible_camera(cam_hz)
        f_init = (
            float(0.5 * (cam_hz.xfocal_length + cam_hz.yfocal_length))
            if hz_ok
            else self.focal_prior_scale * float(self.img_size[0])
        )
        # Re-solve (f, R, t) with a fixed centered principal point so pose
        # stays consistent with K instead of discarding H&Z (cx, cy) shifts.
        cam = self._calibrate_planar_centered(inlier_planar, pred, f_init)
        if cam is None:
            if not hz_ok:
                return None, []
            cam = cam_hz
        return cam, inlier_planar

    def __call__(self, pred: np.ndarray, _name: str = "") -> dict | None:
        """Estimate SoccerNet camera parameters from ``(57, 3)`` predictions.

        Args:
            pred (np.ndarray): Array of shape ``(57, 3)`` containing
                ``(x_px, y_px, conf)`` in ``self.img_size`` pixel coordinates.
            _name (str): Unused frame identifier for ``EvalAIMetric``.

        Returns:
            dict | None: SoccerNet camera parameter dictionary, or None.
        """
        valid_idx = [
            i
            for i in range(min(len(pred), NUM_SPORTLIGHT_KEYPOINTS))
            if float(pred[i, 2]) > self.conf_threshold
            and np.all(np.isfinite(pred[i, :2]))
            and (not self.exclude_derived or i not in _DERIVED_INDICES)
        ]
        planar_idx = [
            i
            for i in valid_idx
            if i not in _NON_PLANAR_INDICES
            and i not in _CIRCLE_EXTREME_INDICES
        ]
        cam, inlier_planar = self._solve_planar(planar_idx, pred)
        if cam is None:
            return None

        if self.method == "homography":
            return cam.to_json_parameters()

        # Refine directly with LM from the RANSAC-inlier planar pose over all
        # inlier planar points plus elevated 3D goal crossbar corners.
        pnp_idx = inlier_planar + [
            i for i in valid_idx if i in _NON_PLANAR_INDICES
        ]
        if len(pnp_idx) < 4:
            return cam.to_json_parameters()

        world_pnp = self.world_points[pnp_idx].astype(np.float64)
        img_pnp = pred[pnp_idx, :2].astype(np.float64)
        base_err = _mean_reproj_error(cam, world_pnp, img_pnp)

        rvec0, _ = cv2.Rodrigues(cam.rotation)
        tvec0 = (-cam.rotation @ cam.position).reshape(3, 1)
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                world_pnp,
                img_pnp,
                cam.calibration,
                None,
                rvec0,
                tvec0,
                (
                    cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
                    200,
                    1e-5,
                ),
            )
        except cv2.error:
            return cam.to_json_parameters()

        rot, _ = cv2.Rodrigues(rvec)
        refined = Camera(self.img_size[0], self.img_size[1])
        refined.calibration = cam.calibration.copy()
        refined.xfocal_length = cam.xfocal_length
        refined.yfocal_length = cam.yfocal_length
        refined.principal_point = cam.principal_point
        refined.rotation = rot
        refined.position = -rot.T @ tvec.ravel()

        if _is_plausible_camera(refined):
            ref_err = _mean_reproj_error(refined, world_pnp, img_pnp)
            if ref_err <= base_err:
                cam = refined

        return cam.to_json_parameters()
