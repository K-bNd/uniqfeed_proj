"""Camera calibration solvers mapping Sportlight 57 keypoints to 3D poses.

Provides two ``pred2cam`` strategies compatible with ``EvalAIMetric``:
- ``method="homography"``: Planar ``Z = 0`` RANSAC homography decomposition.
- ``method="pnp"``: Homography initialization followed by ``solvePnPRansac``
  and Levenberg-Marquardt refinement over all 3D correspondences (including
  elevated goal posts).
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


class Sportlight57Solver:
    """Picklable ``pred2cam`` solver for Sportlight 57-keypoint predictions.

    Supports both planar homography decomposition (``method="homography"``)
    and homography-initialized PnP + LM refinement (``method="pnp"``).
    """

    def __init__(
        self,
        method: Literal["homography", "pnp"] = "pnp",
        img_size: tuple[int, int] = (960, 540),
        conf_threshold: float = 0.1,
        ransac_reproj_px: float = 5.0,
        min_inliers: int = 4,
    ) -> None:
        self.method = method
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.ransac_reproj_px = ransac_reproj_px
        self.min_inliers = min_inliers
        self.world_points = get_sportlight57_world_points()

    def _solve_homography(
        self, planar_idx: list[int], pred: np.ndarray
    ) -> tuple[Camera | None, np.ndarray | None]:
        if len(planar_idx) < self.min_inliers:
            return None, None
        obj_xy = self.world_points[planar_idx, :2].astype(np.float64)
        img_xy = pred[planar_idx, :2].astype(np.float64)
        h_mat, inliers = cv2.findHomography(
            obj_xy,
            img_xy,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_px,
        )
        if h_mat is None or inliers is None:
            return None, None
        if int(inliers.sum()) < self.min_inliers:
            return None, None

        cam = Camera(self.img_size[0], self.img_size[1])
        if not cam.from_homography(h_mat) or not _is_plausible_camera(cam):
            return None, None
        return cam, inliers.ravel().astype(bool)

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
        ]
        planar_idx = [
            i
            for i in valid_idx
            if i not in _NON_PLANAR_INDICES
            and i not in _CIRCLE_EXTREME_INDICES
        ]
        cam, inlier_mask = self._solve_homography(planar_idx, pred)
        if cam is None or inlier_mask is None:
            return None

        if self.method == "homography":
            return cam.to_json_parameters()

        # Option B: refine with PnP + LM over all inlier planar + 3D goal pts.
        inlier_planar = [
            idx
            for idx, ok in zip(planar_idx, inlier_mask, strict=True)
            if ok
        ]
        pnp_idx = inlier_planar + [
            i for i in valid_idx if i in _NON_PLANAR_INDICES
        ]
        if len(pnp_idx) < 4:
            return cam.to_json_parameters()

        world_pnp = self.world_points[pnp_idx].astype(np.float64)
        img_pnp = pred[pnp_idx, :2].astype(np.float64)
        base_err = _mean_reproj_error(cam, world_pnp, img_pnp)

        refined = Camera(self.img_size[0], self.img_size[1])
        refined.calibration = cam.calibration.copy()
        refined.xfocal_length = cam.xfocal_length
        refined.yfocal_length = cam.yfocal_length
        refined.principal_point = cam.principal_point
        refined.rotation = cam.rotation.copy()
        refined.position = cam.position.copy()

        matches = list(zip(world_pnp, img_pnp, strict=True))
        if refined.solve_pnp(matches) and _is_plausible_camera(refined):
            try:
                refined.refine_camera(matches)
            except cv2.error:
                pass
            if _is_plausible_camera(refined):
                ref_err = _mean_reproj_error(refined, world_pnp, img_pnp)
                if ref_err <= base_err:
                    cam = refined

        return cam.to_json_parameters()
