"""Geometric keypoint extraction inspired by Sportlight (arXiv:2410.07401).

Derives 57 single-point pitch landmarks (shape ``(57, 1, 2)`` normalized) from
raw SoccerNet polyline JSON annotations using SVD line fitting, line-line
intersections, line-circle intersections, and fitted circle anchor points.
"""

from __future__ import annotations

import numpy as np
import torch

# 30 core line-line intersections (order is fixed; indices 0..29).
LINE_LINE_PAIRS: tuple[tuple[str, str], ...] = (
    # Pitch corners (0..3)
    ("Side line top", "Side line left"),
    ("Side line bottom", "Side line left"),
    ("Side line top", "Side line right"),
    ("Side line bottom", "Side line right"),
    # Halfway line x touchlines (4..5)
    ("Side line top", "Middle line"),
    ("Side line bottom", "Middle line"),
    # Left big penalty box (6..9)
    ("Big rect. left top", "Side line left"),
    ("Big rect. left top", "Big rect. left main"),
    ("Big rect. left bottom", "Side line left"),
    ("Big rect. left bottom", "Big rect. left main"),
    # Right big penalty box (10..13)
    ("Big rect. right top", "Side line right"),
    ("Big rect. right top", "Big rect. right main"),
    ("Big rect. right bottom", "Side line right"),
    ("Big rect. right bottom", "Big rect. right main"),
    # Left small goal area (14..17)
    ("Small rect. left top", "Side line left"),
    ("Small rect. left top", "Small rect. left main"),
    ("Small rect. left bottom", "Side line left"),
    ("Small rect. left bottom", "Small rect. left main"),
    # Right small goal area (18..21)
    ("Small rect. right top", "Side line right"),
    ("Small rect. right top", "Small rect. right main"),
    ("Small rect. right bottom", "Side line right"),
    ("Small rect. right bottom", "Small rect. right main"),
    # Left goal frame (22..25)
    ("Goal left crossbar", "Goal left post left "),
    ("Goal left crossbar", "Goal left post right"),
    ("Goal left post left ", "Side line left"),
    ("Goal left post right", "Side line left"),
    # Right goal frame (26..29)
    ("Goal right crossbar", "Goal right post left"),
    ("Goal right crossbar", "Goal right post right"),
    ("Goal right post left", "Side line right"),
    ("Goal right post right", "Side line right"),
)

# 6 line-circle intersections: (line_name, circle_name) yielding (top, bottom)
# pairs -> indices 30..35.
LINE_CIRCLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("Middle line", "Circle central"),
    ("Big rect. left main", "Circle left"),
    ("Big rect. right main", "Circle right"),
)

# 15 derived segment midpoints between intersection indices -> indices 36..50.
MIDPOINT_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),  # Side line left midpoint
    (2, 3),  # Side line right midpoint
    (4, 5),  # Middle line midpoint (center spot proxy)
    (6, 7),  # Big rect left top midpoint
    (8, 9),  # Big rect left bottom midpoint
    (7, 9),  # Big rect left main midpoint
    (10, 11),  # Big rect right top midpoint
    (12, 13),  # Big rect right bottom midpoint
    (11, 13),  # Big rect right main midpoint
    (14, 15),  # Small rect left top midpoint
    (16, 17),  # Small rect left bottom midpoint
    (15, 17),  # Small rect left main midpoint
    (18, 19),  # Small rect right top midpoint
    (20, 21),  # Small rect right bottom midpoint
    (19, 21),  # Small rect right main midpoint
)

# 6 circle cardinal/extremal anchors: 4 from central circle (left, right,
# top, bottom) + 1 apex each from left/right penalty arcs -> indices 51..56.
NUM_SPORTLIGHT_KEYPOINTS = (
    len(LINE_LINE_PAIRS)
    + 2 * len(LINE_CIRCLE_PAIRS)
    + len(MIDPOINT_PAIRS)
    + 6
)
assert NUM_SPORTLIGHT_KEYPOINTS == 57


def fit_line_svd(pts: np.ndarray) -> np.ndarray | None:
    """Fit a normalized 2D homogeneous line ``(a, b, c)`` via SVD.

    Args:
        pts (np.ndarray): Array of shape ``(N, 2)`` with ``N >= 2``.

    Returns:
        np.ndarray | None: Unit-normal line ``[a, b, c]`` with
            ``a*x + b*y + c = 0``, or None if degenerate.
    """
    if pts.shape[0] < 2:
        return None
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    if float(np.linalg.norm(centered)) < 1e-8:
        return None
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = float(np.linalg.norm(normal))
    if norm < 1e-8:
        return None
    normal = normal / norm
    c = -float(np.dot(normal, centroid))
    return np.array([normal[0], normal[1], c], dtype=np.float64)


def intersect_lines(
    line1: np.ndarray, line2: np.ndarray, min_sin: float = 1e-3
) -> np.ndarray | None:
    """Intersect two homogeneous 2D lines.

    Args:
        line1 (np.ndarray): First line ``[a, b, c]``.
        line2 (np.ndarray): Second line ``[a, b, c]``.
        min_sin (float): Minimum sine between normals to reject parallel lines.

    Returns:
        np.ndarray | None: Intersection ``[x, y]``, or None if parallel.
    """
    cross = np.cross(line1, line2)
    denom = float(cross[2])
    n1 = float(np.linalg.norm(line1[:2]))
    n2 = float(np.linalg.norm(line2[:2]))
    if n1 * n2 < 1e-12 or abs(denom) < min_sin * n1 * n2:
        return None
    return np.array([cross[0] / denom, cross[1] / denom], dtype=np.float64)


def _line_circle_intersections(
    line: np.ndarray, circle_pts: np.ndarray, max_dist: float = 0.08
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return top/bottom ``[x, y]`` points where a line meets a circle arc.

    Args:
        line (np.ndarray): Fitted homogeneous line ``[a, b, c]``.
        circle_pts (np.ndarray): Annotated circle/arc points ``(N, 2)``.
        max_dist (float): Maximum normalized distance from the fitted line.

    Returns:
        tuple[np.ndarray | None, np.ndarray | None]: ``(top, bottom)`` points.
    """
    if circle_pts.shape[0] < 2:
        return None, None
    dists = (
        circle_pts[:, 0] * line[0]
        + circle_pts[:, 1] * line[1]
        + line[2]
    )
    # Find zero-crossings along the ordered polyline first.
    hits: list[np.ndarray] = []
    for i in range(len(circle_pts) - 1):
        d0, d1 = float(dists[i]), float(dists[i + 1])
        if d0 * d1 <= 0.0 and abs(d1 - d0) > 1e-9:
            t = -d0 / (d1 - d0)
            pt = circle_pts[i] + t * (circle_pts[i + 1] - circle_pts[i])
            hits.append(pt)
    if len(hits) < 2:
        # Fallback: take closest endpoints above/below median y.
        order = np.argsort(np.abs(dists))
        close = [
            circle_pts[idx]
            for idx in order
            if abs(float(dists[idx])) <= max_dist
        ]
        if close:
            hits.extend(close[:2])

    if not hits:
        return None, None
    hits_sorted = sorted(hits, key=lambda p: float(p[1]))
    top = hits_sorted[0]
    bottom = hits_sorted[-1] if len(hits_sorted) > 1 else None
    if bottom is not None and float(np.linalg.norm(bottom - top)) < 1e-3:
        bottom = None
    return top, bottom


def _annotation_to_arrays(annotation: dict) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name, pts in annotation.items():
        if not pts:
            continue
        arrays[name] = np.array(
            [[p["x"], p["y"]] for p in pts], dtype=np.float64
        )
    return arrays


def _is_valid_norm(pt: np.ndarray | None) -> bool:
    return (
        pt is not None
        and np.all(np.isfinite(pt))
        and 0.0 <= float(pt[0]) <= 1.0
        and 0.0 <= float(pt[1]) <= 1.0
    )


def extract_sportlight57_keypoints(
    annotation: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 57 normalized geometric keypoints from a SoccerNet annotation.

    Args:
        annotation (dict): Raw SoccerNet frame JSON mapping line class names
            to lists of normalized ``{"x": float, "y": float}`` dicts.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            ``(points, mask)`` with shapes ``(57, 1, 2)`` (float32) and
            ``(57, 1)`` (bool).
    """
    arrays = _annotation_to_arrays(annotation)
    lines: dict[str, np.ndarray] = {}
    for name, pts in arrays.items():
        if "Circle" in name:
            continue
        fitted = fit_line_svd(pts)
        if fitted is not None:
            lines[name] = fitted

    coords: list[np.ndarray | None] = [None] * NUM_SPORTLIGHT_KEYPOINTS

    # 1. Line-line intersections (0..29)
    for idx, (l1_name, l2_name) in enumerate(LINE_LINE_PAIRS):
        if l1_name in lines and l2_name in lines:
            pt = intersect_lines(lines[l1_name], lines[l2_name])
            if _is_valid_norm(pt):
                coords[idx] = pt

    # 2. Line-circle intersections (30..35)
    offset = len(LINE_LINE_PAIRS)
    for pair_idx, (l_name, c_name) in enumerate(LINE_CIRCLE_PAIRS):
        if l_name in lines and c_name in arrays:
            top, bottom = _line_circle_intersections(
                lines[l_name], arrays[c_name]
            )
            if _is_valid_norm(top):
                coords[offset + 2 * pair_idx] = top
            if _is_valid_norm(bottom):
                coords[offset + 2 * pair_idx + 1] = bottom

    # 3. Midpoints of derived segments (36..50)
    offset += 2 * len(LINE_CIRCLE_PAIRS)
    for mp_idx, (i1, i2) in enumerate(MIDPOINT_PAIRS):
        p1, p2 = coords[i1], coords[i2]
        if p1 is not None and p2 is not None:
            mid = 0.5 * (p1 + p2)
            if _is_valid_norm(mid):
                coords[offset + mp_idx] = mid

    # 4. Circle cardinal / apex anchors (51..56)
    offset += len(MIDPOINT_PAIRS)
    if "Circle central" in arrays and len(arrays["Circle central"]) >= 3:
        cc = arrays["Circle central"]
        cardinals = (
            cc[int(np.argmin(cc[:, 0]))],  # left
            cc[int(np.argmax(cc[:, 0]))],  # right
            cc[int(np.argmin(cc[:, 1]))],  # top
            cc[int(np.argmax(cc[:, 1]))],  # bottom
        )
        for j, pt in enumerate(cardinals):
            if _is_valid_norm(pt):
                coords[offset + j] = pt

    if "Circle left" in arrays and len(arrays["Circle left"]) >= 2:
        cl = arrays["Circle left"]
        apex_l = cl[int(np.argmax(cl[:, 0]))]  # rightmost point of left arc
        if _is_valid_norm(apex_l):
            coords[offset + 4] = apex_l

    if "Circle right" in arrays and len(arrays["Circle right"]) >= 2:
        cr = arrays["Circle right"]
        apex_r = cr[int(np.argmin(cr[:, 0]))]  # leftmost point of right arc
        if _is_valid_norm(apex_r):
            coords[offset + 5] = apex_r

    points = torch.zeros((NUM_SPORTLIGHT_KEYPOINTS, 1, 2), dtype=torch.float32)
    mask = torch.zeros((NUM_SPORTLIGHT_KEYPOINTS, 1), dtype=torch.bool)
    for idx, pt in enumerate(coords):
        if pt is not None:
            points[idx, 0, 0] = float(pt[0])
            points[idx, 0, 1] = float(pt[1])
            mask[idx, 0] = True
    return points, mask
