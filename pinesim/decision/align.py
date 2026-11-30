"""
pinesim/decision/align.py
-------------------------
Version 7, steps 2-5 of one fruit (pure geometry, camera estimates only):

  pseudo T2   centre of the SHOULDER the camera sees (fruit pixels between the fruit centre and the crown base). It is
              only used to aim the gripper: the real T2 is chosen later (pinesim/decision/band.py)
  align       the gripper is shifted / turned until its NOSE LINE (tool z axis through the closed jaw tips) passes
              through the pseudo T2. The jaw tips never come closer to the fruit than they were before the move
              [USER: left / right / up / down / back only]
  T1          the point of the nose line that is farthest from the pseudo T2 and still projects INSIDE the shoulder
              window of the aligned view, with a margin of the window size [USER]. The camera sits `c` = 0.12 m beside
              the nose line with a parallel optical axis, so for a window of half size h at distance D the limit is
              L = D * h / (c + h)  (h already reduced by the margin). T1 is clamped to the configured range; a
              window that allows less than the lower bound returns None (the robot backs off and looks again).
"""
from __future__ import annotations

import numpy as np


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def project(view: dict, X) -> tuple:
    """Pixel coordinates (u, v) and depth z of world points in a perceiver view (R columns = camera x, y, z)."""
    R, t, intr = view["R"], view["t"], view["intr"]
    Xc = (np.atleast_2d(np.asarray(X, float)) - t[None, :]) @ R
    z = np.maximum(Xc[:, 2], 1e-6)
    return intr.fx * Xc[:, 0] / z + intr.cx, intr.fy * Xc[:, 1] / z + intr.cy, Xc[:, 2]


def pseudo_t2(shoulder: dict) -> np.ndarray | None:
    """Centre of the visible shoulder: the shoulder point whose pixel is nearest to the window centre (a point ON the
    fruit surface; the plain mean of a curved patch lies inside the fruit)."""
    X = shoulder.get("X")
    if X is None or len(X) == 0 or shoulder.get("window") is None:
        return None
    u0, v0, u1, v1 = shoulder["window"]
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    d2 = (shoulder["us"] + 0.5 - cu) ** 2 + (shoulder["vs"] + 0.5 - cv) ** 2
    near = np.argsort(d2)[:max(5, len(d2) // 50)]
    return np.median(X[near], axis=0)


def coarse_pseudo_t2(fruit, viewer_xy) -> np.ndarray:
    """Pseudo T2 from a fruit ESTIMATE alone (before the aligned view exists): the surface point halfway between
    the fruit centre and the crown base on the side facing `viewer_xy`."""
    u = np.r_[np.asarray(viewer_xy, float)[:2] - fruit.center[:2], 0.0]
    u = _unit(u)
    ax = np.asarray(getattr(fruit, "axis", [0.0, 0.0, 1.0]), float)
    hh = float(getattr(fruit, "half_height", 0.5 * (fruit.top_z - fruit.bottom_z)))
    radial = _unit(u - float(u @ ax) * ax)
    return fruit.center + ax * 0.5 * hh + radial * float(fruit.radius)


def nose_direction(azimuth_from: np.ndarray, elevation_deg: float, azimuth_offset_deg: float = 0.0) -> np.ndarray:
    """Unit nose direction (tool z) that comes from the horizontal direction `azimuth_from` (unit vector pointing
    from the fruit toward the viewer), turned by the offset about the vertical, looking DOWN by the elevation."""
    u = _unit(np.r_[np.asarray(azimuth_from, float)[:2], 0.0])
    o = np.radians(azimuth_offset_deg)
    u = np.array([u[0] * np.cos(o) - u[1] * np.sin(o), u[0] * np.sin(o) + u[1] * np.cos(o), 0.0])
    e = np.radians(elevation_deg)
    return -(np.cos(e) * u + np.sin(e) * np.array([0.0, 0.0, 1.0]))


def aligned_tip(t2s: np.ndarray, nose_dir: np.ndarray, tip_now: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """Jaw-tip position of the aligned pose: on the line through the pseudo T2 along `nose_dir`, at a distance that
    is (a) not smaller than the present tip distance to the pseudo T2 [USER: never forward while aligning] and
    (b) not smaller than `align.tip_distance` (the distance at which T1 falls inside its range); capped at
    `align.tip_distance_max`. Returns (tip, distance)."""
    al = cfg.get("align", {})
    d_now = float(np.linalg.norm(np.asarray(tip_now, float) - t2s))
    d = max(d_now, float(al.get("tip_distance", 0.50)))
    d = min(d, max(float(al.get("tip_distance_max", 0.85)), float(al.get("tip_distance", 0.50))))
    return np.asarray(t2s, float) - _unit(nose_dir) * d, d


def nose_line_offset(t2s: np.ndarray, tip: np.ndarray, nose_dir: np.ndarray) -> np.ndarray:
    """Vector from the nose line to the pseudo T2 (perpendicular to the line): the shift that aligns the gripper."""
    n = _unit(nose_dir)
    r = np.asarray(t2s, float) - np.asarray(tip, float)
    return r - float(r @ n) * n
