"""
pinesim/decision/band.py
------------------------
Version 7, steps 1-2 of the approach chain (pure geometry, camera estimates only):

  Ep  = real T2, the grip end point  : the SHOULDER of the fruit facing the camera (from `height_range` of the fruit
        height, default 50 % .. 92.5 %, and +-`half_angle_deg` around the fruit axis) is divided into a `grid` of
        8 x 8 cells. A cell is a candidate when the camera SAW the fruit surface there (not covered by a leaf).
  Fp  = T1, the entry point          : `entry_distance` (0.20 m) outward from Ep, tried along several elevation
        directions (`elevations_deg`; a point high on the shoulder is only entered steeply, so that a grip just
        under the crown does not slip). The straight line Fp -> Ep is measured against the leaf points the camera
        saw: the pair (Ep, direction) with the widest clearance wins - "the most open gap between the leaves".
        Fp then becomes the pivot of the RCM constraint (pinesim/decision/tube.py: rcm_frames).
  pre-grasp                          : `pregrasp` (0.07 m) before Ep on that same line; the path of the diffusion
        model ends there and the last piece onto Ep is straight and slow.
  ranking     computed, NOT learned: clearance of the line Fp -> Ep and of Ep itself, minus a penalty for height
        (near the crown) and for azimuth (far to the side). Lines passing another fruit are dropped. The best
        `top_k` (4) that are not next to each other go on to the path generator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pinesim.decision.window import segment_clearance


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


@dataclass
class BandCandidate:
    t2: np.ndarray              # world: Ep, on the fruit surface (real T2 if this candidate is used)
    pre: np.ndarray             # world: pre-grasp point, `pregrasp` in front of T2 along -approach
    approach: np.ndarray        # unit vector Fp -> Ep (tool z on the last, straight piece)
    azimuth_deg: float          # around the fruit axis, 0 = toward the camera
    height_frac: float          # along the fruit height (0 = bottom, 1 = crown base)
    elevation_deg: float        # dive angle of the approach below the plane across the fruit axis
    clear_line: float = 0.0     # camera leaf clearance of the line Fp -> Ep (m)
    clear_point: float = 0.0    # camera leaf clearance of Ep itself (m)
    clear_other: float = 1.0    # clearance of that line to other fruits (m)
    score: float = 0.0
    index: int = -1
    entry: np.ndarray | None = None      # world: Fp = T1, `entry_distance` in front of T2 along -approach (RCM pivot)
    cell: tuple = (-1, -1)               # (height row, azimuth column) of the shoulder grid
    n_seen: int = -1                     # shoulder points the camera saw in that cell (-1 = not checked)


def surface_radius(fruit, h_axial: float, cfg: dict | None = None) -> float:
    """Fruit radius at the axial offset `h_axial` from the fruit centre (ellipsoid-like taper toward the ends)."""
    hh = float(getattr(fruit, "half_height", 0.09))
    k = float(((cfg or {}).get("band", {}) or {}).get("taper", 1.10))
    return float(fruit.radius) * float(np.sqrt(max(1.0 - (h_axial / (k * hh)) ** 2, 0.25)))


def band_frame(fruit, cam_pos) -> tuple:
    """(axis, e0, e1): e0 = unit vector across the fruit axis pointing toward the camera, e1 = axis x e0."""
    ax = _unit(getattr(fruit, "axis", [0.0, 0.0, 1.0]))
    v = np.asarray(cam_pos, float) - fruit.center
    e0 = v - float(v @ ax) * ax
    if np.linalg.norm(e0) < 1e-6:
        e0 = np.array([1.0, 0.0, 0.0]) - ax[0] * ax
    e0 = _unit(e0)
    return ax, e0, np.cross(ax, e0)


def grid_cells(cfg: dict) -> tuple:
    """(height fractions, azimuths in degrees) of the cell centres of the shoulder grid."""
    b = dict(cfg.get("band", {}) or {})
    nh, na = [int(x) for x in b.get("grid", [8, 8])]
    lo, hi = [float(x) for x in b.get("height_range", [0.50, 0.925])]
    half = float(b.get("half_angle_deg", 60.0))
    return lo + (np.arange(nh) + 0.5) / nh * (hi - lo), -half + (np.arange(na) + 0.5) / na * 2.0 * half


def seen_cells(fruit, cam_pos, seen_pts, cfg: dict) -> np.ndarray:
    """Number of camera points of the fruit surface in every cell of the shoulder grid: (rows, columns)."""
    b = dict(cfg.get("band", {}) or {})
    nh, na = [int(x) for x in b.get("grid", [8, 8])]
    lo, hi = [float(x) for x in b.get("height_range", [0.50, 0.925])]
    half = float(b.get("half_angle_deg", 60.0))
    cnt = np.zeros((nh, na), int)
    X = np.asarray(seen_pts, float).reshape(-1, 3)
    if not len(X):
        return cnt
    ax, e0, e1 = band_frame(fruit, cam_pos)
    hh = float(getattr(fruit, "half_height", 0.09))
    rel = X - fruit.center[None, :]
    h = rel @ ax
    f = 0.5 * (h / hh + 1.0)
    az = np.degrees(np.arctan2(rel @ e1, rel @ e0))
    j = np.floor((f - lo) / (hi - lo) * nh).astype(int)
    i = np.floor((az + half) / (2.0 * half) * na).astype(int)
    ok = (j >= 0) & (j < nh) & (i >= 0) & (i < na)
    np.add.at(cnt, (j[ok], i[ok]), 1)
    return cnt


def band_candidates(fruit, cam_pos, cfg: dict, seen_pts=None) -> list:
    """(Ep, entry direction) candidates. `seen_pts`: shoulder points of this fruit from the camera
    (perception.shoulder_in_view(...)["X"]); cells with fewer than `min_cell_points` of them are covered and give no
    candidate. None = every cell counts as seen (tests, coarse use)."""
    b = dict(cfg.get("band", {}) or {})
    fr, az = grid_cells(cfg)
    el = [float(x) for x in b.get("elevations_deg", [10, 20, 35])]
    pg, ent = float(b.get("pregrasp", 0.07)), float(b.get("entry_distance", 0.20))
    dive_h = [float(x) for x in b.get("dive_heights", [0.60, 0.72, 0.85])]
    dive_e = [float(x) for x in b.get("dive_min_deg", [10, 20, 35])]
    cnt = None if seen_pts is None else seen_cells(fruit, cam_pos, seen_pts, cfg)
    n_min = int(b.get("min_cell_points", 2))
    ax, e0, e1 = band_frame(fruit, cam_pos)
    hh = float(getattr(fruit, "half_height", 0.09))
    out = []
    for j, f in enumerate(fr):
        h = (2.0 * float(f) - 1.0) * hh                # axial offset from the centre
        r = surface_radius(fruit, h, cfg)
        e_min = float(np.interp(f, dive_h, dive_e))
        for i, a in enumerate(az):
            if cnt is not None and cnt[j, i] < n_min:
                continue
            ar = np.radians(float(a))
            radial = np.cos(ar) * e0 + np.sin(ar) * e1
            t2 = fruit.center + ax * h + radial * r
            for k, e_deg in enumerate(el):
                if e_deg < e_min - 1e-6 and e_deg < max(el) - 1e-6:
                    continue
                e = np.radians(e_deg)
                outward = _unit(np.cos(e) * radial + np.sin(e) * ax)
                out.append(BandCandidate(t2=t2, pre=t2 + pg * outward, approach=-outward, azimuth_deg=float(a),
                                         height_frac=float(f), elevation_deg=float(e_deg),
                                         index=(j * len(az) + i) * len(el) + k, entry=t2 + ent * outward, cell=(j, i),
                                         n_seen=-1 if cnt is None else int(cnt[j, i])))
    return out


def body_clearance(A, B, other_pts, other_rad, cfg: dict) -> np.ndarray:
    """Clearance (m) between the gripper BODY pushed straight in from Fp (A) to Ep (B) and the other fruits (spheres).
    The body is the flat box of the tube (jaw axis horizontal, `tube.gripper_width` x `tube.gripper_thickness`,
    `tube.body_length` behind the jaw tips). A line that clears a neighbour fruit by 3 cm is of no use when the
    19 cm wide hand on it does not."""
    A, B = np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)
    other_pts, other_rad = np.asarray(other_pts, float).reshape(-1, 3), np.asarray(other_rad, float).reshape(-1)
    if not len(other_pts):
        return np.full(len(A), 1.0)
    t = dict(cfg.get("tube", {}) or {})
    hw, ht = 0.5 * float(t.get("gripper_width", 0.188)), 0.5 * float(t.get("gripper_thickness", 0.060))
    back = float(t.get("body_length", 0.20))
    L = np.linalg.norm(B - A, axis=1)
    u = (B - A) / np.maximum(L, 1e-9)[:, None]
    x = np.cross(np.array([0.0, 0.0, 1.0])[None, :], u)
    x /= np.maximum(np.linalg.norm(x, axis=1), 1e-9)[:, None]
    y = np.cross(u, x)
    rel = other_pts[None, :, :] - A[:, None, :]                       # (candidates, fruits, 3)
    s, a, b = (np.einsum("cfk,ck->cf", rel, v) for v in (u, x, y))
    ds = s - np.clip(s, -back, L[:, None])
    d = np.sqrt(ds ** 2 + np.clip(np.abs(a) - hw, 0.0, None) ** 2 + np.clip(np.abs(b) - ht, 0.0, None) ** 2)
    return (d - other_rad[None, :]).min(axis=1)


def rank_candidates(cands: list, leaf_pts, leaf_rad, other_pts, other_rad, cfg: dict) -> list:
    """Score every candidate from what the camera saw; return the best `band.top_k`, best first."""
    b = dict(cfg.get("band", {}) or {})
    w_pt = float(b.get("point_weight", 0.5))
    pen_h = float(b.get("height_penalty", 0.02))      # m of clearance given up at the top of the band
    pen_a = float(b.get("azimuth_penalty", 0.02))     # m of clearance given up at the edge of the band
    lo, hi = [float(x) for x in b.get("height_range", [0.50, 0.925])]
    half = float(b.get("half_angle_deg", 60.0))
    min_other = float(b.get("min_other_clearance", 0.03))
    cap = float(b.get("clearance_cap", 0.15))
    if not cands:
        return []
    leaf_pts = np.asarray(leaf_pts, float).reshape(-1, 3)
    leaf_rad = np.asarray(leaf_rad, float).reshape(-1)
    A = np.array([c.entry if c.entry is not None else c.pre for c in cands])        # Fp
    B = np.array([c.t2 for c in cands])                                             # Ep
    cl = np.minimum(segment_clearance(leaf_pts, leaf_rad, A, B), cap) if len(leaf_pts) else np.full(len(cands), cap)
    if len(leaf_pts):
        cp = np.minimum((np.linalg.norm(leaf_pts[None, :, :] - B[:, None, :], axis=2) - leaf_rad[None, :]).min(axis=1), cap)
    else:
        cp = np.full(len(cands), cap)
    other_pts = np.asarray(other_pts, float).reshape(-1, 3)
    co = (segment_clearance(other_pts, np.asarray(other_rad, float).reshape(-1), A, B) if len(other_pts)
          else np.full(len(cands), 1.0))
    cb = body_clearance(A, B, other_pts, other_rad, cfg)
    min_body = float(b.get("min_other_body_clearance", 0.01))
    keep = []
    for k, c in enumerate(cands):
        c.clear_line, c.clear_point, c.clear_other = float(cl[k]), float(cp[k]), float(co[k])
        if cb[k] < min_body:
            continue
        c.score = (c.clear_line + w_pt * c.clear_point
                   - pen_h * (c.height_frac - lo) / max(hi - lo, 1e-6) - pen_a * abs(c.azimuth_deg) / max(half, 1e-6))
        if c.clear_other >= min_other:
            keep.append(c)
    keep.sort(key=lambda c: -c.score)
    # the best `top_k` that are not neighbours of a better one (same spot and nearly the same direction)
    d_min, e_min = float(b.get("distinct_distance", 0.035)), float(b.get("distinct_elevation_deg", 12.0))
    top = []
    for c in keep:
        if all(np.linalg.norm(c.t2 - o.t2) >= d_min or abs(c.elevation_deg - o.elevation_deg) >= e_min for o in top):
            top.append(c)
        if len(top) >= int(b.get("top_k", 4)):
            break
    return top
