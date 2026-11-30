"""
pinesim/decision/tube.py
------------------------
Version 7, the path T1 -> pre-grasp as a TUBE [USER]:

  path     T1, K intermediate points, pre-grasp. The points are joined by a smooth curve (cubic spline that leaves
           T1 along the nose direction) and re-sampled every `tube.step` (1 cm). That curve is what is checked and
           what the jaw tips follow, so the accuracy of the check does not depend on K.
  tube     the space the CLOSED gripper sweeps when its jaw tips follow the curve: at every sample the gripper is a
           flat body behind the tip - `body_length` long, half width `a` along the jaw axis and half thickness `b`
           across it (the U-jaw gripper measures 18.8 cm x 6 cm; + margin) - in the orientation it has there. The
           orientation turns evenly from the nose direction at T1 to the approach direction of the real T2 at the
           pre-grasp point. (A gripper that always pointed along the path would need bends of 2-6 cm radius to reach
           a real T2 on the side of the fruit from a T1 only 15-30 cm away - measured - so the orientation is not tied
           to the path direction.) a = b gives a round tube.
  score    soft: for every leaf point the camera saw, how deep it lies inside the swept body (the shortest way out
           of the cross-section: over / under the flat jaws or sideways), summed with a weight that grows toward
           the base of the plant the leaf belongs to (a leaf tip gives way, a leaf pushed near its base is torn out).
  reject   (a) the leaf-root bend the deepest point predicts (depth / distance to the plant base) is above
           `max_leaf_bend_deg`; (b) more than `max_unseen` of the curve lies in space the camera did not see free;
           (c) the curve bends tighter than `min_bend_radius`.
  planner  `plan_tube_path`: staged random search (cross-entropy) over the K points - the stage-1 planner without
           learning, the comparison baseline and the label source of the diffusion model (pretraining 2).

Nothing here reads the simulator; pretraining passes the TRUE leaf points instead of the camera's.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


@dataclass
class TubeResult:
    cost: float                 # weighted sum of intrusion depths (m)
    max_intrusion: float        # deepest single intrusion (m)
    unseen_frac: float          # share of the curve in space the camera did not see free
    min_bend_radius: float      # m
    length: float               # m
    ok: bool
    reason: str = "ok"
    n_touch: int = 0
    max_bend: float = 0.0       # largest predicted leaf-root bend (rad) = depth / distance to the plant base


def tube_params(cfg: dict) -> dict:
    t = dict(cfg.get("tube", {}) or {})
    mg = float(t.get("margin", 0.012))
    return dict(a=0.5 * float(t.get("gripper_width", 0.188)) + mg, b=0.5 * float(t.get("gripper_thickness", 0.060)) + mg,
                length=float(t.get("body_length", 0.20)), step=float(t.get("step", 0.01)),
                max_bend=float(np.radians(t.get("max_leaf_bend_deg", 17.0))),
                max_unseen=float(t.get("max_unseen", 0.10)), min_bend_radius=float(t.get("min_bend_radius", 0.05)),
                base_weight=float(t.get("base_weight", 3.0)), base_ref=float(t.get("base_ref", 0.30)),
                n_mid=int(t.get("n_mid", 8)), max_offset=float(t.get("max_offset", 0.10)),
                start_tangent=float(t.get("start_tangent", 0.4)), turn_done=float(t.get("turn_done", 0.85)),
                rcm=bool(t.get("rcm", True)), end_tangent=float(t.get("end_tangent", 0.35)),
                fade_out=float(t.get("fade_out", 0.25)))


# ----------------------------------------------------------------------------- rotations
def frame_from(z_dir, x_hint) -> np.ndarray:
    """Tool rotation matrix with z = z_dir and the jaw axis x horizontal, on the side of x_hint (columns x, y, z)."""
    z = _unit(z_dir)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.asarray(x_hint, float) - float(np.dot(x_hint, z)) * z
    if float(np.dot(x, x_hint)) < 0:
        x = -x
    x = _unit(x - float(np.dot(x, z)) * z)
    return np.column_stack([x, np.cross(z, x), z])


def _rot_log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))
    return w * th


def _rot_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def path_frames(frac: np.ndarray, R0: np.ndarray, R1: np.ndarray, turn_done: float = 0.85) -> np.ndarray:
    """Tool rotation at the path fractions `frac` in [0, 1]: the shortest turn from R0 (at T1) to R1, finished at
    `turn_done` of the way (the gripper arrives at the pre-grasp point already pointing at the real T2)."""
    w = _rot_log(R0.T @ R1)
    s = np.clip(np.asarray(frac, float) / max(turn_done, 1e-6), 0.0, 1.0)
    s = s * s * (3.0 - 2.0 * s)                               # ease in / out
    return np.array([R0 @ _rot_exp(w * si) for si in s])


def rcm_frames(P: np.ndarray, pivot, d1, x_hint) -> np.ndarray:
    """[v7, RCM] Tool rotations for jaw-tip points P (..., N, 3) under the remote-centre-of-motion constraint: the
    tool axis of every sample passes through `pivot` (= the entry point Fp = T1), z = unit(P - pivot). The gripper
    can only slide along its own axis through that point and swing about it - no sideways travel of the hand at the
    entry. The first sample lies ON the pivot: its axis is the arrival direction `d1` (the path leaves the pivot
    along d1, so the axis is continuous). Jaw axis x horizontal, on the side of `x_hint`."""
    P = np.asarray(P, float)
    z = P - np.asarray(pivot, float)
    n = np.linalg.norm(z, axis=-1, keepdims=True)
    z = np.where(n > 1e-4, z / np.maximum(n, 1e-12), _unit(d1))
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    hint = np.asarray(x_hint, float)
    x = np.where(nx > 1e-6, x / np.maximum(nx, 1e-12), hint - (z @ hint)[..., None] * z)
    x = np.where((x @ hint)[..., None] < 0, -x, x)
    x = x - np.sum(x * z, axis=-1, keepdims=True) * z
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return np.stack([x, np.cross(z, x), z], axis=-1)


def rcm_error(tip, axis, pivot) -> float:
    """Distance (m) of the pivot from the tool axis line through `tip` along `axis`: 0 = the constraint holds."""
    v = np.asarray(pivot, float) - np.asarray(tip, float)
    a = _unit(axis)
    return float(np.linalg.norm(v - float(v @ a) * a))


# ----------------------------------------------------------------------------- curves
def lateral_axes(tang: np.ndarray) -> tuple:
    """Two unit vectors across a direction: e1 horizontal, e2 = t x e1 (the offset coordinates of the path points)."""
    t = np.atleast_2d(tang)
    e1 = np.cross(np.array([0.0, 0.0, 1.0])[None, :], t)
    n = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = np.where(n > 1e-6, e1 / np.maximum(n, 1e-12), np.array([1.0, 0.0, 0.0])[None, :])
    e2 = np.cross(t, e1)
    return e1, _unit(e2)


def base_curve(t1, d1, pre, s, k: float = 0.4, d2=None, k2: float = 0.35) -> tuple:
    """The direct curve from the start point `t1` (leaving along d1) to the end point `pre`. Without `d2`: quadratic
    Bezier whose middle control point lies `k` x chord ahead of the start. With `d2` (the direction in which the
    curve must ARRIVE - the gripper enters T1 already pointing along the line T1 -> T2): cubic Bezier with the second
    control point `k2` x chord before the end. Returns (points, unit tangents) at parameters s in [0, 1]."""
    t1, pre = np.asarray(t1, float), np.asarray(pre, float)
    L = float(np.linalg.norm(pre - t1))
    c = t1 + _unit(d1) * k * L
    s = np.asarray(s, float)[:, None]
    if d2 is None:
        P = (1 - s) ** 2 * t1 + 2 * (1 - s) * s * c + s ** 2 * pre
        dP = 2 * (1 - s) * (c - t1) + 2 * s * (pre - c)
        return P, _unit(dP)
    c2 = pre - _unit(d2) * k2 * L
    P = (1 - s) ** 3 * t1 + 3 * (1 - s) ** 2 * s * c + 3 * (1 - s) * s ** 2 * c2 + s ** 3 * pre
    dP = 3 * (1 - s) ** 2 * (c - t1) + 6 * (1 - s) * s * (c2 - c) + 3 * s ** 2 * (pre - c2)
    return P, _unit(dP)


def mid_fractions(K: int) -> np.ndarray:
    return (np.arange(K) + 1.0) / (K + 1.0)


def fade_in(K: int, upto: float = 0.35, out: float = 0.0) -> np.ndarray:
    """Share of an offset that is applied at each of the K fractions: 0 at the start, 1 from `upto` of the way on.
    The path leaves the start along the nose line (the gripper starts moving along its own axis), so sideways
    offsets grow in smoothly. With `out` > 0 the offsets also fade away over the last `out` of the way: the curve
    then ARRIVES along its given end direction (the gripper enters T1 on the line T1 -> T2)."""
    f = mid_fractions(K)
    s = np.clip(f / upto, 0.0, 1.0)
    w = s * s * (3.0 - 2.0 * s)
    if out > 0.0:
        e = np.clip((1.0 - f) / out, 0.0, 1.0)
        w = w * e * e * (3.0 - 2.0 * e)
    return w


def mids_from_offsets(t1, d1, pre, off: np.ndarray, k: float = 0.4, d2=None, k2: float = 0.35, out: float = 0.25) -> np.ndarray:
    """Intermediate points = direct curve at the K fractions + lateral offsets (K, 2) along (e1 horizontal, e2),
    faded in behind the start (and out before the end when the arrival direction `d2` is given)."""
    n = len(np.asarray(off).reshape(-1, 2))
    off = np.asarray(off, float).reshape(-1, 2) * fade_in(n, out=out if d2 is not None else 0.0)[:, None]
    P, T = base_curve(t1, d1, pre, mid_fractions(len(off)), k, d2, k2)
    e1, e2 = lateral_axes(T)
    return P + off[:, :1] * e1 + off[:, 1:] * e2


def offsets_from_mids(t1, d1, pre, mids: np.ndarray, k: float = 0.4, d2=None, k2: float = 0.35, out: float = 0.25) -> np.ndarray:
    mids = np.asarray(mids, float).reshape(-1, 3)
    P, T = base_curve(t1, d1, pre, mid_fractions(len(mids)), k, d2, k2)
    e1, e2 = lateral_axes(T)
    r = mids - P
    f = fade_in(len(mids), out=out if d2 is not None else 0.0)
    return np.stack([np.einsum("ij,ij->i", r, e1), np.einsum("ij,ij->i", r, e2)], axis=1) / np.maximum(f, 1e-6)[:, None]


@lru_cache(maxsize=16)
def _spline_basis(n_pts: int, n_s: int):
    """The spline through n_pts points at uniform knots (first derivative given at the start, natural end) is LINEAR
    in the points: samples = S @ points + s_d (x) start derivative. Returns (S (n_s, n_pts), s_d (n_s,), dS, ddS, ...)
    at n_s uniform parameters; cached."""
    x = np.linspace(0.0, 1.0, n_pts)
    u = np.linspace(0.0, 1.0, n_s)
    cs = CubicSpline(x, np.eye(n_pts), bc_type=((1, np.zeros(n_pts)), (2, np.zeros(n_pts))))
    cd = CubicSpline(x, np.zeros(n_pts), bc_type=((1, 1.0), (2, 0.0)))
    return cs(u), cd(u), cs(u, 1), cd(u, 1), cs(u, 2), cd(u, 2)


@lru_cache(maxsize=16)
def _spline_basis2(n_pts: int, n_s: int):
    """As `_spline_basis`, with the first derivative given at BOTH ends: samples = S @ points + s0 (x) start
    derivative + s1 (x) end derivative."""
    x = np.linspace(0.0, 1.0, n_pts)
    u = np.linspace(0.0, 1.0, n_s)
    z = np.zeros(n_pts)
    cs = CubicSpline(x, np.eye(n_pts), bc_type=((1, z), (1, z)))
    c0 = CubicSpline(x, z, bc_type=((1, 1.0), (1, 0.0)))
    c1 = CubicSpline(x, z, bc_type=((1, 0.0), (1, 1.0)))
    return tuple(f(u, k) for k in (0, 1, 2) for f in (cs, c0, c1))


def curve_samples(pts: np.ndarray, m0: np.ndarray, n_s: int, m1=None):
    """Points, first and second derivative (w.r.t. the spline parameter) at n_s uniform parameters. `pts` may be
    (n_pts, 3) or a batch (B, n_pts, 3); `m0` = start derivative (3,); `m1` = end derivative (None = natural end)."""
    if m1 is not None:
        S, a0, a1, dS, da0, da1, ddS, dda0, dda1 = _spline_basis2(pts.shape[-2], n_s)
        P = np.einsum("sn,...nk->...sk", S, pts) + a0[:, None] * m0 + a1[:, None] * m1
        dP = np.einsum("sn,...nk->...sk", dS, pts) + da0[:, None] * m0 + da1[:, None] * m1
        ddP = np.einsum("sn,...nk->...sk", ddS, pts) + dda0[:, None] * m0 + dda1[:, None] * m1
        return P, dP, ddP
    S, sd, dS, dsd, ddS, ddsd = _spline_basis(pts.shape[-2], n_s)
    P = np.einsum("sn,...nk->...sk", S, pts) + sd[:, None] * m0
    dP = np.einsum("sn,...nk->...sk", dS, pts) + dsd[:, None] * m0
    ddP = np.einsum("sn,...nk->...sk", ddS, pts) + ddsd[:, None] * m0
    return P, dP, ddP


def end_derivatives(t1, pre, d1, d2, k: float, k2: float) -> tuple:
    """Spline derivatives at the two ends that match the direct curve (quadratic: 2 k chord; cubic: 3 k chord)."""
    chord = float(np.linalg.norm(np.asarray(pre, float) - np.asarray(t1, float)))
    if d2 is None:
        return (np.zeros(3) if d1 is None else _unit(d1) * chord * 2.0 * k), None
    return _unit(d1) * chord * 3.0 * k, _unit(d2) * chord * 3.0 * k2


def smooth_path(t1, mids, pre, d1=None, d2=None, step: float = 0.01, start_tangent: float = 0.4,
                end_tangent: float = 0.35) -> tuple:
    """THE path: smooth curve through the start, the intermediate points and the end (leaving along d1 and, when d2
    is given, arriving along d2), re-sampled every `step` of arc length. Returns (points (N, 3), unit tangents
    (N, 3), fraction of the length (N,))."""
    pts = np.vstack([np.asarray(t1, float)[None, :], np.asarray(mids, float).reshape(-1, 3), np.asarray(pre, float)[None, :]])
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    # end derivatives w.r.t. the spline parameter (0..1 over the points) = those of the direct curve
    m0, m1 = end_derivatives(pts[0], pts[-1], d1, d2, start_tangent, end_tangent)
    n_f = max(64, int(chord / 0.002) + 2)
    F, dF, _ = curve_samples(pts, m0, n_f, m1)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]
    n = max(2, int(np.ceil(arc[-1] / step)) + 1)
    s = np.linspace(0.0, arc[-1], n)
    P = np.stack([np.interp(s, arc, F[:, k]) for k in range(3)], axis=1)
    T = _unit(np.stack([np.interp(s, arc, dF[:, k]) for k in range(3)], axis=1))
    return P, T, s / max(arc[-1], 1e-9)


def bend_radius(P: np.ndarray, T: np.ndarray, span: int = 2) -> float:
    """Smallest radius of curvature of the sampled curve (tangent change over `span` samples)."""
    if len(P) <= span + 1:
        return np.inf
    ds = np.linalg.norm(P[span:] - P[:-span], axis=1)
    dth = np.arccos(np.clip(np.einsum("ij,ij->i", T[span:], T[:-span]), -1.0, 1.0))
    k = dth / np.maximum(ds, 1e-9)
    return float(1.0 / max(float(k.max()), 1e-9))


# ----------------------------------------------------------------------------- scoring
def plant_bases(fruits: list, bed_height: float = 0.0) -> np.ndarray:
    """Base point (where the leaves grow from) of every plant the camera knows: the fruit axis followed down to the
    bed surface. (n, 3)."""
    out = []
    for f in fruits:
        ax = np.asarray(getattr(f, "axis", [0.0, 0.0, 1.0]), float)
        c = np.asarray(f.center, float)
        out.append(c - ax * ((c[2] - bed_height) / max(float(ax[2]), 0.5)))
    return np.array(out).reshape(-1, 3)


def base_distance(leaf_pts: np.ndarray, bases: np.ndarray) -> np.ndarray:
    """Distance (m) of every leaf point to the nearest known plant base (large when no plant is known)."""
    if not len(leaf_pts):
        return np.zeros(0)
    if not len(bases):
        return np.full(len(leaf_pts), 1.0)
    return np.linalg.norm(leaf_pts[:, None, :] - bases[None, :, :], axis=2).min(axis=1)


def leaf_weights(base_dist: np.ndarray, p: dict) -> np.ndarray:
    """Weight of every leaf point: 1 at `base_ref` (0.30 m) or more from the plant base, rising to `base_weight`
    close to it."""
    return np.clip(p["base_ref"] / np.maximum(base_dist, 1e-3), 1.0, p["base_weight"])


def intrusions(P: np.ndarray, Rm: np.ndarray, leaf_pts: np.ndarray, leaf_rad: np.ndarray, p: dict) -> np.ndarray:
    """Depth (m) by which every leaf point lies inside the body swept by the closed gripper (tip at P[i], tool
    rotation Rm[i]): the largest depth over the samples; 0 = never inside. P may be a batch (B, N, 3)."""
    M = len(leaf_pts)
    if M == 0 or P.shape[-2] == 0:
        return np.zeros(P.shape[:-2] + (M,))
    # coordinates of every leaf point in the tool frame of every sample: R^T (x - tip). The rotations are either
    # shared by the batch (N, 3, 3) or given per path (..., N, 3, 3) [RCM: they follow from the points].
    Rm = np.asarray(Rm, float)
    lx = np.einsum("mk,...nk->...mn", leaf_pts, Rm[..., 0])           # (..., M, N)
    ly = np.einsum("mk,...nk->...mn", leaf_pts, Rm[..., 1])
    lz = np.einsum("mk,...nk->...mn", leaf_pts, Rm[..., 2])
    u = lx - np.sum(P * Rm[..., 0], axis=-1)[..., None, :]
    v = ly - np.sum(P * Rm[..., 1], axis=-1)[..., None, :]
    w = lz - np.sum(P * Rm[..., 2], axis=-1)[..., None, :]
    r = leaf_rad[:, None]
    a, b = p["a"] + r, p["b"] + r
    rho2 = (u / a) ** 2 + (v / b) ** 2
    # depth = the shortest way out of the flat cross-section: over / under the jaws or sideways past them
    out_v = b * np.sqrt(np.clip(1.0 - (u / a) ** 2, 0.0, None)) - np.abs(v)
    out_u = a * np.sqrt(np.clip(1.0 - (v / b) ** 2, 0.0, None)) - np.abs(u)
    inside = (rho2 < 1.0) & (w <= r) & (w >= -p["length"])
    depth = np.where(inside, np.clip(np.minimum(out_u, out_v), 0.0, None), 0.0)
    return depth.max(axis=-1)


REJECT = 1000.0


def _reason(max_bend, unseen, rb, p) -> str:
    if max_bend > p["max_bend"]:
        return "leaf_bend"
    if unseen > p["max_unseen"]:
        return "unseen"
    if rb < p["min_bend_radius"]:
        return "bend"
    return "ok"


def tube_score(P: np.ndarray, T: np.ndarray, Rm: np.ndarray, leaf_pts, leaf_rad, cfg: dict, base_dist=None, seen=None,
               params: dict | None = None) -> TubeResult:
    """Score of a sampled curve (tip points P, unit tangents T, tool rotations Rm). `base_dist` = distance of every
    leaf point to its plant base (None = far); `seen(points) -> bool mask` marks samples lying in space the camera
    saw free (None = everything counts as seen)."""
    p = params or tube_params(cfg)
    leaf_pts = np.asarray(leaf_pts, float).reshape(-1, 3)
    leaf_rad = np.asarray(leaf_rad, float).reshape(-1)
    dep = intrusions(P, Rm, leaf_pts, leaf_rad, p)
    bd = np.full(len(dep), 1.0) if base_dist is None else np.asarray(base_dist, float)
    cost = float(np.sum(leaf_weights(bd, p) * dep))
    mx = float(dep.max()) if len(dep) else 0.0
    mb = float((dep / np.maximum(bd, 0.05)).max()) if len(dep) else 0.0
    unseen = 0.0 if seen is None else float(1.0 - np.mean(seen(P)))
    rb = bend_radius(P, T)
    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    reason = _reason(mb, unseen, rb, p)
    return TubeResult(cost, mx, unseen, rb, L, reason == "ok", reason, int(np.sum(dep > 1e-4)), mb)


def score_mids(t1, d1, pre, R0, R1, mids, leaf_pts, leaf_rad, cfg, base_dist=None, seen=None, params=None, d2=None) -> tuple:
    """(TubeResult, points, tangents, rotations) of the path through `mids`; R0 / R1 = tool rotation at its start /
    end; d2 = direction in which it must arrive (None = free)."""
    p = params or tube_params(cfg)
    P, T, frac = smooth_path(t1, mids, pre, d1, d2, p["step"], p["start_tangent"], p["end_tangent"])
    Rm = path_frames(frac, R0, R1, p["turn_done"])
    return tube_score(P, T, Rm, leaf_pts, leaf_rad, cfg, base_dist, seen, p), P, T, Rm


def objective(res: TubeResult, chord: float, p: dict) -> float:
    """What the planner minimises: intrusion first, then the predicted leaf bend, detour and sharp bends."""
    j = res.cost + 0.05 * res.max_bend + 0.02 * max(res.length - chord, 0.0)
    j += 0.02 * max(p["min_bend_radius"] / max(res.min_bend_radius, 1e-3) - 0.5, 0.0)
    if res.reason == "leaf_bend":                        # a rejected path is never better than an accepted one
        j += REJECT + (res.max_bend - p["max_bend"])
    elif res.reason == "unseen":
        j += REJECT + res.unseen_frac
    elif res.reason == "bend":
        j += REJECT
    return float(j)


def seen_free_fn(view: dict, depth: np.ndarray, tol: float = 0.02):
    """Callable(points) -> True where a point projects into the image IN FRONT of the surface the camera measured
    there (free space the camera looked through). Outside the image or behind a surface = not seen."""
    from pinesim.decision.align import project
    H, W = depth.shape

    def seen(X):
        X = np.asarray(X, float)
        shp = X.shape[:-1]
        u, v, z = project(view, X.reshape(-1, 3))
        ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
        inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z > 0.02)
        d = depth[np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)]
        d = np.where(d <= 0.02, np.inf, d)               # invalid depth pixel: nothing measured in front
        return (inside & (z < d + tol)).reshape(shp)
    return seen


def plan_tube_path(t1, d1, pre, R0, R1, leaf_pts, leaf_rad, cfg: dict, rng=None, base_dist=None, seen=None,
                   K: int | None = None, iters: int | None = None, pop: int | None = None, init=None, d2=None) -> tuple:
    """Stage-1 planner: K intermediate points that minimise the tube objective. Returns (mids (K, 3), TubeResult,
    offsets (K, 2)). Cross-entropy search over the lateral offsets, starting at the direct curve (offsets 0) or at
    `init` (K, 2); every generation is scored in one vectorised pass on a fixed sampling of the curve, the winner
    is scored exactly."""
    p = tube_params(cfg)
    t = dict(cfg.get("tube", {}) or {})
    K = p["n_mid"] if K is None else int(K)
    iters = int(t.get("plan_iters", 6)) if iters is None else int(iters)
    pop = int(t.get("plan_population", 48)) if pop is None else int(pop)
    rng = rng or np.random.default_rng(0)
    t1, pre = np.asarray(t1, float), np.asarray(pre, float)
    chord = float(np.linalg.norm(pre - t1))
    leaf_pts = np.asarray(leaf_pts, float).reshape(-1, 3)
    leaf_rad = np.asarray(leaf_rad, float).reshape(-1)
    bd = np.full(len(leaf_pts), 1.0) if base_dist is None else np.asarray(base_dist, float)
    if len(leaf_pts):                                      # only points the swept body of any candidate path can reach
        mid = 0.5 * (t1 + pre)
        near = np.linalg.norm(leaf_pts - mid[None, :], axis=1) < 0.5 * chord + p["length"] + p["a"] + p["max_offset"]
        leaf_pts, leaf_rad, bd = leaf_pts[near], leaf_rad[near], bd[near]
    wts = leaf_weights(bd, p)

    def M(off):
        return mids_from_offsets(t1, d1, pre, off, p["start_tangent"], d2, p["end_tangent"], p["fade_out"])

    def exact(off):
        res, _, _, _ = score_mids(t1, d1, pre, R0, R1, M(off), leaf_pts, leaf_rad, cfg, bd, seen, p, d2)
        return objective(res, chord, p), res

    best_off = np.zeros((K, 2)) if init is None else np.asarray(init, float).reshape(K, 2).copy()
    best_j, best_res = exact(best_off)
    if best_res.n_touch == 0 and best_res.ok:              # the direct curve touches nothing: done
        return M(best_off), best_res, best_off

    # fixed sampling of the curve for the search
    n_s = int(np.clip(np.ceil(chord / (2.0 * p["step"])) + 1, 8, 24))
    Pb, Tb = base_curve(t1, d1, pre, mid_fractions(K), p["start_tangent"], d2, p["end_tangent"])
    e1, e2 = lateral_axes(Tb)
    Rs = path_frames(np.linspace(0.0, 1.0, n_s), R0, R1, p["turn_done"])
    # the search only needs the leaf points some allowed path can touch: those inside the body swept along the
    # direct curve, widened by the largest offset (in a dense canopy this drops most of the cloud)
    if len(leaf_pts):
        Pd, _ = base_curve(t1, d1, pre, np.linspace(0.0, 1.0, n_s), p["start_tangent"], d2, p["end_tangent"])
        mo = p["max_offset"]
        reach = intrusions(Pd, Rs, leaf_pts, leaf_rad, dict(p, a=p["a"] + mo, b=p["b"] + mo, length=p["length"] + mo)) > 0
        leaf_s, rad_s, bd_s, wts_s = leaf_pts[reach], leaf_rad[reach], bd[reach], wts[reach]
    else:
        leaf_s, rad_s, bd_s, wts_s = leaf_pts, leaf_rad, bd, wts
    m0, m1 = end_derivatives(t1, pre, d1, d2, p["start_tangent"], p["end_tangent"])
    s = mid_fractions(K)
    basis = np.stack([np.sin(np.pi * s), np.sin(2 * np.pi * s), np.sin(3 * np.pi * s)], axis=0)       # (3, K)
    env = np.sin(np.pi * s)[:, None]
    fade = fade_in(K, out=p["fade_out"] if d2 is not None else 0.0)

    def batch(offs):                                       # offs (B, K, 2) -> approximate objective (B,)
        B = len(offs)
        offs = offs * fade[None, :, None]
        mids = Pb[None] + offs[:, :, :1] * e1[None] + offs[:, :, 1:] * e2[None]
        pts = np.concatenate([np.repeat(t1[None, None, :], B, 0), mids, np.repeat(pre[None, None, :], B, 0)], axis=1)
        P, dP, ddP = curve_samples(pts, m0, n_s, m1)
        dep = intrusions(P, Rs, leaf_s, rad_s, p) if len(leaf_s) else np.zeros((B, 0))
        cost = (dep * wts_s[None, :]).sum(axis=1) if dep.shape[1] else np.zeros(B)
        mb = (dep / np.maximum(bd_s, 0.05)[None, :]).max(axis=1) if dep.shape[1] else np.zeros(B)
        sp = np.linalg.norm(dP, axis=2)
        kap = np.linalg.norm(np.cross(dP, ddP), axis=2) / np.maximum(sp, 1e-9) ** 3
        rb = 1.0 / np.maximum(kap.max(axis=1), 1e-9)
        L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(axis=1)
        un = np.zeros(B) if seen is None else 1.0 - seen(P).mean(axis=1)
        j = cost + 0.05 * mb + 0.02 * np.clip(L - chord, 0.0, None) + 0.02 * np.clip(p["min_bend_radius"] / np.maximum(rb, 1e-3) - 0.5, 0.0, None)
        # the search is guided by SOFT penalties (it can walk back into the allowed region); the hard rules are
        # applied to `feasible` - with a reserve on the curvature, which the coarse sampling under-estimates a little
        r_min = 1.25 * p["min_bend_radius"]
        j = j + 2.0 * np.clip(mb / p["max_bend"] - 1.0, 0.0, None) + 2.0 * np.clip(un - p["max_unseen"], 0.0, None) \
            + 0.3 * np.clip(r_min / np.maximum(rb, 1e-3) - 1.0, 0.0, None)
        feasible = (mb <= p["max_bend"]) & (un <= p["max_unseen"]) & (rb >= r_min)
        return j, feasible

    mean = best_off.copy()
    sigma = np.full((K, 2), float(t.get("plan_sigma", 0.02)))
    n_el = max(4, pop // 6)
    tops = [best_off.copy()]
    mode_w = np.array([1.0, 0.6, 0.3])[None, :, None]
    for _ in range(iters):
        # smooth perturbations: a few low-frequency modes along the path, so neighbouring points move together
        z = rng.normal(size=(pop, 3, 2)) * mode_w
        cand = mean[None, :, :] + np.einsum("pmc,mk->pkc", z, basis) * sigma[None, :, :] \
            + 0.15 * rng.normal(size=(pop, K, 2)) * sigma[None, :, :] * env[None, :, :]
        cand = np.clip(cand, -p["max_offset"], p["max_offset"])
        js, feas = batch(cand)
        order = np.argsort(js)
        el = cand[order[:n_el]]
        tops.append(cand[order[0]].copy())
        if feas.any():                                     # the best candidate that keeps every hard rule
            tops.append(cand[np.where(feas)[0][np.argmin(js[feas])]].copy())
        mean = 0.5 * mean + 0.5 * el.mean(axis=0)
        sigma = np.maximum(0.6 * sigma + 0.4 * el.std(axis=0), 0.004)
    tops.append(mean.copy())
    for off in tops[1:]:                                   # exact score of the generation winners and the final mean
        j, res = exact(off)
        if j < best_j:
            best_j, best_res, best_off = j, res, off.copy()
    return M(best_off), best_res, best_off
