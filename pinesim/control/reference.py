"""
pinesim/control/reference.py
----------------------------
Reference (route-following) controller of the residual structure, generalised from the reference repository's
shared/harvest/reference.py (Mission 4-5) to every arm phase of the harvest:

  position : follow the active route (list of waypoints) with a look-ahead; the waypoint index only moves forward
  rotation : rotate the target orientation toward the route orientation at the look-ahead waypoint
  slowdown : translation is slowed while the actual orientation lags the requested one (wrist slower than translation)
  action   = clip(gain * error / max_delta), position and rotation norms each <= 1

The controller knows nothing about leaves: steering around leaves that are still in the way is the job of the
residual SAC correction (as in the reference project).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from pinesim.vendor.ik_solver import _quat_to_axis_angle_error
from pinesim.vendor.pose_utils import quat_angle


@dataclass
class ReferenceConfig:
    gain: float = 0.8
    lookahead: int = 2
    rot_gain: float = 0.8
    lag_free_deg: float = 8.0
    lag_span_deg: float = 25.0
    lag_min_scale: float = 0.15
    speed_scale: float = 1.0

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class Route:
    def __init__(self, wps: np.ndarray, quats: np.ndarray, name: str = ""):
        self.wps = np.asarray(wps, float).reshape(-1, 3)
        self.quats = np.asarray(quats, float).reshape(-1, 4)
        self.name = name
        self.idx = 0
        d = np.linalg.norm(np.diff(self.wps, axis=0), axis=1) if len(self.wps) > 1 else np.zeros(0)
        self.cum = np.r_[0.0, np.cumsum(d)]                 # arc length at every waypoint

    def ahead(self, i: int, dist: float) -> int:
        """Index of the first waypoint at least `dist` (m of route) beyond waypoint i (the last one at the end)."""
        j = int(np.searchsorted(self.cum, self.cum[i] + dist, side="left"))
        return min(max(j, i + 1), len(self.wps) - 1)

    @property
    def start(self):
        return self.wps[0]

    @property
    def end(self):
        return self.wps[-1]

    def advance(self, tcp: np.ndarray, window: int = 6):
        hi = min(len(self.wps), self.idx + window)
        d = np.linalg.norm(self.wps[self.idx:hi] - tcp[None, :], axis=1)
        self.idx = self.idx + int(np.argmin(d))
        return self.idx


class ReferenceController:
    def __init__(self, cfg: ReferenceConfig | None = None):
        self.cfg = cfg or ReferenceConfig()

    def act(self, tcp: np.ndarray, actual_quat: np.ndarray, target_quat: np.ndarray, route: Route,
            max_pos_delta: float, max_rot_delta: float, speed_scale: float = 1.0,
            lookahead_dist: float | None = None, tangent_lead: bool = False, cross_track_gain: float = 0.0,
            quat_target=None, lag_cfg=None) -> np.ndarray:
        """`lookahead_dist` [v7] (m of route): the target is the waypoint this far ahead instead of `lookahead`
        waypoints ahead. The hand speed of the pursuit is about gain * servo_rate * (distance to the target), so
        fast moves need a far target; on a curved route the distance is kept short (corner cutting ~ d^2 / 8R)."""
        c = self.cfg
        a = np.zeros(6)
        i = route.advance(tcp, window=6 if lookahead_dist is None else 12)
        j = min(i + c.lookahead, len(route.wps) - 1) if lookahead_dist is None else route.ahead(i, lookahead_dist)
        tgt = route.wps[j]
        if tangent_lead and lookahead_dist is not None and len(route.wps) > 1:
            # [v7] path following (straight stretch to T1 and the curved path):
            # * aim along the TANGENT at the nearest waypoint, not at a waypoint further along the curve. Aiming at
            #   a point of the curve cuts the bend: on a bend of radius R the hand settles on the radius
            #   R cos(d / R) (d = pursuit distance; d = 0.10 m, R = 0.15 m: 3 cm inside the path);
            # * sideways part of the command = (1 + cross_track_gain) x the distance from the path: the position
            #   servos are soft, a leaf pressing with 10-20 N holds the hand 1-2 cm beside the path otherwise
            #   (measured: jaw tips 22 mm from the path on average, the same at 0.25 m/s and at 0.9 m/s; 10 mm
            #   with a gain of 3).
            a_, b_ = route.wps[max(i - 1, 0)], route.wps[min(i + 1, len(route.wps) - 1)]
            t_ = b_ - a_
            nt = float(np.linalg.norm(t_))
            if nt > 1e-9:
                t_ = t_ / nt
                base = route.wps[i] + float(np.dot(tcp - route.wps[i], t_)) * t_      # foot of the hand on the tangent
                if route.cum[-1] - route.cum[i] > lookahead_dist:
                    tgt = base + float(lookahead_dist) * t_
                tgt = tgt + float(cross_track_gain) * (base - tcp)
        v = (tgt - tcp) / max_pos_delta * c.gain
        n = float(np.linalg.norm(v))
        a[:3] = v if n <= 1.0 else v / n
        a[:3] *= speed_scale * c.speed_scale
        # orientation: the one the route asks for a little ahead of the hand (not at the far position target)
        jq = j if lookahead_dist is None else min(i + c.lookahead, len(route.wps) - 1)
        q_des = route.quats[jq]
        if quat_target is not None:                 # [v7, RCM] orientation that keeps the tool axis through the pivot
            q_des = quat_target(i, jq) if callable(quat_target) else quat_target
        lag = np.degrees(quat_angle(actual_quat, q_des))
        l_free, l_span, l_min = (c.lag_free_deg, c.lag_span_deg, c.lag_min_scale) if lag_cfg is None else lag_cfg
        a[:3] *= float(np.clip(1.0 - (lag - l_free) / l_span, l_min, 1.0))
        err = _quat_to_axis_angle_error(target_quat, q_des)
        w = err / max_rot_delta * c.rot_gain
        n = float(np.linalg.norm(w))
        a[3:] = (w if n <= 1.0 else w / n) * min(1.0, speed_scale * c.speed_scale)
        return a
