"""
pinesim/decision/pathgen.py
---------------------------
Who proposes the path T1 -> pre-grasp (version 7). Every proposal is a set of lateral offsets (K, 2) of the K
intermediate points from the base curve (pinesim/decision/tube.py); the TUBE rules then judge every proposal with the
leaf points the camera saw - the same rules for every sampler.

  TubePlannerSampler   stage 1, no learning: cross-entropy search on the camera's leaf points (+ the direct curve)
  DiffusionSampler     stage 2: the path diffusion model of pretraining 2 (pinesim/decision/path_diffusion.py)
                       draws `path.samples` (16) paths per candidate; when the model file is missing it falls back to
                       the tube planner and says so
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pinesim.decision import tube


class TubePlannerSampler:
    name = "tube_planner"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def propose(self, t1, d1, pre, R0, R1, leaf_pts, leaf_rad, base_dist=None, seen=None, rng=None, k: int = 16, d2=None) -> list:
        K = tube.tube_params(self.cfg)["n_mid"]
        _, _, off = tube.plan_tube_path(t1, d1, pre, R0, R1, leaf_pts, leaf_rad, self.cfg, rng=rng, base_dist=base_dist, seen=seen, d2=d2)
        out = [off]
        if np.abs(off).max() > 1e-9:
            out.append(np.zeros((K, 2)))
        return out


class StraightSampler:
    """Comparison only: the direct curve, no avoidance."""
    name = "direct"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def propose(self, t1, d1, pre, R0, R1, leaf_pts, leaf_rad, base_dist=None, seen=None, rng=None, k: int = 16, d2=None) -> list:
        return [np.zeros((tube.tube_params(self.cfg)["n_mid"], 2))]


def make_sampler(cfg: dict, log=print):
    pc = dict(cfg.get("path", {}) or {})
    kind = str(pc.get("sampler", "tube_planner"))
    if kind == "diffusion":
        from pinesim.config import PROJECT_ROOT
        f = Path(pc.get("model", "models/path_diffusion.pt"))
        f = f if f.is_absolute() else PROJECT_ROOT / f
        if f.exists():
            try:
                from pinesim.decision.path_diffusion import DiffusionSampler
                return DiffusionSampler(cfg, f)
            except Exception as e:                         # a broken model file must not stop the harvest
                log(f"[path] diffusion model {f} could not be loaded ({e}): tube planner used instead")
        else:
            log(f"[path] diffusion model {f} not found: tube planner used instead")
        return TubePlannerSampler(cfg)
    if kind == "direct":
        return StraightSampler(cfg)
    return TubePlannerSampler(cfg)
