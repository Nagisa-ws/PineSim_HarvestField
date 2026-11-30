"""Environment factory of the one mission of version 7: make_env("harvest", ...).

  training=True / default   XghHarvestEnv   light scene (task.mode xgh_light): primitive shapes, procedural plants
  overrides task.mode = xgh_detail -> XghEvalEnv   realistic field (the user's meshes, per-leaf articulated plants)
"""
from __future__ import annotations


def make_env(mission: str = "harvest", training: bool = True, seed: int | None = None, overrides: dict | None = None,
             level: int | None = None):
    mode = (overrides or {}).get("task", {}).get("mode")
    if mode == "xgh_detail":
        from pinesim.envs.xgh_env import XghEvalEnv
        return XghEvalEnv(mission, training=training, seed=seed, overrides=dict(overrides), level=level)
    from pinesim.envs.xgh_env import XghHarvestEnv
    return XghHarvestEnv(mission, training=training, seed=seed, overrides=overrides, level=level)
