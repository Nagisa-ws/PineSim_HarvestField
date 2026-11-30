"""Slow end-to-end checks (about 5 minutes): episodes of the light scene with the path follower alone (no SAC):
pseudo T2 -> aligned nose line -> real T2 (Ep) from the 8 x 8 shoulder grid -> T1 (Fp) 20 cm outward through the widest
leaf gap -> curve to T1 -> straight insertion with T1 as the pivot (RCM) -> pluck about T1 -> crate.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_harvest_slow.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pinesim.envs import make_env
from pinesim.envs.harvest_env import PHASE_ID


def test_light_episode_follows_the_v7_flow():
    env = make_env("harvest", training=False, seed=797400)
    obs, info = env.reset(seed=797400)
    assert obs.shape == (63,) and env.approach_mode == "curved"
    lim = np.asarray(env.cfg["control"]["joint_speed_max"], float)
    plans, gate_final, gate_path, done, n = [], [], [], env.done, 0
    a = np.full(6, 1e-3, np.float32)                  # a (negligible) correction, so that its gate is exercised
    while not done and n < 6000:
        if env.plan is not None and getattr(env.plan, "path", None) is not None and (not plans or plans[-1] is not env.plan):
            plans.append(env.plan)
        on_final = env.phase == PHASE_ID["line"] and env._on_final_piece()
        on_path = env.phase == PHASE_ID["line"] and not on_final
        obs, r, te, tr, info = env.step(a)
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        (gate_final if on_final else gate_path if on_path else []).append(float(info["residual_gate"]))
        done = te or tr
        n += 1
    assert info["n_placed"] >= 3, (info["n_placed"], info.get("failure"), info.get("skipped"))
    assert len(plans) >= 3
    na, nh = env.cfg["band"]["grid"]
    for p in plans:
        pth = p.path
        t1, t2, pre, u1 = (np.asarray(pth[k], float) for k in ("t1", "t2", "pre", "d1"))
        assert pth["rcm"] and np.allclose(pth["pivot"], t1)       # T1 (Fp) is the pivot of the insertion
        assert 0.12 <= float(np.linalg.norm(t2 - t1)) <= env.cfg["band"]["entry_distance"] + 0.03
        assert float(np.linalg.norm(np.cross(t2 - t1, u1))) < 1e-6 and float((t2 - t1) @ u1) > 0   # T1 -> T2 = the line
        assert float(np.linalg.norm(np.cross(pre - t1, u1))) < 1e-6                                # pre-grasp on it
        assert abs(float(np.linalg.norm(pre - t2)) - env.cfg["band"]["pregrasp"]) < 1e-6
        assert float(np.asarray(pth["tangents"], float)[-1] @ u1) > 0.99      # the curve arrives along the line
        assert np.allclose(np.asarray(pth["points"], float)[-1], t1, atol=2e-3)
        assert np.asarray(pth["mids"]).shape[0] == env.cfg["tube"]["n_mid"]
        assert 0 <= p.info["cell_col"] < na and 0 <= p.info["cell_row"] < nh and p.info["n_cells_seen"] >= 1
        assert p.info["sampler"] in ("diffusion", "tube_planner", "direct")
    from pinesim.timing import rcm_summary
    rcm = rcm_summary(info["targets"])
    assert rcm["line"][0] < 15.0, rcm                             # mm: the tool axis stays on T1 during the insertion
    dmax = 1000.0 * float(env.cfg["policy"]["depth_authority"])
    assert all(abs(float(t.get("depth_offset_mm") or 0.0)) <= dmax + 1e-6 for t in info["targets"])
    assert gate_final and max(gate_final) == 0.0                  # no correction on the straight last piece
    assert gate_path and max(gate_path) > 0.5                     # the correction acts on the path
    peak = info.get("qd_peak") or {}
    for ph in ("approach", "line", "transport"):
        r_ = float(np.max(np.asarray(peak[ph]) / lim))
        assert 0.5 < r_ <= 1.05, (ph, r_)                         # transport phases run near the joint speed limit
    methods = {t["method"] for t in info["targets"] if t.get("placed")}
    assert methods <= {"pluck", "twist", "pull"} and "pluck" in methods


def test_path_is_drawn_again_on_the_way_and_disturbances_act():
    """Receding horizon + disturbances: with `replan_gain` below 0 every newly drawn curve that passes takes over, so
    the switching code runs; leaf gusts and vehicle shake are on. The episode must still bring fruit home."""
    env = make_env("harvest", training=False, seed=797401,
                   overrides={"path": {"replan_gain": -1.0}, "disturbance": {"enabled": True}})
    obs, info = env.reset(seed=797401)
    a, done, n, shaken = np.zeros(6, np.float32), env.done, 0, 0.0
    while not done and n < 6000:
        obs, r, te, tr, info = env.step(a)
        shaken = max(shaken, float(np.abs(env.sim.d.xfrc_applied[env.sim.vehicle_body]).max()))
        done = te or tr
        n += 1
    assert info["n_placed"] >= 3, (info["n_placed"], info.get("failure"), info.get("skipped"))
    assert sum(int(t.get("replans") or 0) for t in info["targets"]) >= 3
    assert sum(int(t.get("replan_switches") or 0) for t in info["targets"]) >= 1
    assert (info.get("replan_stats") or {}).get("new", 0) >= 1
    assert env.dist.enabled and env.dist.n_gusts >= 1 and shaken > 50.0       # N / N m on the vehicle body
