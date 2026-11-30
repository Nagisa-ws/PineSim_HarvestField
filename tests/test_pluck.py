"""Pluck harvest (harvest.method = pluck, the method of version 7): stem kink / tear-off rule and the method choice."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np


def test_stem_kinks_and_tears_off_when_bent():
    """Below the yield moment the stem is elastic; beyond it the bend stays (kink); beyond the plant's own angle
    (35-50 deg) the stem tears off."""
    from pinesim.envs import make_env
    env = make_env("harvest", training=False, seed=777000)
    env._reset_state()
    env._scene_reset()
    fld, d, m = env.sim.field, env.sim.d, env.sim.m
    i = fld.active_slots()[0]
    s = fld.slots[i]
    a = s["stem_qadr"][1:3]
    assert np.radians(35.0) <= s["break_bend"] <= np.radians(50.0)
    lim = fld.bend_yield / s["k_bend"]                       # elastic bend at the yield moment (rad)
    d.qpos[a] = [0.5 * lim, 0.0]
    fld.update_stems(d)
    assert np.allclose(m.qpos_spring[a], 0.0)                # elastic: no kink
    d.qpos[a] = [np.radians(20.0), 0.0]
    fld.update_stems(d)
    assert abs(m.qpos_spring[a][0] - (np.radians(20.0) - lim)) < 1e-9      # kinked: the bend stays
    assert not fld.check_break(i, d)[0]
    d.qpos[a] = [s["break_bend"] + np.radians(1.0), 0.0]
    assert fld.check_break(i, d)[0]                          # torn off
    d.qpos[a] = 0.0
    fld.arm_stem(i, d)
    assert np.allclose(m.qpos_spring[a], 0.0)                # a fresh plant has no kink


def test_harvest_method_choice(monkeypatch):
    """--harvest wins, then PINESIM_HARVEST; without a terminal (tests, scripts) the configuration decides (pluck) - no
    question is asked."""
    import io
    from pinesim.config import choose_harvest_method, load_config
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.delenv("PINESIM_HARVEST", raising=False)
    assert choose_harvest_method("pluck") == "pluck" and choose_harvest_method("twist") == "twist"
    assert choose_harvest_method(None) == load_config("harvest")["harvest"]["method"] == "pluck"
    monkeypatch.setenv("PINESIM_HARVEST", "twist")
    assert choose_harvest_method(None) == "twist" and choose_harvest_method("pluck") == "pluck"
