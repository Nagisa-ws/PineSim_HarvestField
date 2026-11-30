"""Disturbances of version 7 (leaf gusts, vehicle shake): forces only while the arm works at the plant, none otherwise.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_disturbance.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pinesim.disturbance import ACTIVE, Disturbance
from pinesim.envs import make_env


def test_forces_only_while_the_arm_is_at_the_plant():
    env = make_env("harvest", training=False, seed=5, overrides={"disturbance": {"gust_rate": 5.0}})
    env.reset(seed=5)
    assert not env.dist.enabled                                   # off by default in the evaluation
    sim = env.sim
    ds = Disturbance(sim, env.cfg)
    ds.reset(enabled=True, rng=np.random.default_rng(1))
    assert "line" in ACTIVE and "transport" not in ACTIVE
    leaf, veh, dt = 0.0, 0.0, sim.dt
    dofs, _ = ds._leaf_dofs()
    assert len(dofs) > 0
    for k in range(300):
        ds.step("line", k * dt, dt)
        leaf = max(leaf, float(np.abs(sim.d.qfrc_applied[dofs]).max()))
        veh = max(veh, float(np.abs(sim.d.xfrc_applied[sim.vehicle_body]).max()))
    c = env.cfg["disturbance"]
    assert ds.n_gusts >= 1 and leaf > 0.0
    assert 0.0 < veh <= 2.0 * max(float(c["shake_force"]), float(c["shake_torque"])) + 1e-6   # clipped at 2 sigma
    for k in range(300, 400):                                     # carrying the fruit to the crate: nothing acts
        ds.step("transport", k * dt, dt)
    assert float(np.abs(sim.d.qfrc_applied[dofs]).max()) == 0.0
    assert float(np.abs(sim.d.xfrc_applied[sim.vehicle_body]).max()) < 1.0
    ds.reset(enabled=False)
    ds.step("line", 0.0, dt)
    assert float(np.abs(sim.d.xfrc_applied[sim.vehicle_body]).max()) == 0.0
