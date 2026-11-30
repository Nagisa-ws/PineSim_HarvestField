"""
pinesim/disturbance.py
----------------------
Version 7: disturbances the plan did not see - the reason the SAC layer exists (project instruction: the diffusion
model plans around what is VISIBLE and still; the SAC correction reacts to what happens during the motion).

  leaf gusts      now and then the leaves of the plants around the robot are pushed for a fraction of a second (wind,
                  a leaf springing back): a torque on every leaf joint, sized as the angle the leaf root would reach if
                  the push lasted (`gust_deg`), in one horizontal direction per gust with some scatter per leaf
  vehicle shake   the crawler is not perfectly still while the arm works: slow random pushes along / across the row
                  and roll / pitch torques on the vehicle body (`shake_force`, `shake_torque`), band-limited. The
                  braked crawler is stiff: the jaw tips move by 1-2 mm (measured), not centimetres

Both are applied as external forces (never as a change of positions), so the physics stays consistent. The robot is
not told about them: it feels them through the camera plan going stale, the tracking error and the wrist force.

Configuration: section `disturbance` (off by default for the evaluation; training uses `train_probability`).
"""
from __future__ import annotations

import mujoco
import numpy as np

# labels of the control steps during which disturbances may act (the arm is at, in or leaving the plant)
ACTIVE = ("approach", "line", "align", "open", "advance", "grasp", "regrip", "pluck", "twist", "pull", "retreat", "lift")


class Disturbance:
    def __init__(self, sim, cfg: dict, rng=None):
        self.sim, self.cfg = sim, cfg
        self.c = dict(cfg.get("disturbance", {}) or {})
        self.rng = rng or np.random.default_rng(0)
        self.enabled = bool(self.c.get("enabled", False))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, enabled: bool | None = None, rng=None):
        if enabled is not None:
            self.enabled = bool(enabled)
        if rng is not None:
            self.rng = rng
        self.gust = None                     # dict(t0, dur, dofs, tau)
        self.shake = np.zeros(4)             # filtered noise: roll torque, pitch torque, push along x, push along y
        self._dofs = np.zeros(0, int)
        self.n_gusts = 0
        self.peak_shake = 0.0
        self._clear()

    def _clear(self):
        d = self.sim.d
        if len(self._dofs):
            d.qfrc_applied[self._dofs] = 0.0
        if getattr(self.sim, "vehicle_body", -1) >= 0:
            d.xfrc_applied[self.sim.vehicle_body] = 0.0

    def _leaf_dofs(self):
        """(dof addresses, joint stiffness) of every leaf joint of the plants that are simulated right now."""
        fld, m = self.sim.field, self.sim.m
        dofs = []
        for i in fld.active_slots():
            a = fld.slots[i].get("leaf_dadr")
            if a is not None and len(a):
                dofs.append(np.asarray(a, int))
        if not dofs:
            return np.zeros(0, int), np.zeros(0)
        dofs = np.concatenate(dofs)
        return dofs, m.jnt_stiffness[m.dof_jntid[dofs]]

    # ------------------------------------------------------------------ one control step
    def step(self, label: str, t: float, dt: float):
        """Set the external forces for the NEXT control step. `label` = what the robot is doing, t = simulated time."""
        if not self.enabled:
            return
        sim, d, c, rng = self.sim, self.sim.d, self.c, self.rng
        on = label in ACTIVE
        # ---- leaf gust
        if len(self._dofs):
            d.qfrc_applied[self._dofs] = 0.0
            self._dofs = np.zeros(0, int)
        g = self.gust
        if g is not None and t >= g["t0"] + g["dur"]:
            g = self.gust = None
        if g is None and on and rng.random() < float(c.get("gust_rate", 0.6)) * dt:
            dofs, k = self._leaf_dofs()
            if len(dofs):
                amp = np.radians(float(rng.uniform(*c.get("gust_deg", [6.0, 14.0]))))
                # one push direction per gust: the same sign for the leaf joints of one axis, scattered per leaf
                w = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.4, 1.0, len(dofs)) * np.where(rng.random(len(dofs)) < 0.8, 1.0, -1.0)
                g = self.gust = dict(t0=t, dur=float(rng.uniform(*c.get("gust_seconds", [0.25, 0.6]))), dofs=dofs,
                                     tau=k * amp * w)
                self.n_gusts += 1
        if g is not None:
            s = np.sin(np.pi * np.clip((t - g["t0"]) / g["dur"], 0.0, 1.0))        # rises and falls smoothly
            ok = g["dofs"] < sim.m.nv
            d.qfrc_applied[g["dofs"][ok]] = g["tau"][ok] * s
            self._dofs = g["dofs"][ok]
        # ---- vehicle shake (band-limited noise)
        if getattr(sim, "vehicle_body", -1) >= 0:
            tau_c = float(c.get("shake_seconds", 0.25))
            a = float(np.exp(-dt / max(tau_c, 1e-3)))
            self.shake = a * self.shake + np.sqrt(1.0 - a * a) * rng.normal(size=4)
            tq, fh = float(c.get("shake_torque", 0.0)), float(c.get("shake_force", 0.0))
            # clipped at 2 sigma: the braked crawler on firm ground answers a push linearly up to about 1000 N
            # (2 mm at the jaw tips, measured) and slides beyond; a torque above about 1000 N m rocks it
            x = np.clip(self.shake, -2.0, 2.0) if on else np.zeros(4)
            d.xfrc_applied[sim.vehicle_body] = [fh * x[2], fh * x[3], 0.0, tq * x[0], tq * x[1], 0.0]
            self.peak_shake = max(self.peak_shake, float(np.abs(x).max()))
