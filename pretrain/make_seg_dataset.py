"""Pretraining 1 (computer vision), step 1: labelled images from the simulator.

    python pretrain/make_seg_dataset.py --n 1500 --out outputs/pretrain/seg/train.npz --seed 1
    python pretrain/make_seg_dataset.py --n 200  --out outputs/pretrain/seg/val.npz   --seed 5001 --field-seed 3033

The gripper camera looks at the dense realistic field from the poses it has during a harvest: survey views, aligned
views (several nose directions and distances) and close views near T1. Every image is stored with the noise of the
camera model and its per-pixel class (background / leaf / fruit / crown) taken from the simulator's segmentation
render. Labels are used for training and metrics only.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np

from pinesim.decision import align as AL
from pinesim.envs.xgh_env import XghEvalEnv
from pinesim.vision.seg_labels import geom_classes, label_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="outputs/pretrain/seg/train.npz")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--field-seed", type=int, default=None, help="layout seed of the field (default eval_field.seed)")
    ap.add_argument("--plants-per-row", type=int, default=12)
    ap.add_argument("--size", type=int, nargs=2, default=[320, 240], help="stored image size (width height)")
    ap.add_argument("--full", action="store_true", help="also keep the 640x480 images (validation of the 3D estimates)")
    a = ap.parse_args()
    over = {"eval_field": {"plants_per_row": a.plants_per_row}}
    if a.field_seed is not None:
        over["eval_field"]["seed"] = a.field_seed
    env = XghEvalEnv("harvest", seed=a.seed, overrides=over)
    env._reset_state()
    env._scene_reset()
    sim, m, d = env.sim, env.sim.m, env.sim.d
    cls = geom_classes(m)
    rng = np.random.default_rng(a.seed)
    env.cam.rng = np.random.default_rng(a.seed + 7)
    layout = sim.meta["layout"]
    q_home = d.qpos.copy()
    vq = sim.vehicle_qadr
    bx = float(env.cfg["xgh"]["base_pos_in_vehicle"][0])
    W, H = a.size
    X, Y, kinds, full = [], [], [], []
    t0, tries = time.time(), 0
    while len(X) < a.n and tries < 20 * a.n:
        tries += 1
        # some plants already harvested (no fruit on them), as during a run
        for n_ in range(len(layout)):
            env.lod.state[n_]["fruit"] = "gone" if rng.random() < 0.25 else "on_plant"
            env.lod._show_static(n_, True)
        j = int(rng.integers(len(layout)))
        p = layout[j]
        dx = float(rng.uniform(0.80, 1.20))
        d.qpos[:] = q_home
        d.qpos[vq] = p["x"] - dx - bx
        mujoco.mj_forward(m, d)
        env.lod.set_render_window(float(sim.base_pos[0]))
        base = sim.base_pos.copy()
        kind = rng.choice(["aligned", "aligned", "close", "survey"])
        if kind == "survey":
            views = env.planner.scan_views(d.qpos.copy(), [sim.vehicle_pose()[1] + np.radians(rng.uniform(-60, 60))])
            if not views:
                continue
            q = views[0][1]
        else:
            c = np.array([p["x"], p["y"], 0.65]) + rng.normal(0, 0.03, 3)
            u = np.r_[base[:2] - c[:2], 0.0]
            u /= np.linalg.norm(u)
            nose = AL.nose_direction(u, float(rng.uniform(18, 55)), float(rng.uniform(-50, 50)))
            dist = float(rng.uniform(0.40, 0.90) if kind == "aligned" else rng.uniform(0.15, 0.40))
            q = env._aligned_q(c + 0.07 * u - nose * dist, nose)
            if q is None:
                continue
        d.qpos[sim.arm_qadr] = q
        d.qpos[sim.finger_qadr] = sim.hinge_for_gap(env.cfg["gripper"]["min_opening"] if rng.random() < 0.8
                                                    else env.cfg["gripper"]["max_opening"])
        mujoco.mj_forward(m, d)
        fr = env.cam.capture(segmentation=True)
        lab = label_image(fr["seg"], cls)
        if (lab == 2).sum() < 30 and rng.random() < 0.7:          # mostly images that show fruit
            continue
        X.append(cv2.resize(fr["rgb"], (W, H), interpolation=cv2.INTER_AREA))
        Y.append(cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST))
        kinds.append(kind)
        if a.full:
            full.append((fr["rgb"], lab, fr["depth"]))
        if len(X) % 50 == 0:
            print(f"{len(X)}/{a.n} images, {time.time() - t0:.0f} s ({(time.time() - t0) / len(X):.2f} s per image)", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if a.full:
        extra = dict(rgb_full=np.array([f[0] for f in full]), lab_full=np.array([f[1] for f in full]),
                     depth_full=np.array([f[2] for f in full]).astype(np.float16))
    np.savez_compressed(out, rgb=np.array(X), lab=np.array(Y), kind=np.array(kinds), **extra)
    Yn = np.array(Y)
    print(f"-> {out}: {len(X)} images {W}x{H}, class share "
          f"{[round(float((Yn == k).mean()), 3) for k in range(4)]}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
