"""Pretraining 2 (path diffusion), step 1: example paths from the tube planner on the TRUE leaf geometry.

    python pretrain/make_path_dataset.py --views 700 --out outputs/pretrain/path/train.npz --seed 1
    python pretrain/make_path_dataset.py --views 120 --out outputs/pretrain/path/val.npz --seed 7001 --field-seed 3033

For every sample the gripper camera looks at a fruit of the dense realistic field from an aligned pose, exactly as
during a harvest (pinesim/control/curved.py: pseudo T2, T1, leaf points the camera saw, ranked real-T2 candidates).
For each candidate the tube planner then searches the best path against the simulator's TRUE leaf segments (also the
ones the camera could not see) - that path is the label. What is stored as the model's INPUT comes from the camera
only. Ground truth is used for labels and metrics, never as an input.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from pinesim.control.arm import mat2quat
from pinesim.control.curved import corridor, insertion_line
from pinesim.decision import align as AL
from pinesim.decision import tube
from pinesim.decision.path_diffusion import corridor_features
from pinesim.envs.xgh_env import XghEvalEnv
from pinesim.vision.perception import merge_fruits, shoulder_in_view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", type=int, default=700)
    ap.add_argument("--out", default="outputs/pretrain/path/train.npz")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--field-seed", type=int, default=None)
    ap.add_argument("--plants-per-row", type=int, default=12)
    ap.add_argument("--label-iters", type=int, default=8)
    ap.add_argument("--label-pop", type=int, default=64)
    ap.add_argument("--keep-geometry", type=int, default=150, help="views whose leaf points (camera and true) are "
                    "stored too, in <out>.geo.pkl: the trained model's paths are scored on them")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. tube.plan_sigma=0.03")
    a = ap.parse_args()
    over = {"eval_field": {"plants_per_row": a.plants_per_row}}
    import yaml
    for kv in a.set:
        k_, v_ = kv.split("=", 1)
        d_ = over
        for kk in k_.split(".")[:-1]:
            d_ = d_.setdefault(kk, {})
        d_[k_.split(".")[-1]] = yaml.safe_load(v_)
    if a.field_seed is not None:
        over["eval_field"]["seed"] = a.field_seed
    env = XghEvalEnv("harvest", seed=a.seed, overrides=over)
    env._reset_state()
    env._scene_reset()
    sim, m, d, cfg = env.sim, env.sim.m, env.sim.d, env.cfg
    rng = np.random.default_rng(a.seed)
    env.cam.rng = np.random.default_rng(a.seed + 7)
    layout = sim.meta["layout"]
    bed_h = float((cfg.get("field", {}).get("bed") or {}).get("height", 0.0))
    q_home = d.qpos.copy()
    vq, bx = sim.vehicle_qadr, float(cfg["xgh"]["base_pos_in_vehicle"][0])
    K = tube.tube_params(cfg)["n_mid"]
    G, Q, O, M = [], [], [], []
    geo = []                                             # geometry of the first views (metrics of the trained model)
    stats = dict(views=0, no_fruit=0, no_pose=0, no_corridor={}, labels=0, label_rejected=0)
    t0 = time.time()
    tries = 0
    while stats["views"] < a.views and tries < 6 * a.views:
        tries += 1
        # a field in the middle of the harvest: plants behind the target mostly picked, a few ahead as well
        j = int(rng.integers(len(layout)))
        env.lod.reset()                                  # every slot parked, every plant static again
        for n_ in range(len(layout)):
            gone = rng.random() < (0.7 if n_ < j else 0.08)
            env.lod.state[n_]["fruit"] = "gone" if (gone and n_ != j) else "on_plant"
            env.lod._show_static(n_, True)
        p = layout[j]
        d.qpos[vq] = p["x"] - float(rng.uniform(0.95, 1.12)) - bx
        d.qpos[sim.arm_qadr] = q_home[sim.arm_qadr]
        d.qvel[:] = 0.0
        d.ctrl[sim.arm_act] = q_home[sim.arm_qadr]
        mujoco.mj_forward(m, d)
        env.lod.set_interactive(env.lod.wanted(j, float(sim.base_pos[0])), "dataset")
        slot = env.lod.state[j]["slot"]
        if slot is None:
            continue
        mujoco.mj_forward(m, d)
        base = sim.base_pos.copy()
        c_true, _ = sim.field.fruit_pose(slot, d)
        u = np.r_[base[:2] - c_true[:2], 0.0]
        u /= np.linalg.norm(u)
        el, off = [(42, 0), (30, 25), (30, -25), (50, 0), (36, 15), (36, -15)][int(rng.integers(6))]
        nose = AL.nose_direction(u, float(el + rng.uniform(-4, 4)), float(off + rng.uniform(-6, 6)))
        t2s0 = c_true + np.array([0.0, 0.0, 0.045]) + 0.07 * u + rng.normal(0, 0.012, 3)
        tip = t2s0 - nose * float(rng.uniform(0.50, 0.65))
        side = env._row_outside(type("F", (), {"center": c_true})())
        q = env._aligned_q(tip, nose, roll="view", side=side)
        if q is None:
            stats["no_pose"] += 1
            continue
        fruit = None
        for corr in range(3):                            # aligned view; the same sideways correction as the robot makes
            d.qpos[sim.arm_qadr] = q
            d.qpos[sim.finger_qadr] = sim.hinge_for_gap(cfg["gripper"]["min_opening"])
            mujoco.mj_forward(m, d)
            per = env._perceiver()
            fr = env.cam.capture(segmentation=False)
            per.add_view(fr)
            res = per.result()
            cand = [f for f in res.fruits if np.linalg.norm(f.center - c_true) < 0.10]
            if not cand:
                fruit = None
                break
            fruit = min(cand, key=lambda f: np.linalg.norm(f.center - c_true))
            sh = shoulder_in_view(per.views[-1], fruit)
            t2s = AL.pseudo_t2(sh)
            if t2s is None:
                fruit = None
                break
            nz = sim.tcp_rot()[:, 2].copy()
            e = AL.nose_line_offset(t2s, sim.tip_pos, nz)
            if np.linalg.norm(e) <= 0.6 * float(cfg["align"].get("tolerance", 0.02)):
                break
            q = env._aligned_q(t2s - nz * float(np.linalg.norm(sim.tip_pos - t2s)), nz, roll="view", side=side)
            if q is None:
                fruit = None
                break
        if fruit is None:
            stats["no_fruit"] += 1
            continue
        others = merge_fruits([f for f in res.fruits if f is not fruit and f.n_points > 40
                               and np.linalg.norm(f.center[:2] - fruit.center[:2]) > 0.10])
        q_un = env._aligned_q(sim.tip_pos.copy(), sim.tcp_rot()[:, 2].copy(), roll="grasp")
        if q_un is None:
            stats["no_pose"] += 1
            continue
        full = d.qpos.copy()
        full[sim.arm_qadr] = q_un
        _, R_un = env.arm.ik.site_pose(full)
        cor, why = corridor(env.planner, fruit, per.views[-1], fr["depth"], res.leaf_points, others, mat2quat(R_un))
        if cor is None:
            stats["no_corridor"][why] = stats["no_corridor"].get(why, 0) + 1
            continue
        stats["views"] += 1
        # TRUE leaves (labels only): every leaf segment of the interactive plants, and where their bases are
        gt_pts, gt_rad = sim.field.leaf_points(d)
        act = [n_ for n_ in range(len(layout)) if env.lod.state[n_]["slot"] is not None]
        gt_bd = tube.base_distance(gt_pts, np.array([[layout[n_]["x"], layout[n_]["y"], bed_h] for n_ in act]))
        pp = cor.p
        for c in cor.top:
            # the curve the model learns: aligned jaw tips -> T1 (the entry point of this candidate), arriving along
            # the line T1 -> T2
            ok_ln, _, ln = insertion_line(cor, c, cfg)
            if ln is None:
                stats["label_rejected"] += 1
                continue
            R1, u1, t0_, t1_ = ln.R1, ln.u1, cor.tip0, np.asarray(c.entry, float)
            mids, r_lab, off = tube.plan_tube_path(t0_, cor.n, t1_, cor.R0, R1, gt_pts, gt_rad, cfg, rng=rng,
                                                   base_dist=gt_bd, seen=cor.seen, iters=a.label_iters, pop=a.label_pop, d2=u1)
            if not r_lab.ok:
                stats["label_rejected"] += 1
                continue
            r_dir, _, _, _ = tube.score_mids(t0_, cor.n, t1_, cor.R0, R1,
                                             tube.mids_from_offsets(t0_, cor.n, t1_, np.zeros((K, 2)), pp["start_tangent"],
                                                                    u1, pp["end_tangent"], pp["fade_out"]),
                                             gt_pts, gt_rad, cfg, gt_bd, cor.seen, pp, u1)
            grid, glob = corridor_features(t0_, cor.n, t1_, cor.R0, R1, cor.lp, pp["start_tangent"], u1, pp["end_tangent"])
            if stats["views"] <= a.keep_geometry:
                geo.append(dict(t1=t0_, n=cor.n, pre=t1_, d2=u1, R0=cor.R0, R1=R1, lp=cor.lp.astype(np.float32),
                                bd=cor.bd.astype(np.float32), gt_pts=gt_pts.astype(np.float32),
                                gt_rad=gt_rad.astype(np.float32), gt_bd=gt_bd.astype(np.float32), index=len(G)))
            G.append(grid); Q.append(glob); O.append(off.astype(np.float32))
            M.append([r_lab.cost, r_dir.cost, float(r_dir.ok), r_lab.length, float(np.linalg.norm(t1_ - t0_)),
                      c.azimuth_deg, c.height_frac, stats["views"]])
            stats["labels"] += 1
        if stats["views"] % 25 == 0:
            el = time.time() - t0
            print(f"{stats['views']}/{a.views} views, {stats['labels']} labels, {el:.0f} s ({el / stats['views']:.1f} s per view) "
                  f"skipped: {stats['no_fruit']} no fruit, {stats['no_pose']} no pose, {stats['no_corridor']}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Mn = np.array(M, np.float32)
    np.savez_compressed(out, grid=np.array(G, np.float32), glob=np.array(Q, np.float32), off=np.array(O, np.float32), meta=Mn,
                        meta_cols=np.array(["label_cost", "direct_cost", "direct_ok", "label_length", "chord", "azimuth_deg",
                                            "height_frac", "view"]))
    if geo:
        import pickle
        with open(str(out) + ".geo.pkl", "wb") as fh:
            pickle.dump(geo, fh)
    print(f"-> {out}: {len(G)} labelled paths from {stats['views']} views; label cost mean {Mn[:, 0].mean():.3f} vs direct "
          f"{Mn[:, 1].mean():.3f} (true leaves); offsets rms {np.sqrt((np.array(O) ** 2).mean()) * 100:.1f} cm; {stats}; "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
