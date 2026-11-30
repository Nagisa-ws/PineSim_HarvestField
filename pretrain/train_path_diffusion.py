"""Pretraining 2 (path diffusion), step 2: train the model and compare it with the tube planner and the direct curve.

    python pretrain/train_path_diffusion.py --train outputs/pretrain/path/train.npz --val outputs/pretrain/path/val.npz \
        --epochs 300 --points 8 --out models/path_diffusion.pt
    python pretrain/train_path_diffusion.py --points 4 8 16        # the comparison of the number of intermediate points

Writes the model(s) and `outputs/pretrain/path/metrics.json`. The comparison is made on the validation views (another
field layout): every method proposes paths from what the CAMERA saw; the path it would use is then scored against the
TRUE leaves of the simulator.
  direct       the direct curve, no avoidance
  planner      stage-1 tube planner on the camera's leaf points
  diffusion    16 samples of the model, the best one by the tube rules on the camera's leaf points
  label        tube planner on the true leaves (what the model was trained to imitate; not available to the robot)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pinesim.config import load_config
from pinesim.decision import tube
from pinesim.decision.path_diffusion import OFFSET_UNIT, PathDiffusion, corridor_features, mirror


def resample_offsets(off: np.ndarray, K: int) -> np.ndarray:
    """Labels made with K0 intermediate points expressed with K points: the applied (faded-in) offset profile along
    the path is interpolated at the K fractions."""
    K0 = off.shape[1]
    if K == K0:
        return off
    s0 = np.r_[0.0, tube.mid_fractions(K0), 1.0]
    s1 = tube.mid_fractions(K)
    app = off * tube.fade_in(K0)[None, :, None]
    out = np.zeros((len(off), K, 2), np.float32)
    for c in range(2):
        prof = np.concatenate([np.zeros((len(off), 1)), app[:, :, c], np.zeros((len(off), 1))], axis=1)
        out[:, :, c] = np.stack([np.interp(s1, s0, p) for p in prof])
    return out / tube.fade_in(K)[None, :, None]


def evaluate(model: PathDiffusion, geo: list, cfg: dict, K: int, n_samples: int = 16, seed: int = 0) -> dict:
    """Paths chosen by each method from the camera's leaf points, scored on the TRUE leaves."""
    cfgk = dict(cfg, tube=dict(cfg["tube"], n_mid=K))
    p = tube.tube_params(cfgk)
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("direct", "planner", "diffusion", "label")}
    n_ok_samples, n_all = 0, 0
    t_dif = t_pl = 0.0
    for g in geo:
        t1, n, pre, R0, R1, d2 = g["t1"], g["n"], g["pre"], g["R0"], g["R1"], g.get("d2")
        lp, bd = g["lp"].astype(float), g["bd"].astype(float)
        lr = np.full(len(lp), float(cfg["perception"].get("leaf_point_radius", 0.015)))
        gp, gr, gb = g["gt_pts"].astype(float), g["gt_rad"].astype(float), g["gt_bd"].astype(float)

        def true_score(off):
            mids = tube.mids_from_offsets(t1, n, pre, off, p["start_tangent"], d2, p["end_tangent"], p["fade_out"])
            return tube.score_mids(t1, n, pre, R0, R1, mids, gp, gr, cfgk, gb, None, p, d2)[0]

        def cam_score(off):
            mids = tube.mids_from_offsets(t1, n, pre, off, p["start_tangent"], d2, p["end_tangent"], p["fade_out"])
            return tube.score_mids(t1, n, pre, R0, R1, mids, lp, lr, cfgk, bd, None, p, d2)[0]

        zero = np.zeros((K, 2))
        rows["direct"].append(true_score(zero))
        t = time.time()
        _, _, off_pl = tube.plan_tube_path(t1, n, pre, R0, R1, lp, lr, cfgk, rng=rng, base_dist=bd, K=K, d2=d2)
        t_pl += time.time() - t
        rows["planner"].append(true_score(off_pl))
        t = time.time()
        grid, glob = corridor_features(t1, n, pre, R0, R1, lp, p["start_tangent"], d2, p["end_tangent"])
        offs = np.clip(model.sample(grid, glob, n=n_samples, seed=int(rng.integers(1 << 30))), -p["max_offset"], p["max_offset"])
        t_dif += time.time() - t
        cs = [cam_score(o) for o in offs]
        n_ok_samples += sum(c.ok for c in cs)
        n_all += len(cs)
        chord = float(np.linalg.norm(pre - t1))
        best = int(np.argmin([tube.objective(c, chord, p) for c in cs]))
        rows["diffusion"].append(true_score(offs[best]) if cs[best].ok else None)
        _, r_lab, _ = tube.plan_tube_path(t1, n, pre, R0, R1, gp, gr, cfgk, rng=rng, base_dist=gb, K=K, iters=8, pop=64, d2=d2)
        rows["label"].append(r_lab)
    out = {}
    for k, rs in rows.items():
        got = [r for r in rs if r is not None]
        out[k] = dict(proposed=len(got) / max(len(rs), 1), passes_true_tube=float(np.mean([r.ok for r in got])) if got else 0.0,
                      true_cost_mean=float(np.mean([r.cost for r in got])) if got else None,
                      true_leaf_bend_deg_mean=float(np.degrees(np.mean([r.max_bend for r in got]))) if got else None,
                      length_cm=float(100 * np.mean([r.length for r in got])) if got else None)
    # same candidates for every method: cost relative to the direct curve
    for k in ("planner", "diffusion", "label"):
        pairs = [(r.cost, d.cost) for r, d in zip(rows[k], rows["direct"]) if r is not None]
        out[k]["true_cost_vs_direct"] = float(np.sum([a for a, _ in pairs]) / max(np.sum([b for _, b in pairs]), 1e-9)) if pairs else None
    out["diffusion"]["samples_passing_camera_tube"] = n_ok_samples / max(n_all, 1)
    out["diffusion"]["ms_per_candidate"] = 1000 * t_dif / max(len(geo), 1)
    out["planner"]["ms_per_candidate"] = 1000 * t_pl / max(len(geo), 1)
    out["n_candidates"] = len(geo)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="outputs/pretrain/path/train.npz")
    ap.add_argument("--val", default="outputs/pretrain/path/val.npz")
    ap.add_argument("--out", default="models/path_diffusion.pt")
    ap.add_argument("--points", type=int, nargs="+", default=[8], help="number(s) of intermediate points to train")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=250, help="validation candidates scored (speed)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    cfg = load_config("harvest")
    tr = np.load(a.train)
    grid, glob, off = tr["grid"], tr["glob"], tr["off"]
    g2, q2, o2 = mirror(grid, glob, off)
    grid, glob, off = np.concatenate([grid, g2]), np.concatenate([glob, q2]), np.concatenate([off, o2])
    geo = []
    gp = Path(str(a.val) + ".geo.pkl")
    if gp.exists():
        geo = pickle.load(open(gp, "rb"))[:a.max_eval]
    K_cfg = tube.tube_params(cfg)["n_mid"]
    out_dir = Path("outputs/pretrain/path")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(train_paths=int(len(off)), label_offset_rms_cm=float(100 * np.sqrt((tr["off"] ** 2).mean())),
                  label_max_offset_cm_median=float(100 * np.median(np.abs(tr["off"]).reshape(len(tr["off"]), -1).max(axis=1))),
                  label_cost_vs_direct_train=float(tr["meta"][:, 0].sum() / max(tr["meta"][:, 1].sum(), 1e-9)), models={})
    for K in a.points:
        offk = resample_offsets(off, K)
        model = PathDiffusion(K)
        opt = torch.optim.AdamW(model.net.parameters(), lr=a.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        X0 = torch.from_numpy((offk / OFFSET_UNIT).reshape(len(offk), -1).astype(np.float32))
        Gt, Qt = torch.from_numpy(grid).float(), torch.from_numpy(glob).float()
        n, t0 = len(X0), time.time()
        for ep in range(a.epochs):
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, a.batch):
                idx = perm[i:i + a.batch]
                loss = model.loss(X0[idx], Gt[idx], Qt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
            sched.step()
            if (ep + 1) % max(1, a.epochs // 6) == 0:
                print(f"K={K}: epoch {ep + 1}/{a.epochs}  loss {tot / n:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        wall = time.time() - t0
        model.net.eval()
        ev = evaluate(model, geo, cfg, K) if geo else {}
        f = Path(a.out) if K == K_cfg else Path(a.out).with_name(Path(a.out).stem + f"_k{K}.pt")
        meta = dict(K=K, epochs=a.epochs, train_paths=int(n), train_wall_s=round(wall, 1), final_loss=tot / n, validation=ev,
                    parameters=int(sum(p_.numel() for p_ in model.net.parameters())))
        model.save(f, meta=meta)
        report["models"][str(K)] = dict(file=str(f), **meta)
        print(f"K={K}: trained in {wall:.0f} s -> {f}")
        print(json.dumps(ev, indent=1))
    mf = out_dir / "metrics.json"
    if mf.exists():                        # keep the models of earlier runs (e.g. K = 8 next to the 4 / 16 comparison)
        try:
            old = json.loads(mf.read_text()).get("models", {})
            report["models"] = {**old, **report["models"]}
        except (ValueError, OSError):
            pass
    mf.write_text(json.dumps(report, indent=1))
    print("->", out_dir / "metrics.json")


if __name__ == "__main__":
    main()
