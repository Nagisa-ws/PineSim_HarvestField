"""Train the residual SAC policy (one mission: dense double row, light training scene).

  python scripts/train.py                          # init: checkpoints/v6_init (v6 policy features) if present
  python scripts/train.py --timesteps 50000 --n-envs 4
  python scripts/train.py --init zero              # from scratch (comparison)
  python scripts/train.py --resume --timesteps 20000

The policy only CORRECTS the path follower: action = reference controller + gated residual. Outputs in
checkpoints/harvest/: best_model.zip + best_vecnormalize.pkl (chosen on validation episodes), final_*, train_log.csv,
eval_log.csv, init_info.json. After training: models/harvest_v<N>.onnx + .json (normalisation inside the graph,
checked against PyTorch).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pinesim.rl.train import train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=None, help="zero | <checkpoint dir>; default checkpoints/v6_init when it exists")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    res = train("harvest", out=a.out, timesteps=a.timesteps, init=a.init, resume=a.resume, n_envs=a.n_envs,
                seed=a.seed, export=not a.no_export)
    print(res)


if __name__ == "__main__":
    main()
