#!/usr/bin/env bash
# Version 7, the whole chain on one machine:
#   pretraining 1 (pixel classifier) -> pretraining 2 (path diffusion) -> SAC (light scene) -> realistic evaluation
# usage: scripts/run_all.sh [sac_steps] [n_envs]
# Steps whose result already exists are skipped (delete the file to redo a step).
set -e
cd "$(dirname "$0")/.."
STEPS=${1:-20000}
NENV=${2:-1}
export MUJOCO_GL=${MUJOCO_GL:-egl}

# ---- pretraining 1: pixel classifier (background / leaf / fruit / crown) on simulator-labelled camera images
[ -f outputs/pretrain/seg/train.npz ] || python pretrain/make_seg_dataset.py --n 1400 --out outputs/pretrain/seg/train.npz
[ -f outputs/pretrain/seg/val.npz ]   || python pretrain/make_seg_dataset.py --n 200 --out outputs/pretrain/seg/val.npz --seed 7001 --field-seed 3033
[ -f models/seg_unet.pt ]             || python pretrain/train_seg.py --epochs 8

# ---- pretraining 2: path diffusion (T1 -> pre-grasp), labels = tube planner on the true leaves
[ -f outputs/pretrain/path/train.npz ] || python pretrain/make_path_dataset.py --views 600 --out outputs/pretrain/path/train.npz --seed 1
[ -f outputs/pretrain/path/val.npz ]   || python pretrain/make_path_dataset.py --views 100 --out outputs/pretrain/path/val.npz --seed 7001 --field-seed 3033
[ -f models/path_diffusion.pt ]        || python pretrain/train_path_diffusion.py --points 8

# ---- SAC: corrects the following of the path (light scene), starts from the v6 policy features when present
[ -f checkpoints/harvest/final_model.zip ] || python scripts/train.py --timesteps "$STEPS" --n-envs "$NENV"
ONNX=$(ls models/harvest_v*.onnx 2>/dev/null | sort -V | tail -1)

# ---- realistic evaluation: the whole field in sections of 12 plants, with and without the SAC correction
python scripts/eval_sections.py run --harvest pluck --tag-prefix ref --no-html
python scripts/eval_sections.py merge --tag-prefix ref
if [ -n "$ONNX" ]; then
  python scripts/eval_sections.py run --harvest pluck --onnx "$ONNX" --tag-prefix sac --no-html
  python scripts/eval_sections.py merge --tag-prefix sac
fi
# one recorded run with the Meshcat HTML (first 12 plants)
python scripts/eval.py --harvest pluck --plants-per-row 6 --tag demo ${ONNX:+--onnx "$ONNX"}
