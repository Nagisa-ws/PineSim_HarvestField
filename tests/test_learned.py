"""The three learned parts of version 7 load and do their job (about 1 minute): pixel classifier (pretraining 1), path
diffusion (pretraining 2), SAC transfer / ONNX export.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_learned.py
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import pytest

from pinesim.config import PROJECT_ROOT, load_config

CFG = load_config("harvest")
SEG = PROJECT_ROOT / "models" / "seg_unet.pt"
PATHM = PROJECT_ROOT / "models" / "path_diffusion.pt"


@pytest.mark.skipif(not SEG.exists(), reason="pretraining 1 not run (models/seg_unet.pt)")
def test_pixel_classifier_on_a_camera_image():
    """Wrist-camera image of the realistic field: the classifier's fruit / leaf pixels against the simulator labels
    (labels are used for this check only, never by the robot)."""
    from pinesim.envs.xgh_env import XghEvalEnv
    from pinesim.vision.seg_labels import geom_classes, label_image
    from pinesim.vision.segnet import load_seg_model
    env = XghEvalEnv("harvest", seed=3, overrides={"eval_field": {"plants_per_row": 6, "seed": 4242}})
    env._reset_state()
    env._scene_reset()
    sim = env.sim
    model = load_seg_model(env.cfg, log=lambda *a: None)
    assert model is not None
    views = env.planner.scan_views(sim.d.qpos.copy(), [sim.vehicle_pose()[1]])
    assert views
    sim.d.qpos[sim.arm_qadr] = views[0][1]
    mujoco.mj_forward(sim.m, sim.d)
    env.lod.set_render_window(float(sim.base_pos[0]))
    fr = env.cam.capture(segmentation=True)
    lab = label_image(fr["seg"], geom_classes(sim.m))
    fruit, leaf, crown = model.masks(fr["rgb"])
    assert fruit.shape == lab.shape
    gt_fruit, gt_leaf = lab == 2, (lab == 1) | (lab == 3)
    assert gt_fruit.sum() > 200, "the survey view shows fruit"
    iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    assert iou(fruit, gt_fruit) > 0.6
    assert iou(leaf | crown, gt_leaf) > 0.8
    # the light training scene was not in the training images: colour thresholds there
    light = copy.deepcopy(CFG)
    assert light["task"]["mode"] == "xgh_light" and load_seg_model(light, log=lambda *a: None) is None


def _corridor(rng):
    """Aligned jaw tips (viewing pose) -> entry T1, arriving along the insertion line T1 -> T2 (direction u1)."""
    from pinesim.decision import tube
    tip0 = np.array([0.0, 0.0, 0.9])
    d0 = tube._unit(np.array([1.0, 0.0, -0.3]))
    u1 = tube._unit(np.array([1.0, 0.25, -0.5]))
    t1 = tip0 + 0.30 * d0 + np.array([0.0, 0.05, -0.04])
    R0 = tube.frame_from(d0, [0.0, 1.0, 0.0])
    R1 = tube.frame_from(u1, [0.0, 1.0, 0.0])
    leaf = tip0 + rng.uniform([-0.05, -0.25, -0.25], [0.45, 0.25, 0.05], (400, 3))
    return tip0, d0, t1, R0, R1, u1, leaf, np.full(len(leaf), 0.012)


@pytest.mark.skipif(not PATHM.exists(), reason="pretraining 2 not run (models/path_diffusion.pt)")
def test_path_diffusion_proposes_paths_the_tube_can_judge():
    from pinesim.decision import tube
    from pinesim.decision.pathgen import make_sampler
    rng = np.random.default_rng(0)
    s = make_sampler(CFG, log=lambda *a: None)
    assert type(s).__name__ == "DiffusionSampler"
    tip0, d0, t1, R0, R1, u1, lp, lr = _corridor(rng)
    props = s.propose(tip0, d0, t1, R0, R1, lp, lr, rng=rng, k=16, d2=u1)
    p = tube.tube_params(CFG)
    K = p["n_mid"]
    assert len(props) >= 16 and all(np.asarray(o).shape == (K, 2) and np.all(np.isfinite(o)) for o in props)
    assert max(float(np.abs(o).max()) for o in props) < 0.12          # offsets of centimetres, not a wild path
    out = [tube.score_mids(tip0, d0, t1, R0, R1, tube.mids_from_offsets(tip0, d0, t1, np.asarray(o, float), p["start_tangent"],
                                                                         u1, p["end_tangent"], p["fade_out"]),
                           lp, lr, CFG, None, None, p, d2=u1) for o in props]
    assert all(np.isfinite(r[0].cost) for r in out)                   # every proposal gets a tube verdict
    for res, P, T, Rm in out:
        assert np.allclose(P[-1], t1, atol=2e-3) and float(T[-1] @ u1) > 0.99    # ... and arrives on the insertion line


def test_path_sampler_falls_back_without_a_model():
    from pinesim.decision.pathgen import make_sampler
    cfg = copy.deepcopy(CFG)
    cfg["path"]["model"] = "models/does_not_exist.pt"
    msgs = []
    s = make_sampler(cfg, log=msgs.append)
    assert type(s).__name__ == "TubePlannerSampler" and msgs
    cfg["path"]["sampler"] = "direct"
    assert type(make_sampler(cfg)).__name__ == "StraightSampler"


def test_v6_policy_transfer_restarts_the_correction_at_zero():
    from pinesim.rl.train import resolve_init
    if not (PROJECT_ROOT / "checkpoints/v6_init/best_model.zip").exists():
        assert resolve_init(None, "harvest") is None
        return
    t = resolve_init(None, "harvest")
    assert t["reset_residual_output"] is True and t["anchor_target"] == "zero"
    assert resolve_init("zero", "harvest") is None


def test_onnx_export_parity(tmp_path):
    from stable_baselines3 import SAC
    from pinesim.vendor.obs_layout import OBS_DIM
    from pinesim.vendor.to_onnx import export_policy_to_onnx
    from pinesim.vendor.verify_onnx import verify_onnx
    src = PROJECT_ROOT / "checkpoints/v6_init/best_model.zip"
    if not src.exists():
        pytest.skip("no checkpoint to export")
    ref = SAC.load(str(src), device="cpu")
    mean, var = np.random.default_rng(0).normal(size=OBS_DIM), np.ones(OBS_DIM) * 0.5
    p = tmp_path / "p.onnx"
    export_policy_to_onnx(ref, mean, var, 10.0, 1e-8, str(p), OBS_DIM)
    mx, mn, ok = verify_onnx(ref, mean, var, 10.0, 1e-8, str(p), OBS_DIM, tol=1e-4)
    assert ok and mx < 1e-4
