"""Scene, field and robot basics of version 7 (fast, about 1-2 minutes): the two scenes build and share the robot, the
dense field on the raised bed, level of detail, crates, neighbour beds, vehicle drive, default posture, leaf rule.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_scene.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import pytest

from pinesim.config import PROJECT_ROOT, load_config
from pinesim.model.builder import build
from pinesim.model.builder_xgh import bed_height, bed_profile, bed_surface_z, field_layout, side_rows_layout

CFG = load_config("harvest")


@pytest.fixture(scope="module")
def models():
    return {mode: mujoco.MjModel.from_xml_path(str(build(mode, 8, CFG))) for mode in ("xgh_light", "xgh_detail")}


def _robot_collision(m):
    rows = []
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        robot = b in ("base", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
                      "wrist_3_link", "gripper_housing", "finger_left", "finger_right")
        veh = n.startswith(("chassis", "frame_", "basket")) and "_fill_" not in n
        if (robot or veh) and m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            rows.append((b, int(m.geom_type[g]), *np.round(m.geom_size[g], 5), *np.round(m.geom_pos[g], 5)))
    return sorted(rows)


def test_one_mission_only():
    names = sorted(p.stem for p in (PROJECT_ROOT / "configs").glob("*.yaml"))
    assert names == ["common", "harvest"]
    assert CFG["task"]["mode"] == "xgh_light" and CFG["task"]["eval_mode"] == "xgh_detail"
    assert CFG["harvest"]["method"] == "pluck" and CFG["approach"]["mode"] == "curved"


def test_scenes_build_and_share_the_robot(models):
    for m in models.values():
        assert m.nu >= 8 and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip_site") >= 0
    a, b = _robot_collision(models["xgh_light"]), _robot_collision(models["xgh_detail"])
    assert len(a) > 30 and a == b


def test_dense_field_layout():
    """[USER v7] 30 cm between plants in a row, the two rows shifted 15 cm along the row."""
    L = field_layout(CFG)
    assert len(L) == 60                                            # 2 x 30 plants
    rows = {}
    for p in L:
        rows.setdefault(round(p["y"], 3), []).append(p["x"])
    assert len(rows) == 2
    for xs in rows.values():
        assert np.allclose(np.diff(sorted(xs)), 0.30, atol=1e-9)
    a, b = (min(xs) for xs in rows.values())
    assert abs(abs(a - b) - 0.15) < 1e-9
    for i, p in enumerate(L):
        assert 0.0 <= np.degrees(p["tilt"]) <= 15.0 + 1e-9
        for q in L[i + 1:]:
            if np.hypot(q["x"] - p["x"], q["y"] - p["y"]) < 0.45:
                assert q["kind"] != p["kind"]                     # never next to the same plant model


def test_raised_bed_keeps_the_fruit_height(models):
    """[USER v7] shorter stalk on a raised planting bed: the corridor soil stays at z = 0, the fruit stays at about the
    height of version 6 (0.60-0.70 m)."""
    m = models["xgh_detail"]
    bed = bed_height(CFG)
    assert bed == pytest.approx(0.25)
    # [USER v7] the bed is a capsule split lengthwise: 0.70 m wide at the ground, 0.25 m high under the plant rows,
    # a little higher on the crest between them, round ends
    g = m.geom("bedsoil_main").id
    assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
    R, zc = bed_profile(CFG)
    assert m.geom_size[g][0] == pytest.approx(R, abs=1e-5) and m.geom_pos[g][2] == pytest.approx(zc, abs=1e-5)
    oy = float(CFG["field"]["row_offset_y"])
    assert bed_surface_z(CFG, oy) == pytest.approx(bed) and bed_surface_z(CFG, -oy) == pytest.approx(bed)
    assert bed < bed_surface_z(CFG, 0.0) < bed + 0.05 and bed_surface_z(CFG, 0.345) < 0.03 and bed_surface_z(CFG, 0.36) == 0.0
    assert -0.10 < zc < 0.0                                       # what shows is just under half of the capsule
    assert m.geom_contype[g] == 1                                 # the bed is solid (a dropped fruit rests on it)
    from pinesim.envs.xgh_env import XghEvalEnv
    env = XghEvalEnv("harvest", seed=1, overrides={"eval_field": {"plants_per_row": 6}})
    env._reset_state()
    env._scene_reset()
    sim = env.sim
    env.lod.set_interactive(env.lod.wanted(5, float(sim.base_pos[0])))
    zs = []
    for n in env.lod.interactive():
        p, _ = sim.field.fruit_pose(env.lod.state[n]["slot"], sim.d)
        zs.append(float(p[2]))
    assert len(zs) >= 5 and 0.55 < min(zs) and max(zs) < 0.75
    # corridor soil is not raised: the vehicle stands on z = 0
    assert abs(float(sim.vehicle_pose()[0][2])) < 0.6 and float(sim.base_pos[2]) > 0.8


def test_static_plant_equals_its_leaf_segments():
    import trimesh
    from scipy.spatial import cKDTree
    D = PROJECT_ROOT / "assets_xgh" / "plants"
    info = json.loads((D / "p3.json").read_text())
    pts = []
    for leaf in info["leaves"]:
        for s in leaf["segments"]:
            v = trimesh.load(D / "leaves" / f"{s['mesh']}.stl", force="mesh").vertices
            pts.append(v @ np.array(s["R"]).T + np.array(s["p0"]))
    st = trimesh.load(D / "p3_static.stl", force="mesh")
    d, _ = cKDTree(st.vertices).query(np.vstack(pts))
    assert d.max() < 1e-5


def test_nearest_plants_are_interactive():
    """The target and the plants next to it along the row are articulated (7 in all), every other plant is a static
    mesh."""
    from pinesim.envs.xgh_env import XghEvalEnv
    env = XghEvalEnv("harvest", seed=1, overrides={"eval_field": {"section": [20, 6]}})
    env._reset_state()
    env._scene_reset()
    lod, sim = env.lod, env.sim
    L = lod.layout
    order = sorted(range(len(L)), key=lambda n: L[n]["x"])
    t = order[24]
    w = lod.wanted(t, float(sim.base_pos[0]))
    assert t in w and len(w) == int(CFG["eval_field"]["lod"]["n_interactive"]) == 7
    pos = {n: k for k, n in enumerate(order)}
    assert max(abs(pos[n] - pos[t]) for n in w) <= 4               # neighbours along the row, both rows
    lod.set_interactive(w)
    assert sorted(lod.interactive()) == sorted(w)
    for n in w:
        assert sim.m.body_pos[lod.static_body[n]][2] < -10        # static copies hidden
    far = [n for n in range(len(L)) if n not in w][0]
    assert sim.m.body_pos[lod.static_body[far]][2] == pytest.approx(bed_height(CFG))   # static mesh on the bed


def test_crate_freeze_and_unload():
    from pinesim.envs.xgh_env import XghEvalEnv
    env = XghEvalEnv("harvest", seed=2, overrides={"eval_field": {"section": [20, 4]}})
    env._reset_state()
    env._scene_reset()
    lod, sim = env.lod, env.sim
    n = 21
    lod.set_interactive([n])
    i = lod.state[n]["slot"]
    sim.field.detach(i, sim.d)
    c, _ = sim.basket_frame(0)
    q = sim.field.slots[i]["qadr"]
    sim.d.qpos[q:q + 3] = c + np.array([0, 0, 0.02])
    sim.d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
    sim.d.qvel[sim.field.slots[i]["dadr"]:sim.field.slots[i]["dadr"] + 6] = 0
    sim.step(60)
    assert sim.basket_of(i) == 0
    sim.baskets[0]["count"] = 1
    lod._release(n)
    k = sim.field.slots[i]["kind"]
    gs = lod.fill[(0, k)][0]
    assert sim.m.geom_pos[gs[0]][2] > 0.8 and sim.m.geom_contype[gs[0]] == 1
    for b in sim.baskets:
        b["count"] = 8
    assert lod.crates_full()
    lod.unload()
    assert sim.m.geom_pos[gs[0]][2] < -10 and all(b["count"] == 0 for b in sim.baskets) and lod.unloads == 1


def test_asset_colours_and_mesh_integrity():
    s = json.loads((PROJECT_ROOT / "assets_xgh" / "summary.json").read_text())
    assert all(c["degenerate"] == 0 and not c["nan"] for c in s["mesh_checks"])
    import colorsys
    h, sat, v = colorsys.rgb_to_hsv(*s["fruit_1"]["mean_color"])
    assert 40 / 360 < h < 65 / 360                                 # yellow fruit
    h, sat, v = colorsys.rgb_to_hsv(*s["crown_1"]["mean_color"])
    assert 90 / 360 < h < 150 / 360 and v < 0.5                     # dark green crown


def test_neighbour_beds_gap_and_user_gap():
    """Edge gap = distance between the outer plant row of the harvested bed and the nearest row of the neighbour bed
    (0.70 m in version 7: the crawler tracks run between the beds)."""
    oy = float(CFG["field"]["row_offset_y"])
    lay = side_rows_layout(CFG, detail=True)
    assert lay and CFG["field"]["side_rows"]["edge_gap"] == pytest.approx(0.70)
    assert min(abs(p["y"]) for p in lay) - oy == pytest.approx(0.70, abs=1e-6)
    assert {p["side"] for p in lay} == {"L", "R"}
    cfg2 = copy.deepcopy(CFG)
    cfg2["field"]["side_rows"]["edge_gap"] = 0.90
    assert min(abs(p["y"]) for p in side_rows_layout(cfg2, detail=True)) - oy == pytest.approx(0.90, abs=1e-6)
    cfg2["field"]["side_rows"]["enabled"] = False
    assert side_rows_layout(cfg2, detail=True) == []


def test_neighbour_beds_are_static_and_do_not_collide(models):
    for m in models.values():
        side = [b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("splant_side_")]
        assert side, "neighbour-bed bodies exist"
        for b in side:
            assert m.body_jntnum[b] == 0 and m.body_mocapid[b] < 0 and m.body_weldid[b] == 0
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(side)]
        assert gs and not np.any(m.geom_contype[gs]) and not np.any(m.geom_conaffinity[gs]), "visual only"


def test_crate_drop_pattern_has_no_repeated_place():
    b = CFG["basket"]
    pat = np.array(b["drop_pattern"], float)
    il, iw, _ = b["inner_size"]
    assert np.all(np.abs(pat[:, 0]) < il / 2 - 0.05) and np.all(np.abs(pat[:, 1]) < iw / 2 - 0.05)
    d = np.linalg.norm(pat[:, None, :] - pat[None, :, :], axis=2) + np.eye(len(pat))
    assert d.min() > 0.07 and len(pat) >= int(b["capacity"])


def test_scenery_is_html_only_and_keeps_the_field_free(models):
    from pinesim.viz import scenery
    m = models["xgh_light"]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    assert not any(n.startswith(("scenery", "rock", "tree", "hut", "dome")) for n in names)
    x0, x1, y0, y1 = scenery.field_bounds(m)
    p = scenery.params(None)
    lay = scenery.layout((x0, x1, y0, y1), p, 40.0, scenery.models())
    for o in lay["rocks"] + lay["trees"] + lay["stumps"] + [lay["hut"]]:
        inside = (x0 - p["margin_ends"]) < o["x"] < (x1 + p["margin_ends"]) and (y0 - p["margin_side"]) < o["y"] < (y1 + p["margin_side"])
        assert not inside


def test_vehicle_drives_and_holds():
    from pinesim.sim import Sim
    from pinesim.vehicle import VehicleController
    sim = Sim(CFG, "xgh_light", 8)
    mujoco.mj_forward(sim.m, sim.d)
    sim.brake()
    sim.step(40)
    vc = VehicleController(sim)
    vc.drive_to(0.30)
    for _ in range(1500):
        if vc.update():
            break
        sim.step(1)
    sim.step(20)
    p, yaw = sim.vehicle_pose()
    assert abs(p[0] - 0.30) < 0.03 and abs(p[1]) < 0.02 and abs(yaw) < 0.02
    x0 = p[0]
    sim.step(100)
    assert abs(sim.vehicle_pose()[0][0] - x0) < 0.002      # holds position


@pytest.fixture(scope="module")
def light_env():
    from pinesim.envs import make_env
    env = make_env("harvest", training=False, seed=0)
    env._reset_state()
    env._scene_reset()
    return env


def test_default_posture_closed_gripper_lamp(light_env):
    env = light_env
    assert np.max(np.abs(env.sim.q_arm() - env.default_q())) < 1e-6
    assert abs(env.sim.gripper_gap() - env.cfg["gripper"]["min_opening"]) < 1e-6
    assert abs(np.linalg.norm(env.sim.tip_pos - env.sim.tcp_pos) - env.sim.tip_offset) < 1e-6
    assert env.lamp_state == "observe"


def test_leaf_uproot_ends_session_touch_does_not(light_env):
    env = light_env
    fld, d = env.sim.field, env.sim.d
    j = fld.slots[fld.active_slots()[0]]["root_qadr"][0]
    d.qpos[j[0]] = 0.6                                     # bent leaf (touched): no failure
    env._update_leaf_state()
    assert not env._leaf_uprooted() and not env.done
    d.qpos[j[0]] = 1.3                                     # beyond the uproot limit: session ends
    env._update_leaf_state()
    assert env._leaf_uprooted() and env.failure == "leaf_uprooted" and env.lamp_state == "fail"


def test_joint_speed_limits_are_the_arm_limits():
    """[USER v7] transport at the joint speed limit of the UR10e: 120 deg/s (shoulder joints), 180 deg/s (others)."""
    lim = np.degrees(np.asarray(CFG["control"]["joint_speed_max"], float))
    assert np.allclose(lim, [120, 120, 180, 180, 180, 180], atol=0.5)
    ps = CFG["policy"]
    assert all(float(ps[k]) == 1.0 for k in ("approach_speed_scale", "line_speed_scale", "retreat_speed_scale", "lift_speed_scale"))
    assert float(ps["final_speed"]) <= 0.10 + 1e-9          # only the straight last piece onto the real T2 is slow


def test_timing_with_repeated_attempts():
    from pinesim.timing import cycles_with_repeats, fruit_times, speed_ratios, summarize
    nan = float("nan")
    tg = [dict(placed=True, plant=3, t_start=10.0, t_placed=30.0, t_end=34.0, compute_s=2.0),
          dict(placed=False, plant=5, t_start=40.0, t_placed=nan, t_end=nan, compute_s=1.0),      # grasp missed
          dict(placed=True, plant=5, t_start=50.0, t_placed=75.0, t_end=79.0, compute_s=3.0),       # second attempt
          dict(placed=False, plant=7, t_start=79.0, t_placed=nan, t_end=90.0, compute_s=1.0)]       # never harvested
    assert [round(x[0], 3) for x in fruit_times(tg)] == [22.0, 28.0]
    cyc = cycles_with_repeats(tg)
    assert sorted(round(x, 3) for x in cyc) == [26.0, 43.0]        # 24 + 2 ; (10 + 29) + (1 + 3)
    s = summarize([dict(targets=tg, sim_time_s=100.0, compute_s=7.0, n_placed=2)])
    assert s["s_per_fruit"] == pytest.approx(53.5)
    r = speed_ratios({"line": [1.0, 2.09, 1.0, 1.0, 1.0, 1.57]}, [2.09, 2.09, 3.14, 3.14, 3.14, 3.14])
    assert r == {"line": 1.0}
