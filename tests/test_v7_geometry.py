"""Version 7 geometry: aiming the camera, shoulder grid (Ep) and entry point (Fp), RCM, tube (pure functions, no
simulator)."""
from types import SimpleNamespace

import numpy as np
import pytest

from pinesim.decision import align, band, tube
from pinesim.vision.camera import Intrinsics

CFG = {"align": {"tip_distance": 0.50, "tip_distance_max": 0.85},
       "band": {}, "tube": {}}


def make_view(cam_pos, fwd, up=(0, 0, 1.0)):
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    f = 240.0 / np.tan(np.radians(29.0))
    return dict(R=np.column_stack([right, down, fwd]), t=np.asarray(cam_pos, float), intr=Intrinsics(f, f, 320.0, 240.0, 640, 480))


def fruit(center=(0.0, 0.0, 0.65), r=0.07, hh=0.09):
    c = np.asarray(center, float)
    return SimpleNamespace(center=c, radius=r, half_height=hh, axis=np.array([0.0, 0.0, 1.0]), top_z=c[2] + hh, bottom_z=c[2] - hh)


# ----------------------------------------------------------------------------- aiming the camera
def test_aligned_tip_never_comes_closer_than_before():
    t2s = np.array([1.0, 0.1, 0.68])
    n = align.nose_direction([-1.0, 0.0], 30.0)
    assert n[0] > 0 and n[2] < 0 and abs(np.linalg.norm(n) - 1) < 1e-9
    for tip_now in ([0.2, 0.0, 1.0], [0.75, 0.1, 0.8]):
        tip, d = align.aligned_tip(t2s, n, np.array(tip_now), CFG)
        d_now = np.linalg.norm(np.array(tip_now) - t2s)
        assert d >= min(d_now, 0.85) - 1e-9 and d >= 0.50 - 1e-9
        assert np.linalg.norm(align.nose_line_offset(t2s, tip, n)) < 1e-9          # the nose line passes through it


def test_pseudo_t2_is_a_surface_point_at_the_window_centre():
    us, vs = np.meshgrid(np.arange(100, 160), np.arange(200, 240))
    us, vs = us.ravel(), vs.ravel()
    X = np.stack([us * 0.001, vs * 0.001, np.full(len(us), 0.5)], axis=1)
    sh = dict(us=us, vs=vs, X=X, window=(100.0, 200.0, 160.0, 240.0))
    p = align.pseudo_t2(sh)
    assert np.allclose(p, [0.130, 0.220, 0.5], atol=0.004)


# ----------------------------------------------------------------------------- Ep (real T2) and Fp (T1)
def test_shoulder_grid_is_8_by_8_and_entry_is_20_cm_out_on_the_same_line():
    """[PDF] Ep: 8 x 8 grid of the shoulder (to 92.5 % of the fruit height); Fp: 0.20 m outward from Ep; the
    pre-grasp point lies on the line Fp -> Ep."""
    f = fruit()
    cam = np.array([-0.6, 0.0, 0.95])
    fr, az = band.grid_cells(CFG)
    assert len(fr) == 8 and len(az) == 8 and fr.min() > 0.50 and fr.max() < 0.925 and abs(az).max() < 60.0
    cs = band.band_candidates(f, cam, CFG)
    assert len({c.cell for c in cs}) == 64
    for c in cs:
        assert 0.50 <= c.height_frac <= 0.925 and abs(c.azimuth_deg) <= 60.0
        assert 0.0 <= (c.t2 - f.center)[2] <= f.half_height
        assert abs(np.linalg.norm(c.entry - c.t2) - 0.20) < 1e-9 and abs(np.linalg.norm(c.pre - c.t2) - 0.07) < 1e-9
        u = (c.t2 - c.entry) / 0.20
        assert np.allclose(u, c.approach, atol=1e-9) and np.allclose(np.cross(c.pre - c.entry, u), 0.0, atol=1e-9)
        rad = c.t2[:2] - f.center[:2]
        assert rad[0] < 0.0                                                        # on the camera's half
        assert np.dot(c.approach[:2], rad) < 0 and c.approach[2] < 0               # toward the fruit axis, diving
    hi = [c for c in cs if c.height_frac > 0.86]
    lo = [c for c in cs if c.height_frac < 0.60]
    assert min(c.elevation_deg for c in hi) > min(c.elevation_deg for c in lo)     # entered steeply under the crown
    assert len({c.index for c in cs}) == len(cs)                                   # stable, unique candidate numbers


def test_only_cells_the_camera_saw_are_grip_candidates():
    f = fruit()
    cam = np.array([-0.6, 0.0, 0.95])
    every = band.band_candidates(f, cam, CFG)
    left = np.array([c.t2 for c in every if c.azimuth_deg < 0])                    # the camera saw the left half only
    seen = np.repeat(left, 3, axis=0)
    cs = band.band_candidates(f, cam, CFG, seen_pts=seen)
    assert cs and all(c.azimuth_deg < 0 and c.n_seen >= 2 for c in cs)
    assert len({c.cell for c in cs}) == 32
    assert band.band_candidates(f, cam, CFG, seen_pts=np.zeros((0, 3))) == []


def test_entry_point_is_taken_where_the_leaf_gap_is_widest():
    """[PDF] the line Fp -> Ep with the largest clearance to the leaf points wins; lines passing another fruit are
    dropped; the candidates kept are not neighbours of each other."""
    f = fruit()
    cam = np.array([-0.6, 0.0, 0.95])
    cs = band.band_candidates(f, cam, CFG)
    left = [c for c in cs if c.azimuth_deg < -1]
    leaf = np.vstack([0.5 * (c.entry + c.t2) for c in left])                       # leaves across every left line
    top = band.rank_candidates(cs, leaf, np.full(len(leaf), 0.015), np.zeros((0, 3)), np.zeros(0), CFG)
    assert len(top) == 4 and all(c.azimuth_deg >= 0 for c in top)
    assert top[0].clear_line >= max(c.clear_line for c in left) and top[0].clear_line > 0.03
    for i, a_ in enumerate(top):
        for b_ in top[i + 1:]:
            assert np.linalg.norm(a_.t2 - b_.t2) >= 0.035 - 1e-9 or abs(a_.elevation_deg - b_.elevation_deg) >= 12.0
    c0 = top[0]
    other = (0.5 * (c0.entry + c0.t2))[None, :]
    top2 = band.rank_candidates(band.band_candidates(f, cam, CFG), leaf, np.full(len(leaf), 0.015), other, np.array([0.07]), CFG)
    assert all(np.linalg.norm(c.t2 - c0.t2) > 1e-6 or abs(c.elevation_deg - c0.elevation_deg) > 1.0 for c in top2)


# ----------------------------------------------------------------------------- RCM
def test_rcm_frames_keep_the_tool_axis_on_the_pivot():
    """[PDF] RCM: the tool axis of every pose passes through T1; sliding along the axis and swinging about T1 are
    the only motions."""
    piv = np.array([0.0, 0.0, 0.8])
    d1 = np.array([1.0, 0.0, -0.5]) / np.linalg.norm([1.0, 0.0, -0.5])
    rng = np.random.default_rng(0)
    P = piv + d1 * np.linspace(0.0, 0.2, 21)[:, None] + np.r_[np.zeros((1, 3)), rng.normal(0, 0.01, (20, 3))]
    R = tube.rcm_frames(P, piv, d1, [0.0, 1.0, 0.0])
    assert R.shape == (21, 3, 3) and np.allclose(R[0][:, 2], d1)                   # at the pivot: the arrival direction
    for Pi, Ri in zip(P[1:], R[1:]):
        assert np.allclose(Ri.T @ Ri, np.eye(3), atol=1e-9) and abs(np.linalg.det(Ri) - 1.0) < 1e-9
        assert tube.rcm_error(Pi, Ri[:, 2], piv) < 1e-9                            # the axis passes through T1
        assert abs(Ri[2, 0]) < 1e-9 and Ri[1, 0] > 0                               # jaw axis horizontal, on the hint's side
    Rb = tube.rcm_frames(np.stack([P, P + 0.01]), piv, d1, [0.0, 1.0, 0.0])        # batches of paths
    assert Rb.shape == (2, 21, 3, 3) and np.allclose(Rb[0], R)
    assert abs(tube.rcm_error(piv + np.array([0.1, 0.0, 0.0]), [1.0, 0.0, 0.0], piv + np.array([0.0, 0.02, 0.0])) - 0.02) < 1e-12


def test_curve_to_t1_arrives_along_the_insertion_line():
    """The path of the diffusion model ends AT T1 moving along the line T1 -> T2, whatever its offsets are."""
    t0, n = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    t1 = np.array([0.35, 0.05, 0.85])
    u1 = np.array([0.6, 0.3, -0.5]); u1 /= np.linalg.norm(u1)
    p = tube.tube_params(CFG)
    rng = np.random.default_rng(1)
    for off in (np.zeros((8, 2)), rng.normal(0, 0.02, (8, 2))):
        mids = tube.mids_from_offsets(t0, n, t1, off, p["start_tangent"], u1, p["end_tangent"], p["fade_out"])
        P, T, frac = tube.smooth_path(t0, mids, t1, n, u1, p["step"], p["start_tangent"], p["end_tangent"])
        assert np.allclose(P[0], t0) and np.allclose(P[-1], t1, atol=1e-6)
        assert T[0] @ n > 0.995 and T[-1] @ u1 > 0.995
        back = tube.offsets_from_mids(t0, n, t1, mids, p["start_tangent"], u1, p["end_tangent"], p["fade_out"])
        assert np.allclose(back[1:-1], off[1:-1], atol=1e-6)
    assert tube.fade_in(8, out=0.25)[-1] < 0.6 < tube.fade_in(8)[-1]               # sideways offsets fade away before T1


# ----------------------------------------------------------------------------- tube
T1, D1 = np.array([0.0, 0.0, 0.8]), np.array([1.0, 0.0, 0.0])
PRE = np.array([0.2, 0.0, 0.8])
R0 = tube.frame_from(D1, [0.0, 1.0, 0.0])              # jaw axis along +y, thickness along z
ZERO = np.zeros((8, 2))


def score(off, leaf, rad=None, R1=None, **kw):
    leaf = np.asarray(leaf, float).reshape(-1, 3)
    rad = np.full(len(leaf), 0.015) if rad is None else rad
    mids = tube.mids_from_offsets(T1, D1, PRE, off)
    return tube.score_mids(T1, D1, PRE, R0, R0 if R1 is None else R1, mids, leaf, rad, CFG, **kw)


def test_free_path_scores_zero_and_is_sampled_every_centimetre():
    res, P, T, Rm = score(ZERO, np.zeros((0, 3)))
    assert res.ok and res.cost == 0.0 and abs(res.length - 0.2) < 1e-3
    assert np.allclose(np.linalg.norm(np.diff(P, axis=0), axis=1), 0.01, atol=1e-3)
    assert np.allclose(P[0], T1) and np.allclose(P[-1], PRE) and np.allclose(T[0], D1, atol=1e-6)
    assert len(Rm) == len(P) and np.allclose(Rm[0], R0) and np.allclose(Rm[-1], R0)


def test_leaf_on_the_centre_line_counts_and_is_rejected_near_its_plant_base():
    leaf = [[0.1, 0.0, 0.8]]
    far, _, _, _ = score(ZERO, leaf, base_dist=np.array([0.40]))
    near, _, _, _ = score(ZERO, leaf, base_dist=np.array([0.10]))
    assert far.max_intrusion > 0.04 and abs(far.max_intrusion - near.max_intrusion) < 1e-9
    assert far.ok and np.degrees(far.max_bend) < 17.0            # a leaf tip far from its base gives way
    assert not near.ok and near.reason == "leaf_bend"            # the same depth 10 cm from the base tears the leaf
    assert near.cost > 2.5 * far.cost                            # ... and weighs three times as much


def test_tube_is_flat_like_the_gripper_and_follows_its_roll():
    side = [[0.1, 0.09, 0.8]]       # 9 cm to the side: inside the 18.8 cm wide jaws
    above = [[0.1, 0.0, 0.89]]      # 9 cm above: clear of the 6 cm thick jaws
    assert score(ZERO, side)[0].cost > 0.0 and score(ZERO, above)[0].cost == 0.0
    rolled = tube.frame_from(D1, [0.0, 1.0, 0.0]) @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mids = tube.mids_from_offsets(T1, D1, PRE, ZERO)
    r_side, _, _, _ = tube.score_mids(T1, D1, PRE, rolled, rolled, mids, np.array(side), np.array([0.015]), CFG)
    r_above, _, _, _ = tube.score_mids(T1, D1, PRE, rolled, rolled, mids, np.array(above), np.array([0.015]), CFG)
    assert r_side.cost == 0.0 and r_above.cost > 0.0             # jaws vertical: the tube stands on edge


def test_gripper_body_behind_the_tip_is_part_of_the_tube():
    behind = [[-0.10, 0.0, 0.8]]    # 10 cm behind T1 on the nose line: the gripper body is there at the start
    ahead = [[0.26, 0.0, 0.8]]      # 6 cm beyond the pre-grasp point: nothing of the gripper gets there
    assert score(ZERO, behind)[0].cost > 0.0 and score(ZERO, ahead)[0].cost == 0.0


def test_orientation_turns_to_the_approach_direction_before_the_end():
    R1 = tube.frame_from([np.cos(0.6), np.sin(0.6), 0.0], R0[:, 0])
    res, P, T, Rm = score(ZERO, np.zeros((0, 3)), R1=R1)
    assert np.allclose(Rm[0], R0) and np.allclose(Rm[-1], R1, atol=1e-9)
    ang = [np.degrees(np.arccos(np.clip(Rm[i][:, 2] @ R1[:, 2], -1, 1))) for i in range(len(Rm))]
    assert all(a >= b - 1e-9 for a, b in zip(ang[:-1], ang[1:]))             # turns one way, evenly
    assert ang[int(0.9 * (len(Rm) - 1))] < 1e-3


def test_planner_bends_around_an_obstacle_on_the_direct_curve():
    # pre-grasp point 20 cm above the nose line; a leaf under the direct curve that neither the first nor the last
    # gripper pose covers: the direct curve brushes it with the gripper body, climbing a little earlier clears it
    pre = np.array([0.25, 0.0, 1.0])
    leaf = np.array([[0.17, 0.0, 0.84], [0.17, 0.03, 0.84], [0.17, -0.03, 0.84]])
    rad = np.full(len(leaf), 0.015)
    direct, _, _, _ = tube.score_mids(T1, D1, pre, R0, R0, tube.mids_from_offsets(T1, D1, pre, ZERO), leaf, rad, CFG)
    assert direct.cost > 0.02
    mids, res, off = tube.plan_tube_path(T1, D1, pre, R0, R0, leaf, rad, CFG, rng=np.random.default_rng(3), iters=10, pop=64)
    assert res.ok and res.cost < 0.2 * direct.cost
    assert np.abs(off).max() > 0.01            # it left the direct curve
    assert np.allclose(tube.offsets_from_mids(T1, D1, pre, mids), off, atol=1e-9)
    assert res.min_bend_radius >= 0.05


def test_sharp_bend_is_rejected():
    off = np.zeros((8, 2)); off[3] = [0.0, 0.09]; off[4] = [0.0, -0.09]
    res = score(off, np.zeros((0, 3)))[0]
    assert not res.ok and res.reason == "bend" and res.min_bend_radius < 0.05


def test_unseen_space_is_rejected():
    seen = lambda X: X[..., 0] < 0.15          # the last quarter of the path lies behind a surface
    res = score(ZERO, np.zeros((0, 3)), seen=seen)[0]
    assert not res.ok and res.reason == "unseen" and res.unseen_frac > 0.10


def test_plant_bases_and_weights():
    f = fruit(center=(1.0, 0.2, 0.65))
    b = tube.plant_bases([f], bed_height=0.25)
    assert np.allclose(b, [[1.0, 0.2, 0.25]])
    p = tube.tube_params(CFG)
    w = tube.leaf_weights(tube.base_distance(np.array([[1.0, 0.2, 0.30], [1.0, 0.2, 0.75], [1.0, 0.5, 0.25]]), b), p)
    assert abs(w[0] - 3.0) < 1e-9 and abs(w[1] - 1.0) < 1e-9 and abs(w[2] - 1.0) < 1e-9


def test_fast_search_score_agrees_with_the_exact_score():
    rng = np.random.default_rng(0)
    leaf = np.array([0.1, 0.0, 0.8]) + rng.normal(0, 0.04, size=(40, 3))
    rad = np.full(len(leaf), 0.015)
    exact = [score(o, leaf)[0].cost for o in (ZERO, np.full((8, 2), 0.02))]
    assert exact[0] > 0 and exact[1] > 0
    mids, res, off = tube.plan_tube_path(T1, D1, PRE, R0, R0, leaf, rad, CFG, rng=np.random.default_rng(1))
    assert res.cost <= min(exact) + 1e-9       # the planner never returns something worse than the direct curve


def test_entry_is_dropped_when_the_gripper_body_would_touch_a_neighbour_fruit():
    """The line Fp -> Ep may clear a neighbour fruit while the 19 cm wide hand on it does not."""
    from pinesim.decision.band import body_clearance
    A, B = np.array([[0.0, 0.0, 0.5]]), np.array([[0.2, 0.0, 0.5]])
    side = np.array([[0.1, 0.15, 0.5]])                              # 15 cm beside the line, fruit radius 6 cm
    assert abs(float(body_clearance(A, B, side, [0.06], CFG)[0]) - (0.15 - 0.094 - 0.06)) < 1e-9
    above = np.array([[0.1, 0.0, 0.62]])                             # 12 cm above: the hand is flat, it passes
    assert abs(float(body_clearance(A, B, above, [0.06], CFG)[0]) - (0.12 - 0.030 - 0.06)) < 1e-9
    behind = np.array([[-0.25, 0.0, 0.5]])                           # behind the body (20 cm long) by 5 cm
    assert abs(float(body_clearance(A, B, behind, [0.02], CFG)[0]) - (0.05 - 0.02)) < 1e-9
    assert float(body_clearance(A, B, np.zeros((0, 3)), [], CFG)[0]) == 1.0


def test_cycle_time_counts_a_repeated_attempt_once():
    from pinesim.timing import cycles_with_repeats
    nan = float("nan")
    tg = [dict(plant=0, t_start=0.0, t_end=nan, placed=False, compute_s=3.0),      # grasp miss, hand back at standby ...
          dict(plant=0, t_start=11.0, t_end=26.0, placed=True, compute_s=9.0),     # ... second attempt takes the fruit
          dict(plant=1, t_start=26.0, t_end=nan, placed=False, compute_s=2.0),     # lost from view, same session goes on
          dict(plant=1, t_start=26.0, t_end=55.0, placed=True, compute_s=8.0),
          dict(plant=2, t_start=55.0, t_end=nan, placed=False, compute_s=1.0)]     # never harvested: no cycle
    assert cycles_with_repeats(tg) == [26.0 + 12.0, 29.0 + 10.0]
