"""
pinesim/control/curved.py
-------------------------
Version 7 approach plan from ONE aligned camera view (camera estimates only, no simulator ground truth). The chain
follows the project instruction (Ep -> Fp -> RCM -> diffusion -> SAC):

  1. Ep   real T2: shoulder grid 8 x 8, cells the camera saw                      (pinesim/decision/band.py)
  2. Fp   T1, the entry point: 0.20 m outward from Ep along several directions; the line Fp -> Ep with the widest
          clearance to the leaf points wins                                        (pinesim/decision/band.py)
  3. RCM  T1 is the pivot: from the moment the jaw tips are at T1 the tool axis always passes through T1 - on the
          straight insertion T1 -> pre-grasp -> T2, while the jaws advance, and on the way out. The gripper only
          slides along its axis through that point (and swings a little about it when it is pushed aside).
  4. path the sampler (path diffusion / tube planner) proposes the curve that brings the jaw tips from the aligned
          pose to T1, ARRIVING along the line T1 -> T2 (the gripper turns to that line on the way, in the open space
          above the leaves). Every proposal is judged as the body of the gripper swept along it (tube), the insertion
          line is judged the same way, then the arm validates the whole motion (IK roll-out, contacts, clearance to
          the fruit / stalk / other fruits, advance of the open jaws).
  5. SAC  corrects the motion (pinesim/envs/harvest_env.py).

The pseudo T2 (centre of the visible shoulder) is only used to aim the camera for this view.

The result has the shape of the version 6 `HarvestPlan`: approach route = the curve to T1, line route = the straight
insertion (fast to the pre-grasp point, slow on the last piece), so the phases, the scripted grasp / pluck and the
residual interface are unchanged.
"""
from __future__ import annotations

import numpy as np

from pinesim.control.arm import mat2quat, quat2mat, tool_quat
from pinesim.control.reference import Route
from pinesim.decision import align, band, tube
from pinesim.vision.perception import shoulder_in_view, voxel_down


def insertion_line(cor, c, cfg: dict):
    """The straight RCM insertion of candidate c, T1 -> pre-grasp, judged with the tube rules (tool axis on the line).
    Returns (ok, reason, namespace(u1, R1, Pl, res))."""
    from types import SimpleNamespace
    u1 = c.approach / (np.linalg.norm(c.approach) + 1e-12)
    v = np.asarray(c.entry, float) - cor.tip0
    if float(np.linalg.norm(v)) < float(cfg["align"].get("min_stretch", 0.05)) or float(v @ cor.n) < 0.0:
        return False, "entry_behind_tip", None                 # T1 not ahead of the jaw tips: the gripper is too close
    R1 = tube.frame_from(u1, cor.R0[:, 0])
    L = float(np.linalg.norm(c.pre - c.entry))
    nl = max(2, int(np.ceil(L / cor.p["step"])) + 1)
    Pl = np.linspace(c.entry, c.pre, nl)
    res = tube.tube_score(Pl, np.repeat(u1[None, :], nl, 0), np.repeat(R1[None], nl, 0), cor.lp, cor.lr, cfg, cor.bd,
                          cor.seen, cor.p)
    ok = res.ok or res.reason == "bend"
    return ok, ("ok" if ok else "line_" + res.reason), SimpleNamespace(u1=u1, R1=R1, Pl=Pl, res=res)


def corridor(planner, fruit, view: dict, depth, leaf_pts, other_fruits, quat_ref=None, exclude=(), dbg=None,
             tip=None, tool_rot=None):
    """Everything up to the path generator, from one aligned view: the leaf points the camera saw (with their
    distance to the plant bases), the seen-free test and the ranked (Ep, Fp) candidates of the shoulder grid.
    Returns (namespace | None, reason). Used by `plan_curved` and by pretraining 2
    (pretrain/make_path_dataset.py), so the diffusion model is trained on exactly what the planner gets.
    `tip` / `tool_rot`: jaw-tip position and tool rotation of the aligned pose (default: the arm's present ones)."""
    from types import SimpleNamespace
    self = planner
    sim, cfg = self.sim, self.cfg
    dbg = {} if dbg is None else dbg
    # ---- pseudo T2 (aim of the camera): the view must be centred on the shoulder
    sh = shoulder_in_view(view, fruit)
    dbg["shoulder"] = sh
    if sh.get("window") is None or sh["n_shoulder"] < int(cfg["stargaze"].get("min_shoulder_pixels", 20)):
        return None, "no_shoulder"
    t2s = align.pseudo_t2(sh)
    tip0 = sim.tip_pos.copy() if tip is None else np.asarray(tip, float)
    Rt = sim.tcp_rot() if tool_rot is None else np.asarray(tool_rot, float)
    R0 = Rt if quat_ref is None else quat2mat(quat_ref)
    n = Rt[:, 2].copy()
    e = align.nose_line_offset(t2s, tip0, n)
    dbg.update(t2s=t2s, offset=e, nose=n, tip0=tip0)
    if float(np.linalg.norm(e)) > float(cfg["align"].get("tolerance", 0.02)):
        return None, "not_aligned"
    # ---- what the camera saw
    p = tube.tube_params(cfg)
    lp = np.asarray(leaf_pts, float).reshape(-1, 3)
    if len(lp):
        lp = lp[np.linalg.norm(lp - fruit.center[None, :], axis=1) < float(cfg["tube"].get("leaf_radius", 0.75))]
        # points on / hugging the target fruit are the target itself (as in stargaze_cam.obstacle_points)
        rel = lp - fruit.center[None, :]
        h = rel @ fruit.axis
        rad = np.linalg.norm(rel - h[:, None] * fruit.axis[None, :], axis=1)
        keep = ~((rad < fruit.radius + float(cfg["perception"].get("target_keepout", 0.025))) &
                 (h > -fruit.half_height - 0.02) & (h < fruit.half_height + 0.01))
        lp = voxel_down(lp[keep], float(cfg["tube"].get("leaf_voxel", 0.02)))
    lr = np.full(len(lp), float(cfg["perception"].get("leaf_point_radius", 0.015)))
    bed_h = float((cfg.get("field", {}).get("bed") or {}).get("height", 0.0))
    bd = tube.base_distance(lp, tube.plant_bases([fruit] + list(other_fruits), bed_h))
    lw = bd
    dmin = float(cfg["tube"].get("own_gripper_depth", 0.26))
    dep = None if depth is None else np.where(np.asarray(depth) < dmin, 0.0, np.asarray(depth))
    seen = None if dep is None else tube.seen_free_fn(view, dep, float(cfg["tube"].get("seen_tolerance", 0.02)))

    # ---- real-T2 candidates (computed ranking)
    (hp, hr), (sp, sr), (fp, fr) = self.hard_points(fruit)
    oth_p, oth_r = [], []
    for of in other_fruits:
        (p_, r_), _, _ = self.hard_points(of)
        oth_p.append(p_); oth_r.append(r_)
    oth_p, oth_r = (np.vstack(oth_p), np.concatenate(oth_r)) if oth_p else (np.zeros((0, 3)), np.zeros(0))
    # Ep: cells of the shoulder grid the camera saw; Fp: 0.20 m outward, widest clearance of the line Fp -> Ep
    cands = [c for c in band.band_candidates(fruit, view["t"], cfg, sh["X"]) if c.index not in set(exclude)]
    dbg["n_cells_seen"] = len({c.cell for c in cands})
    top = band.rank_candidates(cands, lp, lr, oth_p, oth_r, cfg)
    dbg["candidates"] = top
    fb = list(cfg.get("band", {}).get("fallback_elevations_deg") or [])
    if not top and fb:
        # hemmed in: on every standard direction the hand would touch a neighbour fruit. One more, steeper family of
        # lines (from above, over the neighbours) is tried before the fruit is given up.
        cfg_fb = dict(cfg)
        cfg_fb["band"] = dict(cfg["band"], elevations_deg=fb)
        c_fb = band.band_candidates(fruit, view["t"], cfg_fb, sh["X"])
        for c in c_fb:
            c.index += 100000
        top = band.rank_candidates([c for c in c_fb if c.index not in set(exclude)], lp, lr, oth_p, oth_r, cfg)
        dbg["candidates"], dbg["fallback_elevation"] = top, bool(top)
    if not top:
        return None, "no_candidate"

    return SimpleNamespace(sh=sh, t2s=t2s, e=e, n=n, tip0=tip0, R0=R0, p=p, lp=lp, lr=lr, bd=bd, seen=seen,
                           top=top, hp=hp, hr=hr, sp=sp, sr=sr, fp=fp, fr=fr, oth_p=oth_p, oth_r=oth_r), "ok"


def plan_curved(planner, fruit, view: dict, depth, leaf_pts, other_fruits, q_full, sampler, obstacles=None,
                exclude=(), rng=None, quat_ref=None):
    """Returns (HarvestPlan | None, reason, debug). `exclude` = indices of grid candidates that already failed.
    `q_full` / `quat_ref`: arm state and tool orientation the route starts from - the present ones, or (when the
    aligned view was taken with the gripper rolled so that the camera sits BESIDE the jaws) the same nose line with
    the jaws horizontal again; rolling about the nose line moves neither the jaw tips nor the TCP."""
    from pinesim.control.planner import HarvestPlan, LinePlan
    self = planner
    sim, chk, cfg = self.sim, self.arm.checker, self.cfg
    rng = rng or self.rng
    dbg = dict(reject={})
    why = dbg["reject"]

    def bump(k):
        why[k] = why.get(k, 0) + 1

    cor, w0 = corridor(self, fruit, view, depth, leaf_pts, other_fruits, quat_ref, exclude, dbg)
    if cor is None:
        return None, w0, dbg
    t2s, n, tip0, R0, p, lp, lr, bd, seen, top = cor.t2s, cor.n, cor.tip0, cor.R0, cor.p, cor.lp, cor.lr, cor.bd, cor.seen, cor.top
    hp, hr, sp, sr, fp, fr, oth_p, oth_r = cor.hp, cor.hr, cor.sp, cor.sr, cor.fp, cor.fr, cor.oth_p, cor.oth_r

    # ---- per candidate: the insertion line T1 -> pre-grasp, then curves aligned pose -> T1 judged as tubes
    k = int(cfg.get("path", {}).get("samples", 16))
    props, lines = [], {}
    for c in top:
        ok, w_ln, ln = insertion_line(cor, c, cfg)
        if not ok:
            bump(w_ln)
            continue
        lines[c.index] = ln
        chord = float(np.linalg.norm(c.entry - tip0))
        for off in sampler.propose(tip0, n, c.entry, R0, ln.R1, lp, lr, bd, seen, rng, k, d2=ln.u1):
            mids = tube.mids_from_offsets(tip0, n, c.entry, off, p["start_tangent"], ln.u1, p["end_tangent"], p["fade_out"])
            res, P, T, Rm = tube.score_mids(tip0, n, c.entry, R0, ln.R1, mids, lp, lr, cfg, bd, seen, p, d2=ln.u1)
            props.append((tube.objective(res, chord, p) + ln.res.cost - 0.5 * c.score, res, P, (T, Rm), c, mids))
    props.sort(key=lambda x: x[0])
    dbg["n_paths"], dbg["n_paths_ok"] = len(props), sum(x[1].ok for x in props)
    dbg["stretch"] = next(iter(lines.values())).res if lines else None
    if not lines:
        return None, (max(why, key=why.get) if why else "no_line"), dbg
    good = [x for x in props if x[1].ok]
    if not good:
        dbg["best_rejected"] = props[0][1] if props else None
        return None, "no_tube_path", dbg

    # ---- arm validation in order
    chk.sync_from(sim.d)
    q0 = np.array(q_full, float)
    q0[sim.finger_qadr] = sim.hinge_for_gap(cfg["gripper"]["min_opening"])
    quat0 = sim.tcp_quat() if quat_ref is None else np.asarray(quat_ref, float)
    tcp0 = sim.tcp_for_tip(tip0, quat0)
    am, lm = float(self.vc.get("approach_hard_margin", 0.025)), float(self.vc.get("line_hard_margin", 0.008))
    nonfinger = ~self.arm.finger_mask
    tip_minus_grip, grip_minus_tcp = sim.tip_offset - sim.grip_offset, sim.grip_offset
    hard_all = (np.vstack([hp, oth_p]), np.concatenate([hr, oth_r]))
    every = max(1, int(round(float(cfg["tube"].get("waypoint_step", 0.02)) / p["step"])))
    # A fault of the insertion line itself (the arm or the jaws would touch a fruit / the stalk on the straight way
    # in) is the same for every curve that ends at this entry: the entry is given up at once and the next
    # validations go to the other entries. Other faults (reach, contact on the curve) give an entry two chances.
    # (Before: the six validations could all be spent on curves to ONE entry whose line passed a neighbour fruit -
    # measured in the dense field as `path_hits_other_fruit: 6` although three other entries were waiting.)
    line_faults = {"path_arm_hits_fruit", "final_jaws_hit_fruit", "path_hits_other_fruit", "advance_arm_hits_fruit",
                   "advance_jaws_hit_stalk"}
    n_val = int(cfg.get("path", {}).get("max_validate", 6))
    per_entry = int(cfg.get("path", {}).get("max_fail_per_entry", 2))
    strikes: dict = {}

    def fail(c, reason):
        bump(reason)
        strikes[c.index] = strikes.get(c.index, 0) + (per_entry if reason in line_faults else 1)

    tried = 0
    for _, res, P, (T, Rm), c, mids in good:
        if tried >= n_val:
            break
        if strikes.get(c.index, 0) >= per_entry:
            continue
        tried += 1
        ln = lines[c.index]
        t1, r_ln = np.asarray(c.entry, float), ln.res
        a = ln.u1
        # approach route: the curve aligned pose -> T1 (the tool turns to the insertion line on the way)
        idx = list(range(every, len(P), every))
        if not idx or idx[-1] != len(P) - 1:
            idx.append(len(P) - 1)
        quats = [mat2quat(Rm[i]) for i in idx]
        Wp = np.array([sim.tcp_for_tip(P[i], q) for i, q in zip(idx, quats)])
        ok, q1, segs_a = chk.rollout_q(q0, Wp, quats)
        if not ok:
            fail(c, "path_ik_or_contact")
            continue
        if segs_a and chk.hard_clearance(segs_a, hard_all[0], hard_all[1]) < min(
                am, chk.hard_clearance(segs_a[:1], hard_all[0], hard_all[1]) - 0.003):
            fail(c, "path_hits_fruit_or_stalk")
            continue
        # line route: straight insertion along the line T1 -> T2, the tool axis on the line (RCM)
        quat = mat2quat(ln.R1)
        P1 = sim.tcp_for_tip(t1, quat)
        Ppre = sim.tcp_for_tip(c.pre, quat)
        P2 = sim.tcp_for_tip(c.t2, quat)
        ins = chk.waypoints(P1, Ppre)                      # fast part
        fin = chk.waypoints(Ppre, P2)                      # slow last piece
        ok, q2, segs_b = chk.rollout_q(q1, ins, [quat] * len(ins))
        if not ok:
            fail(c, "insertion_ik_or_contact")
            continue
        ok, q3, segs_f = chk.rollout_q(q2, fin, [quat] * len(fin))
        if not ok:
            fail(c, "final_ik_or_contact")
            continue
        segs_l = segs_b + segs_f
        if chk.hard_clearance(segs_l, hp, hr, nonfinger) < lm:
            fail(c, "path_arm_hits_fruit")
            continue
        if chk.hard_clearance(segs_f, fp, 0.8 * fr, self.arm.finger_mask) < 0.0:
            fail(c, "final_jaws_hit_fruit")
            continue
        if len(oth_p) and chk.hard_clearance(segs_l, oth_p, oth_r) < lm:
            fail(c, "path_hits_other_fruit")
            continue
        adv = self.advance_distance(fruit, c.t2, a, tip_minus_grip)
        P3 = P2 + a * adv
        G = P3 + a * grip_minus_tcp
        h3 = float((G - fruit.center) @ fruit.axis)
        tol, tgt = float(self.pc.get("grip_height_tol", 0.01)), float(self.pc.get("grip_height_target", 0.0))
        drop = h3 - float(np.clip(h3, tgt - tol, tgt + tol))
        P3c = P3 - fruit.axis * drop
        adv_w = chk.waypoints(P2, P3)
        if abs(drop) > 0.003:
            adv_w = np.vstack([adv_w, chk.waypoints(P3, P3c)])
        q3o = q3.copy()
        q3o[sim.finger_qadr] = sim.hinge_for_gap(cfg["gripper"]["max_opening"])
        ok, _, segs_c = chk.rollout_q(q3o, adv_w, [quat] * len(adv_w))
        if not ok:
            fail(c, "advance_ik_or_contact")
            continue
        if chk.hard_clearance(segs_c, hp, hr, nonfinger) < lm:
            fail(c, "advance_arm_hits_fruit")
            continue
        if chk.hard_clearance(segs_c, sp, sr, self.arm.finger_mask) < 0.004:
            fail(c, "advance_jaws_hit_stalk")
            continue
        intr = 0.0                                         # (v6 diagnostic: whole-arm clearance to the leaf points)
        if len(lp):
            sub = slice(None, None, max(1, len(lp) // 400))
            clr = chk.min_clearance_along((segs_a + segs_l)[::2], lp[sub], lr[sub])
            intr = float(np.sum(np.clip(0.02 - clr, 0.0, None)))
        line = LinePlan(start=P1, target=P2, quat=quat, tip_start=np.array(t1, float), tip_target=c.t2.copy(), approach=a,
                        advance_end=P3, advance=float(adv), clearance=float(c.clear_line), clear_point=float(c.clear_point),
                        elevation_deg=float(c.elevation_deg), face="band", grip_end=P3c)
        route_a = Route(np.vstack([tcp0[None, :], Wp]), [quat0] + list(quats), "approach")
        route_l = Route(np.vstack([P1[None, :], ins, fin]), [quat] * (1 + len(ins) + len(fin)), "line")
        obs = obstacles if obstacles is not None else (lp, lr)
        plan = HarvestPlan(fruit=fruit, line=line, approach=route_a, line_route=route_l,
                           opening=float(cfg["gripper"]["max_opening"]), obstacles=obs, hard=(hp, hr),
                           n_candidates=len(top), tried=tried,
                           info=dict(face="band", clearance=float(c.clear_line), rank=tried - 1, votes=0.0,
                                     elevation_deg=float(c.elevation_deg), leaf_intrusion=intr, advance=float(adv),
                                     n_feasible=1, azimuth_deg=float(c.azimuth_deg), height_frac=float(c.height_frac),
                                     tube_cost=float(res.cost), tube_max=float(res.max_intrusion),
                                     tube_bend_deg=float(np.degrees(res.max_bend)), tube_touch=int(res.n_touch),
                                     line_cost=float(r_ln.cost), line_max=float(r_ln.max_intrusion),
                                     line_bend_deg=float(np.degrees(r_ln.max_bend)), line_unseen=float(r_ln.unseen_frac),
                                     bend_radius=float(res.min_bend_radius), tube_unseen=float(res.unseen_frac),
                                     path_length=float(res.length), t1_length=float(np.linalg.norm(t1 - c.t2)),
                                     turn_deg=float(np.degrees(np.arccos(np.clip(float(n @ a), -1.0, 1.0)))),
                                     n_cells_seen=int(dbg.get("n_cells_seen", 0)), cell_row=int(c.cell[0]),
                                     cell_col=int(c.cell[1]), sampler=getattr(sampler, "name", "?"),
                                     candidate=int(c.index), n_paths=len(props), n_paths_ok=len(good)))
        Pl = np.linspace(t1, c.t2, max(2, int(np.ceil(np.linalg.norm(c.t2 - t1) / p["step"])) + 1))
        plan.path = dict(points=P, tangents=T, frames=Rm, frame0=R0, frame1=ln.R1, mids=mids, t1=np.array(t1, float),
                         pre=c.pre.copy(), pivot=np.array(t1, float), d1=a.copy(), rcm=bool(p.get("rcm", True)), line=Pl,
                         t2=c.t2.copy(), t2s=np.array(t2s, float), a=p["a"], b=p["b"], body_length=p["length"],
                         n_final=len(fin), leaf=(lp, lr, bd), candidates=np.array([x.t2 for x in top]),
                         entries=np.array([x.entry for x in top]), pre_index=1 + len(ins),
                         # jaw-tip position of every way point of the line route (insertion + last piece)
                         tip_wps=np.vstack([P1[None, :], ins, fin]) + (sim.tip_offset * a)[None, :])
        return plan, "ok", dbg
    return None, "no_feasible_route", dbg
