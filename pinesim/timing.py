"""Per-fruit timing of an evaluation episode (version 6).

All times are ROBOT time: control steps x 20 ms of simulated motion, plus `compute_s` = the wall-clock time the
perception / decision / planning code needed on the evaluation machine (the real robot waits while it runs).

  observe_to_basket_s   start of the fruit's session (arm leaves the default / survey posture for it; for the first
                        fruit of an episode this includes the survey) -> fruit verified in the crate   [USER target < 40 s]
  cycle_s               the same + return to the default posture (= one complete session)
  s_per_fruit           (whole episode: every motion, drive, failed attempt, compute) / fruits placed
"""
from __future__ import annotations

import numpy as np


def fruit_times(targets: list) -> list:
    """[(observe_to_basket_s, cycle_s, compute_s)] of every PLACED fruit of an episode's target records."""
    out = []
    for t in targets:
        if not t.get("placed"):
            continue
        t0, tp, te, c = t.get("t_start"), t.get("t_placed"), t.get("t_end"), float(t.get("compute_s") or 0.0)
        if t0 is None or tp is None or not np.isfinite(t0) or not np.isfinite(tp):
            continue
        out.append((float(tp - t0) + c, (float(te - t0) + c) if te is not None and np.isfinite(te) else float("nan"), c))
    return out


def summarize(episodes: list) -> dict:
    """episodes: [dict(targets=[...], sim_time_s, compute_s, n_placed)] -> timing summary."""
    ft = [x for e in episodes for x in fruit_times(e.get("targets", []))]
    placed = sum(int(e.get("n_placed", 0)) for e in episodes)
    total = sum(float(e.get("sim_time_s", 0.0)) + float(e.get("compute_s", 0.0)) for e in episodes)
    o2b = np.array([x[0] for x in ft]) if ft else np.zeros(0)
    cyc = np.array([x[1] for x in ft if np.isfinite(x[1])]) if ft else np.zeros(0)
    return dict(fruits_timed=len(ft),
                observe_to_basket_s_mean=float(o2b.mean()) if len(o2b) else None,
                observe_to_basket_s_median=float(np.median(o2b)) if len(o2b) else None,
                observe_to_basket_s_max=float(o2b.max()) if len(o2b) else None,
                observe_to_basket_under_40s=float((o2b < 40.0).mean()) if len(o2b) else None,
                cycle_s_mean=float(cyc.mean()) if len(cyc) else None,
                compute_s_mean=float(np.mean([x[2] for x in ft])) if ft else None,
                s_per_fruit=float(total / placed) if placed else None,
                motion_s_total=float(sum(float(e.get("sim_time_s", 0.0)) for e in episodes)),
                compute_s_total=float(sum(float(e.get("compute_s", 0.0)) for e in episodes)))


def cycles_with_repeats(targets: list) -> list:
    """[v7] Seconds per HARVESTED fruit including an earlier failed session at the same plant (second attempt):
    robot time of every session for that plant (standby -> standby; a failed session ends when the next record
    starts) plus the computing time of those sessions. One value per fruit that reached the crate. A failed record
    that shares its start with the next one (fruit lost from view, found again in the same session) adds no time of
    its own - that time is inside the session that follows."""
    ok = lambda x: x is not None and x == x
    by_plant = {}
    for t in targets:
        if int(t.get("plant", -1)) < 0 or not ok(t.get("t_start")):
            continue
        by_plant.setdefault(int(t["plant"]), []).append(t)
    order = [t for t in targets if ok(t.get("t_start"))]          # records are written in the order they happen
    nxt = {id(t): (order[i + 1]["t_start"] if i + 1 < len(order) else t["t_start"]) for i, t in enumerate(order)}
    out = []
    for ts in by_plant.values():
        placed = [t for t in ts if t.get("placed")]
        if not placed or not ok(placed[-1].get("t_end")):
            continue
        dur = 0.0
        for t in ts:
            te = t["t_end"] if ok(t.get("t_end")) else max(nxt[id(t)], t["t_start"])
            dur += te - t["t_start"]
        out.append(float(dur + sum(float(t.get("compute_s") or 0.0) for t in ts)))
    return out


def speed_ratios(qd_peak: dict | None, joint_speed_max) -> dict:
    """[v7] Highest joint speed of every phase as a fraction of that joint's speed limit (1.0 = at the limit)."""
    import numpy as np
    lim = np.asarray(joint_speed_max, float)
    return {k: round(float(np.max(np.asarray(v, float) / lim)), 2) for k, v in (qd_peak or {}).items()}


def rcm_summary(targets: list) -> dict:
    """[v7] Distance of the RCM pivot (T1) from the tool axis over all fruits: {label: [mean, max]} in millimetres."""
    acc = {}
    for t in targets:
        for k, (m, mx) in (t.get("rcm_mm") or {}).items():
            a = acc.setdefault(k, [0.0, 0.0, 0])
            a[0] += float(m); a[1] = max(a[1], float(mx)); a[2] += 1
    return {k: [round(v[0] / max(v[2], 1), 1), round(v[1], 1)] for k, v in acc.items()}
