"""Run the realistic evaluation of the whole field section by section (resumable) and merge the results.

  python scripts/eval_sections.py run --harvest pluck --onnx models/harvest_v1.onnx --tag-prefix final   # 5 x 12 plants
  python scripts/eval_sections.py run --harvest pluck --sections 0 24 48 --tag-prefix lane1 &            # two lanes on
  python scripts/eval_sections.py run --harvest pluck --sections 12 36 --tag-prefix lane1                # two cores
  python scripts/eval_sections.py merge --tag-prefix final                                                # summary

The field (60 plants, sorted along the row) is split into consecutive sections of --size plants. Each section is a
separate run of scripts/eval.py on the SAME field, with the vehicle starting in front of the section's first plant; a
section whose result.json exists is skipped (resume after an interruption). Sections can run in parallel.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eval"
sys.path.insert(0, str(ROOT))


def run(a):
    from pinesim.config import choose_harvest_method
    harvest = choose_harvest_method(a.harvest, "harvest")          # asked once here, never by the section runs
    for k0 in a.sections:
        tag = f"{a.tag_prefix}_s{k0:03d}"
        if (OUT / tag / "result.json").exists() and not a.force:
            print("skip (done):", tag, flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "eval.py"), "--section", str(k0), str(a.size), "--tag", tag,
               "--seed", str(a.seed + k0), "--every", str(a.every), "--out-root", str(OUT.relative_to(ROOT))]
        if a.edge_gap is not None:
            cmd += ["--edge-gap", str(a.edge_gap)]
        if a.no_html:
            cmd.append("--no-html")
        cmd += ["--harvest", harvest]
        if a.onnx:
            cmd += ["--onnx", a.onnx]
        if a.video:
            cmd.append("--video")
        if a.set:
            cmd += ["--set", *a.set]
        print("run:", " ".join(cmd), flush=True)
        with open(OUT / f"{tag}.log", "w") as log:
            (OUT / tag).mkdir(parents=True, exist_ok=True)
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        print(tag, "exit", r.returncode, flush=True)


def merge(a):
    rows = []
    for d in sorted(OUT.glob(f"{a.tag_prefix}_s*")):
        f = d / "result.json"
        if f.exists():
            rows.append((d.name, json.loads(f.read_text())))
    if not rows:
        print("no sections found")
        return
    tot = Counter()
    skipped = Counter()
    for name, r in rows:
        for k in ("n_placed", "n_targets", "attempts", "grasped", "detached", "control_steps", "rl_steps",
                  "damage_events", "leaf_damage", "lod_swaps", "lod_deferred", "unloads"):
            tot[k] += int(r.get(k) or 0)
        tot["wall_s"] += float(r.get("wall_s") or 0)
        tot["sim_time_s"] += float(r.get("sim_time_s") or 0)
        tot["vehicle_travel_m"] += float(r.get("vehicle_travel_m") or 0)
        skipped.update(r.get("skipped", {}))
    from pinesim.timing import rcm_summary, summarize
    # every plant counts ONCE, in its own section: a run also reaches the last plants of the section before it and
    # the first plant of the next one, and fruits it takes there are not counted for it
    own, n_own = {}, 0
    for name, r in rows:
        sec = ((r.get("overrides") or {}).get("eval_field") or {}).get("section")
        k0, n = (int(sec[0]), int(sec[1])) if sec else (0, int(r.get("n_plants") or r["n_targets"]))
        n = min(n, int(r["n_targets"]))
        n_own += n
        got = {int(t["plant"]) for t in r.get("targets", []) if t.get("placed") and k0 <= int(t.get("plant", -1)) < k0 + n}
        fails = {}
        for t in r.get("targets", []):
            p = int(t.get("plant", -1))
            if k0 <= p < k0 + n and p not in got:
                fails[p] = t.get("failure") or "?"
        own[name] = dict(first=k0, plants=n, harvested=len(got), not_harvested={str(p): f for p, f in sorted(fails.items())},
                         not_tried=sorted(set(range(k0, k0 + n)) - got - set(fails)))
    from pinesim.timing import cycles_with_repeats
    cyc = [x for _, r in rows for x in cycles_with_repeats(r.get("targets", []))]
    peak = {}
    for _, r in rows:
        for k, v in (r.get("joint_speed_peak_over_limit") or {}).items():
            peak[k] = max(peak.get(k, 0.0), float(v))
    all_t = [t for _, r in rows for t in r.get("targets", [])]
    redraw = Counter()
    for _, r in rows:
        redraw.update(r.get("replan_stats") or {})
    rp_s = sum(float((r.get("compute_by") or {}).get("replan_parallel", 0.0)) for _, r in rows)
    dep = [float(t.get("depth_offset_mm") or 0.0) for t in all_t if t.get("grasped")]
    timing = summarize([dict(targets=r.get("targets", []), sim_time_s=r.get("sim_time_s", 0.0),
                             compute_s=r.get("compute_s", 0.0), n_placed=r.get("n_placed", 0)) for _, r in rows])
    summary = dict(sections=[dict(tag=n, plants=r["n_targets"], placed=r["n_placed"], failure=r.get("failure"),
                                  skipped=r.get("skipped"), sim_time_s=r.get("sim_time_s"), compute_s=r.get("compute_s"),
                                  s_per_fruit=(r.get("timing") or {}).get("s_per_fruit"), wall_s=r.get("wall_s")) for n, r in rows],
                   totals=dict(tot), skipped=dict(skipped),
                   row_complete=all(r.get("termination") in ("success", "row_finished_incomplete") and not
                                    (r.get("failure") in ("collision", "floor_contact", "timeout", "sim_unstable", "too_many_stops"))
                                    for _, r in rows),
                   plants=n_own, harvested=sum(o["harvested"] for o in own.values()),
                   success_percent=round(100.0 * sum(o["harvested"] for o in own.values()) / max(n_own, 1), 1),
                   by_section=own, fruits_in_crates_all_runs=int(tot["n_placed"]),
                   cycle_incl_repeats_mean_s=round(sum(cyc) / len(cyc), 1) if cyc else None,
                   cycle_incl_repeats_max_s=round(max(cyc), 1) if cyc else None,
                   cycles_under_40s=f"{sum(x < 40.0 for x in cyc)}/{len(cyc)}",
                   joint_speed_peak_over_limit=peak,
                   rcm_pivot_error_mm=rcm_summary(all_t), methods=dict(Counter(t.get("method") for t in all_t if t.get("placed"))),
                   exits=dict(Counter(t.get("exit") or "-" for t in all_t if t.get("placed"))),
                   path_redraws=dict(count=int(sum(int(t.get("replans") or 0) for t in all_t)),
                                     switched=int(sum(int(t.get("replan_switches") or 0) for t in all_t)),
                                     outcomes=dict(redraw), compute_s_each=round(rp_s / max(sum(redraw.values()), 1), 3),
                                     note="computed while the arm moves; a result is used only after its real computing time"),
                   depth_offset_mm=dict(mean_abs=round(sum(abs(x) for x in dep) / max(len(dep), 1), 2),
                                        max_abs=round(max([abs(x) for x in dep], default=0.0), 2)),
                   timing=timing, policy=rows[0][1].get("policy"))
    (OUT / f"{a.tag_prefix}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"RESULT {a.tag_prefix}: {summary['harvested']}/{summary['plants']} plants harvested ({summary['success_percent']} %), "
          f"cycle incl. repeated attempts mean {summary['cycle_incl_repeats_mean_s']} s, max {summary['cycle_incl_repeats_max_s']} s, "
          f"under 40 s: {summary['cycles_under_40s']}")
    vids = [OUT / n / "corner_camera.mp4" for n, _ in rows if (OUT / n / "corner_camera.mp4").exists()]
    if vids and not a.no_video:
        lst = OUT / f"{a.tag_prefix}_videos.txt"
        lst.write_text("".join(f"file '{v}'\n" for v in vids))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(OUT / f"{a.tag_prefix}_corner_camera.mp4")])
        print("video ->", OUT / f"{a.tag_prefix}_corner_camera.mp4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "merge"])
    ap.add_argument("--sections", type=int, nargs="*", default=list(range(0, 60, 12)))
    ap.add_argument("--size", type=int, default=12)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="configuration overrides (see eval.py)")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--harvest", choices=["twist", "pluck"], default=None, help="default: harvest.method of the config")
    ap.add_argument("--seed", type=int, default=990000)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--tag-prefix", default="final")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--edge-gap", type=float, default=None)
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--out-root", default=None)
    a = ap.parse_args()
    global OUT
    if a.out_root:
        OUT = ROOT / a.out_root
    OUT.mkdir(parents=True, exist_ok=True)
    run(a) if a.cmd == "run" else merge(a)


if __name__ == "__main__":
    main()
