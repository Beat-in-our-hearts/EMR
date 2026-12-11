"""Evaluate parkour runs (:mod:`emr.eval.parkour`).

The honest metrics come first: penetration of the robot's dense visual meshes (posed with MuJoCo, not the
solver's point sets), terrain edges inside the links, penetration between frames, semantic contact (same terrain
patch as the human, near its anchor, sole / palm aligned), wrong-face contacts, sole tilt and coverage, stance
drift, the foot's turn from the pelvis heading, the planned footholds (slope anchors turned towards the fall line,
foot anchors on walls), the smoothness of the trajectory (joint accelerations, velocity reversals, root
acceleration), the touch-down snapping of the soles and palms (peak acceleration and jerk around a touch-down and
its jump against the approach, beside the scaled human's own) and the human-versus-terrain misfit of the clip. Body
tracking against the scaled human (root position and rotation, the 21 body vertices, the share of frames in which the
robot is stuck more than 25 cm behind, and the continuity of the root from frame to frame: largest step, largest step
against the human's, frozen frames), capsule self-collision, joint limits and the solve speed follow; they need the
robot's own model, and ``--honest-only`` leaves them out.

Each ``--run NAME=DIR`` is a directory of :class:`~emr.tasks.parkour.ParkourResult` files
(``scripts/retarget/parkour.py``); the human clip of each result is reloaded from its metadata (under ``--data``,
default ``$EMR_PARKOUR_DIR`` or the data layout). ``--clips`` takes file stems or clip names without the dataset
prefix and suffix (``PKO010_斜面跑酷_04``); ``heldout`` stands for :data:`HELDOUT_CLIPS`. Writes
``<out>/metrics.json`` (per run: per-clip metrics and the pooled summary,
:func:`~emr.eval.parkour.summarize`) and ``<out>/metrics.md`` (tables per run). Paths are
relative to the outputs root (``EMR_OUTPUTS_DIR``, default ``outputs/``) unless absolute.

Examples::

    uv run python scripts/eval/parkour.py --run g1=parkour/unitree_g1 --run rp1=parkour/roboparty_rp1 \\
        --out parkour/eval
    uv run python scripts/eval/parkour.py --run g1=parkour/heldout/unitree_g1 --clips heldout --honest-only \\
        --out parkour/eval_heldout
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Five clips of the slope, ramp and combined courses kept out of tuning (none of them is one of the ten showcase
# clips): a 40 deg ramp onto a trapezoid with a hand on its top, a vault over a trapezoid with a 45 deg ramp, the
# slope run (five slopes stepped on), a vault over a high trapezoid, the combined run (five slopes, boxes, hands)
HELDOUT_CLIPS = (
    "PKO008_梯形越障_斜坡_01",
    "PKO009_梯形越障_高斜坡_13",
    "PKO010_斜面跑酷_02",
    "PKO012_梯形越障_高_01",
    "PKO015_组合跑_04",
)
PENETRATION = (
    ("frames", "frames", "{:.0f}"),
    ("pen_mesh_max_mm", "mesh pen max mm", "{:.1f}"),
    ("pen_mesh_p99_mm", "mesh pen p99 mm", "{:.1f}"),
    ("pen_frames_pct_5mm", "frames >5 mm %", "{:.1f}"),
    ("pen_frames_pct_10mm", "frames >10 mm %", "{:.1f}"),
    ("pen_frames_pct_20mm", "frames >20 mm %", "{:.1f}"),
    ("pen_mutual_max_mm", "mutual pen max mm", "{:.1f}"),
    ("pen_swept_max_mm", "swept pen max mm", "{:.1f}"),
    ("_deepest_link", "deepest link", "{}"),
)
TRACKING = (
    ("root_pos_err_p95_mm", "root pos err p95 mm", "{:.0f}"),
    ("root_pos_err_max_mm", "root pos err max mm", "{:.0f}"),
    ("stuck_frames_pct", "stuck frames %", "{:.1f}"),
    ("root_step_max_mm", "root step max mm", "{:.0f}"),
    ("root_step_ratio_max", "root step / human max", "{:.2f}"),
    ("root_offset_step_max_mm", "root offset step max mm", "{:.0f}"),
    ("frozen_frames", "frozen frames", "{:.0f}"),
    ("root_rot_err_p95_deg", "root rot err p95 deg", "{:.1f}"),
    ("body_mpjpe_mm", "body MPJPE mm", "{:.0f}"),
    ("self_frames_pct", "self-collision %", "{:.1f}"),
    ("limit_frames_pct", "limit %", "{:.1f}"),
    ("solve_fps", "solve FPS", "{:.0f}"),
)
JITTER = (
    ("accel_rms_rads2", "joint accel RMS rad/s2", "{:.1f}"),
    ("ddq_p95_dps2", "joint accel p95 deg/s2", "{:.0f}"),
    ("ddq_max_dps2", "joint accel max deg/s2", "{:.0f}"),
    ("vel_flip_frames_pct", "velocity reversal frames %", "{:.1f}"),
    ("root_accel_p95_ms2", "root accel p95 m/s2", "{:.1f}"),
    ("refine_reverted_frames", "refine frames not fully kept", "{:.0f}"),
)
FOOTHOLD = (
    ("slope_foot_anchors", "slope foot anchors", "{:.0f}"),
    ("slope_foot_turn_max_deg", "slope anchor turn max deg", "{:.0f}"),
    ("slope_foot_turn_over_45deg_anchors", "slope anchors turned >45 deg", "{:.0f}"),
    ("wall_foot_anchors", "foot anchors on walls", "{:.0f}"),
    ("foot_pelvis_yaw_slope_p90_deg", "foot vs pelvis yaw slope p90 deg", "{:.0f}"),
    ("foot_pelvis_yaw_slope_max_deg", "foot vs pelvis yaw slope max deg", "{:.0f}"),
    ("foot_pelvis_yaw_flat_p90_deg", "foot vs pelvis yaw flat p90 deg", "{:.0f}"),
)
CONTACT = (
    ("semantic_foot_contact_acc_pct", "foot semantic contact %", "{:.1f}"),
    ("semantic_hand_contact_acc_pct", "hand semantic contact %", "{:.1f}"),
    ("wrong_face_foot_pct", "foot wrong face %", "{:.1f}"),
    ("wrong_face_foot_other_patch_pct", "foot on another patch %", "{:.1f}"),
    ("wrong_face_foot_steep_face_pct", "foot on a steep face %", "{:.1f}"),
    ("wrong_face_hand_pct", "hand wrong face %", "{:.1f}"),
    ("wrong_face_hand_other_patch_pct", "hand on another patch %", "{:.1f}"),
    ("wrong_face_hand_steep_face_pct", "hand on a steep face %", "{:.1f}"),
    ("foot_anchor_err_p50_mm", "foot anchor err p50 mm", "{:.0f}"),
    ("hand_anchor_err_p50_mm", "hand anchor err p50 mm", "{:.0f}"),
    ("relocated_anchors", "anchors re-homed", "{:.0f}"),
)
SNAPPING = (
    ("td_foot_touchdowns", "foot touch-downs", "{:.0f}"),
    ("td_foot_accel_p95_ms2", "foot td accel p95 m/s2", "{:.1f}"),
    ("td_foot_accel_max_ms2", "foot td accel max m/s2", "{:.1f}"),
    ("td_foot_jerk_p95_ms3", "foot td jerk p95 m/s3", "{:.0f}"),
    ("td_foot_snap_ratio_p95", "foot snap ratio p95", "{:.2f}"),
    ("td_foot_snap_ratio_max", "foot snap ratio max", "{:.2f}"),
    ("td_foot_vs_human_p50", "foot td accel / human p50", "{:.2f}"),
    ("td_foot_vs_human_p95", "foot td accel / human p95", "{:.2f}"),
    ("td_foot_peak_lead_p50", "foot td peak frames before contact p50", "{:.0f}"),
    ("human_td_foot_peak_lead_p50", "human foot td peak frames before p50", "{:.0f}"),
    ("human_td_foot_accel_p95_ms2", "human foot td accel p95 m/s2", "{:.1f}"),
    ("human_td_foot_jerk_p95_ms3", "human foot td jerk p95 m/s3", "{:.0f}"),
    ("human_td_foot_snap_ratio_p95", "human foot snap ratio p95", "{:.2f}"),
    ("lo_foot_accel_p95_ms2", "foot lift-off accel p95 m/s2", "{:.1f}"),
    ("td_hand_touchdowns", "hand touch-downs", "{:.0f}"),
    ("td_hand_accel_p95_ms2", "hand td accel p95 m/s2", "{:.1f}"),
    ("td_hand_accel_max_ms2", "hand td accel max m/s2", "{:.1f}"),
    ("td_hand_jerk_p95_ms3", "hand td jerk p95 m/s3", "{:.0f}"),
    ("td_hand_snap_ratio_p95", "hand snap ratio p95", "{:.2f}"),
    ("td_hand_vs_human_p50", "hand td accel / human p50", "{:.2f}"),
    ("td_hand_peak_lead_p50", "hand td peak frames before contact p50", "{:.0f}"),
    ("human_td_hand_accel_p95_ms2", "human hand td accel p95 m/s2", "{:.1f}"),
    ("human_td_hand_jerk_p95_ms3", "human hand td jerk p95 m/s3", "{:.0f}"),
    ("human_td_hand_snap_ratio_p95", "human hand snap ratio p95", "{:.2f}"),
)
SOLE = (
    ("sole_tilt_flat_p50_deg", "sole tilt flat p50 deg", "{:.1f}"),
    ("sole_tilt_slope_p50_deg", "sole tilt slope p50 deg", "{:.1f}"),
    ("sole_tilt_slope_p90_deg", "sole tilt slope p90 deg", "{:.1f}"),
    ("sole_coverage_flat_pct", "sole coverage flat %", "{:.0f}"),
    ("sole_coverage_slope_pct", "sole coverage slope %", "{:.0f}"),
    ("sole_gap_p90_mm", "sole gap p90 mm", "{:.0f}"),
    ("stance_drift_p95_mm", "stance drift p95 mm", "{:.0f}"),
    ("stance_yaw_drift_p95_deg", "stance yaw drift p95 deg", "{:.1f}"),
    ("foot_ang_vel_p99_dps", "foot ang vel p99 deg/s", "{:.0f}"),
    ("human_terrain_misfit_slope_p50_mm", "human misfit slope p50 mm", "{:.0f}"),
    ("human_terrain_misfit_slope_pct_3cm", "human slope stance >3 cm deep %", "{:.0f}"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR: a run directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--clips", nargs="*", default=None, help="only these clips (file stems or clip names; heldout: HELDOUT_CLIPS)"
    )
    ap.add_argument("--data", default=None, help="parkour clip root (default $EMR_PARKOUR_DIR or the data layout)")
    ap.add_argument(
        "--honest-only", action="store_true", help="skip body tracking, self-collision and limits (no solver is built)"
    )
    return ap.parse_args(argv)


def _path(p: str) -> Path:
    from emr import paths

    return Path(p) if Path(p).is_absolute() else paths.OUTPUTS_DIR / p


def _cell(v: Any, fmt: str) -> str:
    return "-" if v is None else fmt.format(v)


def _selected(stem: str, clips: list[str] | None) -> bool:
    """Whether a result file is asked for: its stem, or its clip name between the dataset prefix and ``_Sk..``."""
    if clips is None:
        return True
    clips = [n for c in clips for n in (HELDOUT_CLIPS if c == "heldout" else (c,))]
    return any(stem == c or re.search(rf"(^|_){re.escape(c)}(_Sk|$)", stem) for c in clips)


def evaluate_run(run_dir: Path, clips: list[str] | None, data: str | None, tracking: bool = True) -> dict[str, Any]:
    """Per-clip metrics and their summary of the results in ``run_dir`` (with ``tracking``: one retargeter per
    robot for body tracking, self-collision and joint limits)."""
    from emr.datasets.parc_ms import clip_from_meta
    from emr.eval.parkour import honest_metrics, robot_checks, summarize, tracking_metrics
    from emr.tasks.parkour import ParkourResult, ParkourRetargeter

    files = sorted(f for f in run_dir.glob("*.npz") if _selected(f.stem, clips))
    engines: dict[tuple[str, bool], Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for f in files:
        res = ParkourResult.load(f)
        clip = clip_from_meta(res.meta["human_meta"], data)
        row: dict[str, Any] = {"task": clip.task}
        if abs(clip.motion.fps - res.fps) > 1e-6:
            clip = clip.resample(res.fps)
        if tracking:
            # body tracking, self-collision and joint limits with the robot's own model and body vertices (of the
            # robot's registered config: they do not depend on the solver that made the result)
            key = (res.robot, bool(res.meta.get("self_collision", True)))
            if key not in engines:
                engines[key] = ParkourRetargeter(res.robot, self_collision=key[1], refine=False)
            row.update(robot_checks(res, engines[key]))
            row.update(tracking_metrics(res, clip, engines[key]))
            row["solve_fps"] = res.timing.get("fps")
        reverted = (res.meta.get("refine") or {}).get("reverted_frames")  # the solver's own record
        if reverted is not None:
            row["refine_reverted_frames"] = int(reverted)
        t0 = time.perf_counter()
        row.update(honest_metrics(res, clip))
        row["eval_s"] = time.perf_counter() - t0
        rows[f.stem] = row
        print(
            f"  {f.stem}: mesh pen max {row['pen_mesh_max_mm']:.1f} mm, mutual {row['pen_mutual_max_mm']:.1f} mm, "
            f"swept {row['pen_swept_max_mm']:.1f} mm, joint accel RMS {row['accel_rms_rads2']:.1f} rad/s2, "
            f"reversal frames {row['vel_flip_frames_pct']:.1f} %, foot touch-down jerk p95 "
            f"{_cell(row.get('td_foot_jerk_p95_ms3'), '{:.0f}')} m/s3 / snap ratio p95 "
            f"{_cell(row.get('td_foot_snap_ratio_p95'), '{:.2f}')} ({row['eval_s']:.1f} s)",
            flush=True,
        )
    skip = (
        "effectors",
        "honest_effectors",
        "task",
        "worst",
        "root_worst",
        "step_worst",
        "jitter_worst",
        "foothold_worst",
        "snap_worst",
        "human_snap_worst",
        "anchor_relocations",
        "human_terrain_misfit",
        "eval_s",
    )
    summary = summarize([{k: v for k, v in r.items() if k not in skip} for r in rows.values()])
    return {"clips": rows, "summary": summary}


def _table(title: str, columns: tuple[tuple[str, str, str], ...], rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [f"### {title}", "", "| clip | " + " | ".join(c[1] for c in columns) + " |"]
    lines.append("|---" * (len(columns) + 1) + "|")
    for clip, m in rows:
        deepest = next(iter(m.get("per_link_pen_max_mm") or {}), None)
        m = {**m, "_deepest_link": deepest}
        lines.append(f"| {clip} | " + " | ".join(_cell(m.get(k), fmt) for k, _, fmt in columns) + " |")
    return [*lines, ""]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env

    configure_jax_env()
    from emr import paths

    paths.use_relative_warning_paths()
    runs = dict(r.split("=", 1) for r in args.run)
    out = _path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    lines = [
        "# Parkour retargeting evaluation",
        "",
        "Honest metrics: the robot is its dense visual meshes posed with MuJoCo; a contact counts only on the",
        "human's terrain patch, near its anchor, with the sole or palm aligned (a stub hand: its side or its end).",
        "Body tracking is measured against the human scaled with the course.",
        "",
    ]
    for name, d in runs.items():
        print(f"{name}: {d}", flush=True)
        report[name] = {"dir": d, **evaluate_run(_path(d), args.clips, args.data, tracking=not args.honest_only)}
        rows = [*report[name]["clips"].items(), ("**all (pooled)**", report[name]["summary"])]
        lines += [f"## {name} (`{d}`)", ""]
        lines += _table("Penetration (dense visual meshes, terrain edges in links, between frames)", PENETRATION, rows)
        lines += _table("Smoothness (joint accelerations and velocity reversals)", JITTER, rows)
        lines += _table(
            "Footholds (planned anchors: slope turns, walls; the robot's foot against its pelvis heading)",
            FOOTHOLD,
            rows,
        )
        lines += _table("Contact (same patch, within 5 cm of the anchor, normal within 10 deg)", CONTACT, rows)
        lines += _table(
            "Touch-down / snapping (sole and palm centres around the contacts; human: ankles and wrists)",
            SNAPPING,
            rows,
        )
        lines += _table("Sole alignment, stance motion and the clip's own misfit with its terrain", SOLE, rows)
        if not args.honest_only:
            lines += _table(
                "Body tracking against the scaled human (stuck: pelvis more than 25 cm off)", TRACKING, rows
            )
    paths.check_relative(report)
    (out / "metrics.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {paths.show_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
