"""K2 causal Teleop benchmark. Run from EMR with PYTHONPATH=. and taskset -c 3."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np

from extreme_motion_retargeting.tasks.teleop import FullBodyFrame, LocomotionTeleopRetargeter
from extreme_motion_retargeting.human.soma import load_motion_npz

OUT = Path("outputs/k2_teleop")
CLIPS = ("Waving_FW", "Aeroplane_FW")
HANDS = ("left_hand", "right_hand")


def stats(ms):
    ms = np.asarray(ms)
    return dict(samples=ms.size, mean_ms=float(ms.mean()), fps=float(1000/ms.mean()),
                p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()),
                above_16ms67=int((ms > 1000/60).sum()), above_33ms33=int((ms > 1000/30).sum()))


def replay(rt, frames, fps, paced=False):
    rt.reset()
    t0 = perf_counter_ns()
    steps, times, finish = [], [], []
    for i, frame in enumerate(frames):
        due = t0 + round(i * 1e9 / fps)
        if paced:
            delay = due - perf_counter_ns()
            if delay > 0:
                sleep(delay / 1e9)
        start = perf_counter_ns()
        result = rt.step(frame)
        end = perf_counter_ns()
        times.append((end-start)/1e6)
        finish.append((end-due)/1e6)
        steps.append(result)
    return steps, np.array(times), np.array(finish)


def run(kind, upper, repeats, pace):
    name = ("upper_" if upper else "full_") + kind
    dest = OUT / name
    dest.mkdir(exist_ok=True, parents=True)
    rt = LocomotionTeleopRetargeter("kepler_k2", mode="full", human_model=kind,
                                   fps=30, upper_body_only=upper, ee_pos_weight=500 if upper else 200)
    warmup = rt.warmup()
    cache = rt.compiled_cache_size
    cfg = rt.config
    names = cfg.robot_config.joint_names
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    report = dict(warmup_s=warmup, cpu=cpus, substeps=cfg.substeps,
                  ee_pos_weight=cfg.ee_pos_weight, ee_rot_weight=cfg.ee_rot_weight,
                  floor=cfg.floor_constraint, self_collision=cfg.self_collision,
                  repeats=repeats, clips={})
    samples = []
    for clip in CLIPS:
        src = Path(f"data/datasets/locomotion/100style_{kind}_bench800/{clip}.npz")
        motion = load_motion_npz(src)
        assert motion.fps == 30
        rt.calibrate_from_motion(motion)
        tracked = [f.human for f in cfg.frames if f.robot not in names[:12]] if upper else motion.joint_names
        assert not upper or len(tracked) == 8
        idx = motion.indices(tracked)
        frames = [FullBodyFrame.from_arrays(tracked, p[idx], r[idx], timestamp=t/motion.fps)
                  for t, (p,r) in enumerate(zip(motion.positions, motion.rotations, strict=True))]
        times = []
        for rep in range(repeats):
            steps, ms, _ = replay(rt, frames, motion.fps)
            times.append(ms)
            q = np.stack([s.q for s in steps])
            if not rep:
                first_q = q
            else:
                np.testing.assert_allclose(q, first_q, atol=1e-8, rtol=0)
        times = np.stack(times)
        samples.append(times[:, 1:].ravel())
        err = np.array([[s.ee_pos_error_m[h]*1000 for h in HANDS] for s in steps])
        rot = np.array([[s.ee_rot_error_deg[h] for h in HANDS] for s in steps])
        qp = np.array([s.qp_converged for s in steps])
        hit = np.array([s.converged for s in steps])
        lo, hi = rt.joint_limits
        qerr = max(0., np.max(lo-q[:,7:]), np.max(q[:,7:]-hi))
        speed = np.abs(np.diff(q[:,7:], axis=0))*motion.fps
        verr = max(0., np.max(speed-rt._v_max))
        assert np.isfinite(q).all()
        if upper:
            np.testing.assert_array_equal(np.ptp(q[:,:19],axis=0), np.zeros(19))
            assert np.all(q[:,7:19] == 0.)
        row = dict(steady=stats(times[:,1:]), first_ms=times[:,0].tolist(),
                   hand_mm=float(err.mean()), hand_p95_mm=float(np.percentile(err,95)),
                   hand_deg=float(rot.mean()), qp_success=float(qp.mean()), target_success=float(hit.mean()),
                   max_position_excess_rad=float(qerr), max_velocity_excess_rad_s=float(verr),
                   waist_range_rad=np.ptp(q[:,19:21],axis=0).tolist(),
                   upper_active=int((np.ptp(q[:,19:],axis=0)>1e-4).sum()))
        report["clips"][clip] = row
        np.savez(dest / f"{clip}.npz", q=q, upper_pos=q[:,19:], upper_names=names[12:],
                 joint_names=names, fps=motion.fps, input_names=tracked,
                 step_ms=times, wrist_mm=err, wrist_deg=rot, qp_converged=qp, target_hit=hit)
        if pace and upper and clip == CLIPS[0]:
            _, ms, finish = replay(rt, frames, motion.fps, paced=True)
            report["paced_30hz"] = dict(step=stats(ms[1:]), deadline_misses=int((finish>1000/30).sum()),
                                        max_finish_ms=float(finish.max()), frames=len(frames))
            np.savez(dest / "paced.npz", step_ms=ms, finish_ms=finish)
        print(name, clip, row, flush=True)
    assert rt.compiled_cache_size == cache
    report.update(steady=stats(np.concatenate(samples)), compiled_step_cache=cache)
    (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--include-full", action="store_true")
    parser.add_argument("--no-pace", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for upper in ([True, False] if args.include_full else [True]):
        for kind in ("soma", "smplx"):
            run(kind, upper, args.repeats, not args.no_pace)
