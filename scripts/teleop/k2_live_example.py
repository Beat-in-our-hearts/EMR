"""Paced K2 example from an eight-pose source. No robot connection."""
import json
from time import perf_counter_ns, sleep

import numpy as np

from extreme_motion_retargeting.tasks.teleop import FullBodyFrame, LocomotionTeleopRetargeter
from scripts.teleop.benchmark_k2 import OUT, stats
from scripts.teleop.locomotion import generate_synthetic_locomotion_motion


def run():
    names = ("pelvis", "spine3", "left_shoulder", "left_elbow", "left_wrist",
             "right_shoulder", "right_elbow", "right_wrist")
    rt = LocomotionTeleopRetargeter("kepler_k2", mode="full", human_model="smplx",
                                   upper_body_only=True, fps=60, ee_pos_weight=500)
    warmup = rt.warmup()
    source = generate_synthetic_locomotion_motion(num_frames=600, fps=60)
    indices = source.indices(names)
    elapsed, finish, output = [], [], []
    start = perf_counter_ns()
    for i in range(source.num_frames):
        due = start + round(i * 1e9 / source.fps)
        delay = due - perf_counter_ns()
        if delay > 0:
            sleep(delay / 1e9)
        tic = perf_counter_ns()
        # Replace this input with synchronized z-up poses from a live provider.
        frame = FullBodyFrame.from_arrays(names, source.positions[i,indices],
                                          source.rotations[i,indices], timestamp=i/source.fps)
        result = rt.step(frame)
        angles = result.dof_pos[12:].copy()
        end = perf_counter_ns()
        output.append(angles)
        elapsed.append((end-tic)/1e6)
        finish.append((end-due)/1e6)
    assert np.isfinite(output).all()
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(warmup_s=warmup, frames=len(output), first_ms=elapsed[0], steady=stats(elapsed[1:]),
                  max_finish_ms=max(finish), missed=int((np.array(finish)>1000/60).sum()))
    np.savez(OUT/"live60.npz", upper_pos=output, upper_names=rt.config.robot_config.joint_names[12:],
             elapsed_ms=elapsed, finish_ms=finish, fps=source.fps)
    (OUT/"live60.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    run()
