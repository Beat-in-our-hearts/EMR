"""PARC humanoid kinematics, the PARC MS reader and the parkour clip loader (the real clips only when present)."""

from __future__ import annotations

import io
import pickle

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr.datasets import parc_ms
from emr.datasets.parc_ms import (
    ParkourClip,
    UnsafePickleError,
    leading_bind_frames,
    safe_pickle_loads,
    task_of,
)
from emr.human.parc import (
    PARC_FOOT_BOX,
    PARC_JOINT_NAMES,
    PARC_LIMBS,
    PARC_LOCAL_TRANSLATION,
    PARC_PARENTS,
    PARC_SOLE_OFFSET,
    parc_forward_kinematics,
    parc_limb_twist,
    parc_motion,
    parc_rest_ground,
    parc_rest_positions,
)

HAVE_DATA = parc_ms.default_parkour_dir().is_dir() and any(parc_ms.default_parkour_dir().glob("*/*.pkl"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="hhtools parkour mocap not downloaded")


def _identity(t: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tile([0.0, 0.0, 0.0, 1.0], (t, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (t, 14, 1))


def test_rest_pose_is_the_sum_of_the_body_offsets():
    root_rot, joint_rot = _identity(1)
    pos, rot = parc_forward_kinematics(np.zeros((1, 3)), root_rot, joint_rot)
    assert np.allclose(rot, np.eye(3))
    assert np.allclose(pos[0], parc_rest_positions())
    for j in range(1, len(PARC_JOINT_NAMES)):
        assert np.allclose(pos[0, j] - pos[0, PARC_PARENTS[j]], PARC_LOCAL_TRANSLATION[j])
    # x forward, y left, z up; the soles 5 cm below the ankles
    rest = parc_rest_positions()
    assert rest[PARC_JOINT_NAMES.index("left_thigh"), 1] > 0 > rest[PARC_JOINT_NAMES.index("right_thigh"), 1]
    assert rest[PARC_JOINT_NAMES.index("head"), 2] > 0 > rest[PARC_JOINT_NAMES.index("left_foot"), 2]
    assert PARC_SOLE_OFFSET == pytest.approx(PARC_FOOT_BOX[0][2] - PARC_FOOT_BOX[1][2])
    assert parc_rest_ground() == pytest.approx(rest[PARC_JOINT_NAMES.index("left_foot"), 2] + PARC_SOLE_OFFSET)


def test_forward_kinematics_composes_local_rotations():
    rng = np.random.default_rng(0)
    root_rot = Rotation.random(4, random_state=1).as_quat()
    joint_rot = Rotation.random(4 * 14, random_state=2).as_quat().reshape(4, 14, 4)
    root_pos = rng.normal(size=(4, 3))
    pos, rot = parc_forward_kinematics(root_pos, root_rot, joint_rot)
    knee, hip = PARC_JOINT_NAMES.index("left_shin"), PARC_JOINT_NAMES.index("left_thigh")
    r_hip = Rotation.from_quat(root_rot).as_matrix() @ Rotation.from_quat(joint_rot[:, hip - 1]).as_matrix()
    assert np.allclose(rot[:, hip], r_hip)
    assert np.allclose(pos[:, knee], pos[:, hip] + np.einsum("tij,j->ti", r_hip, PARC_LOCAL_TRANSLATION[knee]))
    with pytest.raises(ValueError):
        parc_forward_kinematics(root_pos, root_rot, joint_rot[:, :10])


class _Evil:
    def __reduce__(self):
        import os

        return (os.getcwd, ())


def test_unpickler_reads_plain_data_and_refuses_code():
    data = {"motion_data": {"fps": 120, "root_pos": np.arange(6.0).reshape(2, 3), "loop_mode": "CLAMP"}, "x": [1, 2]}
    out = safe_pickle_loads(pickle.dumps(data))
    assert np.array_equal(out["motion_data"]["root_pos"], data["motion_data"]["root_pos"]) and out["x"] == [1, 2]
    with pytest.raises(UnsafePickleError):
        safe_pickle_loads(pickle.dumps(_Evil()))
    with pytest.raises(UnsafePickleError):
        safe_pickle_loads(pickle.dumps(np.array([object()], dtype=object)))
    buf = io.BytesIO()
    pickle.dump(np.array([1.0]), buf)
    assert safe_pickle_loads(buf.getvalue())[0] == 1.0


def test_bind_frames_and_task_names():
    root = np.zeros((10, 3))
    root[3:, 0] = 2.0 + np.arange(7) * 0.01
    assert leading_bind_frames(root) == 3
    assert leading_bind_frames(np.zeros((10, 3))) == 0  # in place all along
    moving = np.stack([np.arange(10) * 0.01, np.zeros(10), np.ones(10)], axis=1)
    assert leading_bind_frames(moving) == 0
    assert task_of("D0429_PKO013_过独木桥_01_Sk00_118") == "PKO013"
    assert task_of("D0429_后空翻__01_Sk00_146") == "flat"


def _clip(t: int = 40) -> ParkourClip:
    root_rot, joint_rot = _identity(t)
    root = np.stack([np.linspace(0, 1, t), np.zeros(t), np.full(t, 0.95)], axis=1)
    motion = parc_motion(root, root_rot, joint_rot, 120.0)
    return ParkourClip("synthetic", motion, np.zeros((t, 15)), None, {"frames": [0, t, 1]})


def test_slice_and_resample_compose_the_frame_window():
    clip = _clip(40)
    a = clip.slice(4, 36).slice(2, 20, 2)
    assert a.num_frames == 9 and a.meta["frames"] == [6, 24, 2]
    assert np.allclose(a.motion.positions, clip.motion.positions[6:24:2])
    r = clip.resample(30.0)
    assert r.motion.fps == pytest.approx(30.0) and r.num_frames == 10
    assert np.allclose(r.motion.positions, clip.motion.positions[::4])


@needs_data
def test_real_clip_loads_with_terrain_and_relative_meta():
    clip = parc_ms.load_parkour_clip("PKO001_长方形越障_低_01_")
    assert clip.task == "PKO001" and clip.terrain is not None and clip.motion.fps == pytest.approx(120.0)
    assert clip.meta["dropped_bind_frames"] >= 1 and not clip.meta["source"].startswith("/")
    assert clip.motion.positions.shape == (clip.num_frames, 15, 3)
    # the root stays above the terrain and the feet reach it
    feet = clip.motion.positions[:, [PARC_JOINT_NAMES.index(n) for n in ("left_foot", "right_foot")]]
    assert clip.terrain.clearance(feet).min() < 0.2 and clip.terrain.clearance(clip.motion.positions[:, 0]).min() > 0.3
    same = parc_ms.clip_from_meta(clip.slice(10, 50).meta)
    assert np.allclose(same.motion.positions, clip.motion.positions[10:50])


@needs_data
def test_real_clip_limbs_are_turned_about_their_bones():
    """The hhtools data turns the leg frames about the bone (the reason the parkour task rebuilds them)."""
    clip = parc_ms.load_parkour_clip("PKO013_过独木桥_01_")
    twist, n = parc_limb_twist(clip.motion, "left_leg")
    assert n > 30 and 60 < abs(twist) < 120
    assert set(PARC_LIMBS) == {"left_leg", "right_leg", "left_arm", "right_arm"}
