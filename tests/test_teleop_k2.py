"""K2 upper-body streaming with neither leg trackers nor a prior clip."""
import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.tasks.teleop import (
    FullBodyFrame, LocomotionTeleopConfig, LocomotionTeleopRetargeter,
)
from scripts.teleop.locomotion import generate_synthetic_locomotion_motion


def test_upper_scope():
    with pytest.raises(ValueError, match="upper_body_only"):
        LocomotionTeleopConfig.from_robot("kepler_k2", mode="four_point", upper_body_only=True)


@pytest.mark.skipif(
    not all((paths.ASSETS_DIR / "robots/kepler_k2" / name).is_file() for name in
            ("k2_28.urdf", "kepler_k2.yml", "kepler_k2_capsules.yml", "kepler_k2_floor_points.yml")),
    reason="Generate the local K2 model and fits as described in docs/K2.md",
)
def test_upper_stream():
    motion = generate_synthetic_locomotion_motion(30)
    stream = LocomotionTeleopRetargeter("kepler_k2", human_model="smplx", mode="full", upper_body_only=True)
    stream.warmup()
    names = ["pelvis", "spine3", "left_shoulder", "left_elbow", "left_wrist",
             "right_shoulder", "right_elbow", "right_wrist"]
    idx = motion.indices(names)
    def solve(displacement):
        stream.reset()
        return np.stack([stream.step(FullBodyFrame.from_arrays(
            names, p[idx]+displacement, r[idx], timestamp=i/motion.fps)).q
            for i,(p,r) in enumerate(zip(motion.positions, motion.rotations, strict=True))])
    q = solve(0)
    assert q.shape == (30,35) and np.isfinite(q).all()
    np.testing.assert_array_equal(q[:,7:19], 0.)
    np.testing.assert_array_equal(np.ptp(q[:,:19],axis=0), 0.)
    assert np.ptp(q[:,21:28],axis=0).max() > 0.01
    assert np.ptp(q[:,28:],axis=0).max() > 0.01
    np.testing.assert_allclose(q, solve([0.7,-1.,.2]), atol=1e-6)
    assert stream.compiled_cache_size == 1
