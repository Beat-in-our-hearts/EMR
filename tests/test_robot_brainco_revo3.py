"""BrainCo Revo3 registration and EMR-native hand geometry checks."""

from __future__ import annotations

import functools

import pytest
import torch

from emr import params
from emr.paths import ASSETS_DIR, CONFIG_DIR, REPO_ROOT
from emr.robots import RobotHand

NAME = "brainco_revo3"
URDF = ASSETS_DIR / "robots" / NAME / "urdf" / "revo3_right.urdf"
REASON = "fetch the pinned Revo3 vendor assets with scripts/setup/fetch_assets.py --groups brainco_revo3"

requires_urdf = pytest.mark.skipif(not URDF.is_file(), reason=REASON)


@functools.cache
def _robot() -> RobotHand:
    return RobotHand.from_config(NAME, dtype=torch.float64)


@requires_urdf
def test_config_registers_all_21_independent_joints():
    robot = _robot()
    assert robot.n_joints == 21 and robot.dof == 27
    assert set(robot.config.fingers) == {"thumb", "index", "middle", "ring", "pinky"}
    assert robot.config.fingers["thumb"].abduction_joints == ("right_thumb_CMP_joint",)
    for finger in ("index", "middle", "ring", "pinky"):
        prefix = "little" if finger == "pinky" else finger
        assert robot.config.fingers[finger].abduction_joints == (f"right_{prefix}_MPR_joint",)
        assert robot.config.fingers[finger].flexion_joints == tuple(
            f"right_{prefix}_{joint}_joint" for joint in ("MCP", "PIP", "DIP")
        )


@requires_urdf
def test_emr_geometry_uses_vendor_tactile_links_and_keypoint_frames():
    from emr.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
    from emr.tasks.teleop.config import HAND_KEYPOINT_SPECS, SHIPPED_DEXTEROUS_ROBOTS

    robot = _robot()
    km, spec = KEYPOINT_MAPS[NAME], HAND_KEYPOINT_SPECS[NAME]
    assert km.links == spec.links and km.palm_links == spec.palm_links
    assert km.collision_excluded == spec.collision_excluded
    assert NAME in SHIPPED_DEXTEROUS_ROBOTS
    assert all(link in robot.link_index for link in (*km.links, *km.palm_links, *km.collision_excluded))
    assert len(robot.config.pad_geometry) == 6
    assert all(any("rubber" in part for part in parts) for parts in robot.config.pad_geometry.values())
    q0 = torch.zeros(1, robot.dof, dtype=torch.float64)
    assert float(robot.self_collision_gaps(robot.link_poses(q0)).min()) > 0.0


def test_registry_and_task_config_use_emr_defaults():
    from emr.tasks.dexterous.config import load_task_config
    from emr.tasks.dexterous.thumb_map import ThumbAffineMap

    entry = params.ROBOTS[NAME]
    assert entry.kind == "hand" and entry.status == "implemented" and entry.model_path == URDF
    assert ("mano", NAME) in params.TASKS["dexterous"].configs
    cfg = load_task_config(params.task_config_path("dexterous", "mano", NAME))
    path = CONFIG_DIR / params.THUMB_MAPS[("mano", NAME)]
    assert cfg.robot == NAME and cfg.objective.init_thumb_map == path.relative_to(REPO_ROOT).as_posix()
    thumb_map = ThumbAffineMap.load(path)
    assert thumb_map.meta["robot"] == NAME
    assert thumb_map.meta["source"] == "grab" and thumb_map.meta["subjects"] == ["s1"]
    assert thumb_map.meta["hand_template"] == "subject"
    assert thumb_map.joint_names == [f"right_thumb_{j}_joint" for j in ("CMP", "CMR", "MCP", "PIP", "DIP")]
