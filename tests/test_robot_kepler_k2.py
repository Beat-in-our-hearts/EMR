"""Kepler K2 config tests run without assets. Model checks use local files."""
import hashlib
import json
import xml.etree.ElementTree as ET

import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.tasks.locomotion.config import LocomotionConfig, load_locomotion_config
from scripts.setup.derive_k2 import MODEL_SHA256


@pytest.mark.parametrize("human", ["smplx", "soma"])
def test_k2_config(human):
    cfg = load_locomotion_config(human, "kepler_k2")
    assert (cfg.human_model, cfg.robot) == (human, "kepler_k2")
    sc = cfg.self_collision
    assert sc.selection == "capsules" and sc.zero_pose_clearance
    assert sc.capsules == "assets:robots/kepler_k2/kepler_k2_capsules.yml"
    assert dict(sc.clearance_pose) == {"left_shoulder_roll": 0.24, "right_shoulder_roll": 0.24}


@pytest.mark.parametrize("bad", [[], {"joint": float("inf")}, {"joint": float("nan")}, {"joint": None}])
def test_invalid_clearance_pose(bad):
    data = json.loads(params.task_config_path("locomotion", "smplx", "kepler_k2").read_text(encoding="utf-8"))
    data["self_collision"]["clearance_pose"] = bad
    with pytest.raises(ValueError, match="clearance_pose"):
        LocomotionConfig.from_dict(data)


def test_k2_local_pairs(tmp_path, monkeypatch):
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

    monkeypatch.setattr(paths, "ASSETS_DIR", tmp_path)
    config = HumanoidConfig.load("kepler_k2")
    assert not config.pairs_for("fitted")
    assert config.sphere_source() == "assets:robots/kepler_k2/kepler_k2.yml"
    target = tmp_path / "robots/kepler_k2/kepler_k2.yml"
    target.parent.mkdir(parents=True)
    target.write_text("meta: {self_collision: {kept_pairs: [[a, b]], dropped_overlap_at_zero_pose: [[c, d]]}}",
                      encoding="utf-8")
    assert load_locomotion_config("soma", "kepler_k2").self_collision.extra_pairs == (("c", "d"),)
    assert HumanoidConfig.load("kepler_k2").pairs_for("fitted") == (("a", "b"),)


def test_k2_local_models():
    folder = paths.ASSETS_DIR / "robots/kepler_k2"
    if not (folder / "k2_28.urdf").is_file():
        pytest.skip("See docs/K2.md for local model setup")
    for rel, digest in MODEL_SHA256.items():
        assert hashlib.sha256((paths.ASSETS_DIR / rel).read_bytes()).hexdigest() == digest
    urdf = ET.parse(folder / "k2_28.urdf")
    mjcf = ET.parse(folder / "k2_28.xml")
    names = [j.attrib["name"] for j in urdf.findall("joint[@type='revolute']")]
    assert len(names) == 28
    assert names[12:14] == ["waist_roll", "waist_yaw"]
    assert names == [m.attrib["joint"] for m in mjcf.findall("actuator/motor")]
