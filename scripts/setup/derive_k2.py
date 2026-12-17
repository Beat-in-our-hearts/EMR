"""Build the offline 28-axis K2 from a user-supplied Kepler model."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA256 = "2a4bc21ec4b7d5ffcf496f71832cc5f4afb4608e0c9c412f872b250184576bc7"
MODEL_SHA256 = {
    "robots/kepler_k2/k2_28.urdf": "fcd7ab0a944300f53d770c9085c0b6fec4c35fe3b5e2dd075dcb0fa594613290",
    "robots/kepler_k2/k2_28.xml": "2b42e5a43e72183d6a889270a7d185b49d28d02fa9ba89005a5a6aa6bfb2bf78",
}
DEST = ROOT / "assets/robots/kepler_k2"
CONFIG = ROOT / "extreme_motion_retargeting/configs"
SIDES = ("left", "right")


def write_xml(root, path):
    ET.indent(root)
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def build(src):
    import mujoco as mj

    source = src / "1230URDF.urdf"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected 1230URDF.urdf revision. See docs/K2.md.")
    if not (src / "meshes").is_dir():
        raise FileNotFoundError(src / "meshes")
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "meshes", DEST / "meshes", dirs_exist_ok=True)
    robot = ET.parse(source).getroot()
    robot.set("name", "k2_28")
    robot.find("mujoco/compiler").set("meshdir", "./")
    for link in robot.findall("link"):
        if link.find("visual") is not None and link.find("collision") is None:
            geom = ET.SubElement(link, "collision")
            for key in ("origin", "geometry"):
                geom.append(deepcopy(link.find("visual/" + key)))
    limits = {}
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if name.startswith("waist_") or any(x in name for x in ("_shoulder_", "_elbow_", "_wrist_")):
            joint.set("type", "revolute")
        if joint.get("type") == "revolute":
            limits[name] = joint.find("limit").attrib
        else:
            for tag in ("axis", "limit", "dynamics"):
                for element in joint.findall(tag):
                    joint.remove(element)
    assert len(limits) == 28
    write_xml(robot, DEST / "k2_28.urdf")
    # Only the MJCF needs an explicit floating root. Fuse fixed fingers and head
    # into their parents so EMR includes them in the fitted link geometry.
    robot.insert(1, ET.Element("link", name="world"))
    root = ET.SubElement(robot, "joint", name="floating_base", type="floating")
    ET.SubElement(root, "parent", link="world")
    ET.SubElement(root, "child", link="base_link")
    with tempfile.TemporaryDirectory(dir=DEST) as folder:
        path = Path(folder) / "floating.urdf"
        robot.find("mujoco/compiler").set("meshdir", "../")
        write_xml(robot, path)
        model = mj.MjModel.from_xml_path(os.path.relpath(path))
        mj.mj_saveLastXML(os.path.relpath(path.with_suffix(".xml")), model)
        xml = ET.parse(path.with_suffix(".xml")).getroot()
    # Some MuJoCo builds serialize identity rotations explicitly on fixed frames.
    for frame in xml.iter("frame"):
        if frame.get("quat") == "1 0 0 0":
            del frame.attrib["quat"]
    xml.find("compiler").set("meshdir", "./")
    xml.find("worldbody/body").set("pos", "0 0 0.9945")
    motors = ET.SubElement(xml, "actuator")
    # The convex hulls overlap across these compact two-axis assemblies
    # even at rest. These pairs are also within EMR's tree-distance filter.
    contact = ET.SubElement(xml, "contact")
    ET.SubElement(contact, "exclude", body1="base_link", body2="waist_yaw")
    for side in SIDES:
        for a, b in (("_knee_pitch", "_ankle_roll"), ("_elbow_yaw", "_wrist_yaw")):
            ET.SubElement(contact, "exclude", body1=side+a, body2=side+b)
    for name, limit in limits.items():
        effort = limit["effort"]
        ET.SubElement(motors, "motor", name="motor_" + name, joint=name, ctrlrange=f"-{effort} {effort}")
    write_xml(xml, DEST / "k2_28.xml")
    model = mj.MjModel.from_xml_path(os.path.relpath(DEST / "k2_28.xml"))
    assert (model.nq, model.nv, model.nu) == (35, 34, 28)
    assert [model.joint(i).name for i in range(1, 29)] == list(limits)
    return model, limits


def robot_config(limits):
    path = CONFIG / "robots/kepler_k2.json"
    robot = dict(name="kepler_k2", description="K2 with fixed head and fingers",
                 urdf="robots/kepler_k2/k2_28.urdf", mjcf="robots/kepler_k2/k2_28.xml",
                 root_link="base_link", joint_to_child={k:k for k in limits},
                 default_base_height=0.9945, ankle_height=0.0795)
    ee = {}
    points = dict(pelvis="base_link", torso="waist_yaw")
    for side, offset in zip(SIDES, ([-0.10, 0, 0], [0, -0.10, 0]), strict=True):
        ee[side + "_hand"] = dict(parent_joint=side + "_wrist_yaw", offset=offset)
        ee[side + "_foot"] = dict(parent_joint=side + "_ankle_roll", offset=[0.035, 0, -0.0795])
        for name in ("hip_pitch", "knee_pitch", "ankle_roll", "shoulder_roll", "elbow_pitch", "wrist_yaw"):
            points[side[0] + "_" + name.split("_")[0]] = side + "_" + name
    robot.update(end_effectors=ee, evaluation=dict(model=robot["mjcf"], geometry="visual_supplement",
                 foot_geometry="auto", keypoints=points, self_collision_tree_distance=2))
    robot["collision_spheres"] = {"fitted": {"source": "assets:robots/kepler_k2/kepler_k2.yml",
                                              "pairs_from_fit": True}}
    robot["default_spheres"] = "fitted"
    path.write_text(json.dumps(robot, indent=2) + "\n", encoding="utf-8")


def task_config(model):
    import mujoco as mj

    from extreme_motion_retargeting.tasks.locomotion.offsets import matching_offsets_wxyz

    folder = CONFIG / "locomotion"
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def link(name):
        if name == "pelvis":
            return "base_link"
        if name == "torso_link":
            return "waist_yaw"
        return name.removesuffix("_link").replace("_knee", "_knee_pitch").replace("_elbow", "_elbow_pitch")

    cfg = json.loads((folder / "smplx_to_unitree_g1.json").read_text(encoding="utf-8"))
    cfg.update(robot="kepler_k2", name="smplx_to_kepler_k2",
               description="K2 28 axes, straight elbows and arms down at zero. URDF limits.")
    for frame in cfg["frames"]:
        name = link(frame["robot"]).replace("hip_yaw", "hip_pitch")
        frame["robot"] = name
        frame.pop("weight_note", None)
        pose = frame["match_pose"].split(",")[0]
        frame["match_pose"] = pose
        rot = data.body(name).xmat.reshape(3, 3)
        frame["rot_offset_wxyz"] = matching_offsets_wxyz({name: rot}, {name: pose})[name]
    def remap(chain):
        return link(chain) if isinstance(chain, str) else [remap(item) for item in chain]

    scale = cfg["scaling"]
    scale["robot_hip_center"] = remap(scale["robot_hip_center"])
    for part in ("leg", "upper"):
        scale[part]["robot"] = remap(scale[part]["robot"])
    cfg["joint_limits"] = dict(gain=10.0)
    for group in cfg["damping"]["groups"].values():
        group["joints"] = [j.removesuffix("_joint").replace("wrist_roll", "elbow_yaw") for j in group["joints"]]
    floor = cfg["floor"]["constraint"]
    floor.pop("note", None)
    floor["body_points"]["source"] = "assets:robots/kepler_k2/kepler_k2_floor_points.yml"
    sc = cfg["self_collision"]
    sc.pop("note", None)
    sc["clearance_pose"] = {side + "_shoulder_roll": 0.24 for side in SIDES}
    sc.pop("extra_pairs", None)
    sc.update(capsules="assets:robots/kepler_k2/kepler_k2_capsules.yml",
              extra_pairs_from_fit="assets:robots/kepler_k2/kepler_k2.yml")
    (folder / "smplx_to_kepler_k2.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    soma = (folder / "soma_to_unitree_g1.json").read_text(encoding="utf-8").replace("unitree_g1", "kepler_k2")
    (folder / "soma_to_kepler_k2.json").write_text(soma, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Directory with 1230URDF.urdf and meshes/")
    parser.add_argument("--write-config", action="store_true", help="Regenerate configs before refitting collisions")
    args = parser.parse_args()
    model, limits = build(args.src)
    for rel, digest in MODEL_SHA256.items():
        if hashlib.sha256((ROOT / "assets" / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{rel} differs from the reference model. Check MuJoCo version and input meshes.")
    if args.write_config:
        robot_config(limits)
        task_config(model)
