"""Parkour phase 1B: robot contact / collision geometry measured on the meshes (G1, RP1), hull planes, the
human-terrain interaction mesh (Laplacian exactness, Gauss-Newton terms, cross-fade, space warp) and the twist-free
bone helpers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import params
from emr.human.parc import PARC_JOINT_NAMES, parc_motion
from emr.tasks.parkour import interaction_mesh as im
from emr.tasks.parkour.frames import (
    PARKOUR_BONES,
    PARKOUR_LIMBS,
    bone_directions,
    limb_hinge_axes,
)

ROBOTS = ("unitree_g1", "roboparty_rp1")
SIGMA = 0.79


def _needs(robot: str) -> pytest.MarkDecorator:
    path = params.ROBOTS[robot].model_path
    return pytest.mark.skipif(path is None or not path.is_file(), reason=f"{robot} assets not fetched")


# ----------------------------------------------------------------------------------------------- fixtures
class _Grid:
    """A heightfield stand-in: a 6 x 4 m floor at z = 0 with a 0.4 m box (1.0 x 1.2 m) at x in [1.5, 2.5]."""

    def __init__(self) -> None:
        self.dx = 0.05
        self.min_point = np.array([-1.0, -2.0])
        x = self.min_point[0] + self.dx * np.arange(121)
        y = self.min_point[1] + self.dx * np.arange(81)
        self.hf = np.zeros((121, 81))
        self.hf[np.ix_((x >= 1.5 - 1e-9) & (x <= 2.5 + 1e-9), np.abs(y) <= 0.6 + 1e-9)] = 0.4

    def floor_level(self) -> float:
        return 0.0


def _j(name: str) -> int:
    return PARC_JOINT_NAMES.index(name) - 1  # joint_rot has no root column


def _walk(t: int = 40, speed: float = 0.03, twist_deg: float = 0.0, z: float = 0.88):
    """A PARC clip moving along +x at ``speed`` m per frame with swinging limbs; ``twist_deg`` turns the thigh and
    upper-arm frames about their bones and the next body back (the same joint positions)."""
    ph = np.linspace(0.0, 2.0 * np.pi, t)[:, None]
    root = np.stack([speed * np.arange(t), np.zeros(t), np.full(t, z)], axis=-1)
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (t, 1))
    jr = np.tile([0.0, 0.0, 0.0, 1.0], (t, 14, 1))
    tw = np.radians(twist_deg)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        hip = Rotation.from_rotvec((-0.5 + 0.3 * sgn * np.sin(ph)) * [0.0, 1.0, 0.0])
        knee = Rotation.from_rotvec((0.7 + 0.2 * np.cos(ph)) * [0.0, 1.0, 0.0])
        sho = Rotation.from_rotvec((0.9 * sgn + 0.2 * np.sin(ph)) * [1.0, 0.0, 0.0])  # arms lowered
        elb = Rotation.from_rotvec((0.8 + 0.2 * np.sin(ph)) * [0.0, 0.0, sgn])
        t_leg = Rotation.from_rotvec(np.tile([0.0, 0.0, tw], (t, 1)))  # about the thigh bone (z)
        t_arm = Rotation.from_rotvec(np.tile([0.0, sgn * tw, 0.0], (t, 1)))  # about the upper-arm bone (y)
        jr[:, _j(f"{side}_thigh")] = (hip * t_leg).as_quat()
        jr[:, _j(f"{side}_shin")] = (t_leg.inv() * knee).as_quat()
        jr[:, _j(f"{side}_upper_arm")] = (sho * t_arm).as_quat()
        jr[:, _j(f"{side}_lower_arm")] = (t_arm.inv() * elb).as_quat()
    return parc_motion(root, quat, jr, 30.0)


@pytest.fixture(scope="module")
def scene():
    motion = _walk()
    return motion, im.human_body_vertices(motion), im.TerrainCandidates.from_heightfield(_Grid())


# ----------------------------------------------------------------------------------------------- robot geometry
@pytest.fixture(scope="module", params=ROBOTS)
def robot_geometry(request):
    robot = request.param
    path = params.ROBOTS[robot].model_path
    if path is None or not path.is_file():
        pytest.skip(f"{robot} assets not fetched")
    pytest.importorskip("mujoco")
    from emr.robots.humanoid import load_humanoid
    from emr.tasks.parkour.robot_geom import audit_mesh_coverage, build_parkour_robot_geometry

    model = load_humanoid(robot)
    geom = build_parkour_robot_geometry(model)
    return robot, model, geom, audit_mesh_coverage(model, geom, tol_mm=3.0)


EXPECTED = {  # sole length, width, ankle height; palm length, width (m), measured on the meshes
    "unitree_g1": (0.208, 0.076, 0.0354, 0.143, 0.0755),
    "roboparty_rp1": (0.181, 0.087, 0.0450, 0.040, 0.019),
}


def test_robot_geometry_passes_the_coverage_audit(robot_geometry):
    robot, model, geom, audit = robot_geometry
    assert audit.passed, audit.summary()
    assert audit.worst_mm <= 3.0 and not audit.missing_links and not geom.links_without_geometry
    assert set(geom.links) == set(model.config.link_names)  # every link has visual geometry and an envelope
    assert max(audit.plane_outside_mm.values()) <= 1e-3  # the hull planes contain every mesh vertex
    assert max(audit.contact_offset_mm.values()) <= 3.0  # sole and palm points are on the links' surfaces
    foot, hand = geom.feet["left"].link, geom.hands["left"].link
    # the two faults of the first solver: RP1's foot points stopped 47.8 mm short of the upper foot, and box edges
    # passed between the points of G1's hand
    for side in ("left", "right"):
        f, h = geom.feet[side], geom.hands[side]
        assert audit.outside_mm[f.link] <= 3.0 and audit.outside_mm[h.link] <= 3.0
        assert audit.gap_mm[f.link] <= 21.0 and audit.gap_mm[h.link] <= 21.0  # no place 2 cm from a point
        top = (f.envelope @ -f.normal).max()  # height of the envelope above the ankle joint
        assert top > 0.02, f"{robot} {side} foot envelope stops {top * 1e3:.1f} mm above the ankle"
    assert foot != hand


def test_coverage_audit_catches_a_missing_upper_foot(robot_geometry):
    from emr.tasks.parkour.robot_geom import audit_mesh_coverage

    robot, model, geom, _ = robot_geometry
    f = geom.feet["left"]
    slab = f.envelope[f.envelope @ -f.normal < -0.01]  # the sole slab only, as the first solver's foot points
    links = {**geom.links, f.link: replace(geom.links[f.link], envelope=slab)}
    bad = audit_mesh_coverage(model, replace(geom, links=links), tol_mm=3.0)
    assert not bad.passed and bad.worst_link == f.link and bad.worst_mm > 20.0
    with pytest.raises(ValueError, match="coverage audit failed"):
        audit_mesh_coverage(model, replace(geom, links=links), tol_mm=3.0, raise_on_fail=True)


def test_sole_and_palm_faces(robot_geometry):
    robot, model, geom, _ = robot_geometry
    sole_l, sole_w, ankle_h, palm_l, palm_w = EXPECTED[robot]
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        f = geom.feet[side]
        assert f.length == pytest.approx(sole_l, abs=0.004) and f.width == pytest.approx(sole_w, abs=0.004)
        assert f.ankle_height == pytest.approx(ankle_h, abs=0.001)
        assert f.ankle_height == pytest.approx(model.config.ankle_height, abs=0.002)
        assert f.normal[2] < -0.999  # the sole faces down in the foot link frame
        assert 24 <= len(f.sole_points) <= 30
        np.testing.assert_allclose(f.sole_points @ f.normal, f.ankle_height, atol=1e-9)  # all on the sole plane
        # on the supporting plane of the foot: at most the outline band (1.5 mm) off a slightly rockered sole
        assert (
            -1e-9 <= f.planes.signed_distance(f.sole_points).min()
            and f.planes.signed_distance(f.sole_points).max() <= 0.0016
        )
        a = f.anchors
        assert list(a) == ["heel_l", "heel_r", "toe_l", "toe_r", "center"]
        fwd, left = f.axes[:, 0], f.axes[:, 1]
        assert a["toe_l"] @ fwd > a["heel_l"] @ fwd + 0.1 and a["toe_r"] @ fwd > a["heel_r"] @ fwd + 0.1
        assert a["heel_l"] @ left > a["heel_r"] @ left + 0.03 and a["toe_l"] @ left > a["toe_r"] @ left + 0.03
        assert f.length - 0.005 <= (f.toe - f.heel) @ fwd <= f.length + 1e-9  # the ends of the centre line
        h = geom.hands[side]
        assert h.length == pytest.approx(palm_l, abs=0.005) and h.width == pytest.approx(palm_w, abs=0.005)
        assert h.normal[1] * sgn < -0.95  # the palm faces the body's mid-plane
        assert np.linalg.norm(h.palm_center) > 0.05 and h.palm_center @ h.axes[:, 0] > 0.04  # not at the wrist
        np.testing.assert_allclose(h.palm_points @ h.normal, h.height, atol=1e-9)
        assert h.planes.signed_distance(h.palm_points).max() <= 0.0031  # within the palm's outline band (3 mm)
        assert list(h.anchors) == ["palm_heel_l", "palm_heel_r", "palm_front_l", "palm_front_r", "palm_center"]
        assert len(h.palm_points) >= 4 and np.linalg.matrix_rank(h.palm_points - h.palm_center, tol=1e-6) == 2


def test_robot_tables_for_the_solver(robot_geometry):
    robot, model, geom, _ = robot_geometry
    joints, offsets = geom.keypoint_table()
    assert joints.shape == (21,) and offsets.shape == (21, 3) and geom.keypoint_names == im.BODY_VERTEX_NAMES
    kp = dict(zip(geom.keypoint_names, geom.keypoints_world(model.zero_pose_transforms()), strict=True))
    np.testing.assert_allclose(kp["pelvis"], 0.5 * (kp["l_hip"] + kp["r_hip"]), atol=1e-9)
    assert kp["pelvis"][2] < kp["torso"][2] < 0.5 * (kp["l_shoulder"] + kp["r_shoulder"])[2] < kp["head"][2]
    for s in "lr":
        assert kp[f"{s}_heel"][0] < kp[f"{s}_ankle"][0] < kp[f"{s}_toe"][0]  # the zero pose faces +x
        assert abs(kp[f"{s}_heel"][2]) < 0.005 and abs(kp[f"{s}_toe"][2]) < 0.005  # on the floor
        assert np.linalg.norm(kp[f"{s}_palm"] - kp[f"{s}_wrist"]) > 0.03
    names, a_joints, a_offsets = geom.anchor_table()
    assert len(names) == 20 and a_joints.shape == (20,) and a_offsets.shape == (20, 3)
    assert names[0] == "left_heel_l" and names[-1] == "right_palm_center"
    e_joints, e_points, e_ids = geom.envelope_table()
    assert len(e_joints) == len(e_points) == len(e_ids) == sum(len(g.envelope) for g in geom.links.values())
    table = geom.hull_table()
    n_links = len(geom.links)
    assert table["normals"].shape == (n_links, 32, 3) and table["offsets"].shape == (n_links, 32)
    for k, link in enumerate(geom.links.values()):
        assert len(link.planes.offsets) <= 32
        np.testing.assert_allclose(np.linalg.norm(link.planes.normals, axis=-1), 1.0, atol=1e-6)
        assert link.planes.signed_distance(link.envelope).max() <= 1e-6  # the planes contain the envelope
        padded = (link.envelope @ table["normals"][k].T - table["offsets"][k]).max(axis=-1)
        np.testing.assert_allclose(padded, link.planes.signed_distance(link.envelope), atol=1e-12)
        assert (np.linalg.norm(link.envelope - link.planes.center, axis=-1) <= link.planes.radius + 1e-9).all()
    cap_links = set(geom.capsules.links)
    for part in ("knee", "hip_yaw", "elbow", "shoulder_yaw"):  # shins, thighs, forearms, upper arms
        assert any(part in link for link in cap_links), part
    assert geom.capsules.p0.shape == geom.capsules.p1.shape == (len(geom.capsules.radius), 3)
    assert set(geom.effector_links()) == {"left_foot", "right_foot", "left_hand", "right_hand"}


# ----------------------------------------------------------------------------------------------- hull planes
def test_hull_planes_signed_distance():
    from emr.tasks.parkour.robot_geom import (
        LinkHullPlanes,
        hull_outside_distance,
        reduce_envelope,
        reduce_hull_planes,
    )

    rng = np.random.default_rng(0)
    half = np.array([0.1, 0.04, 0.03])
    box = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    n, d, slack = reduce_hull_planes(np.concatenate([box, 0.5 * box, rng.uniform(-1, 1, (200, 3)) * half]))
    assert len(d) == 6 and slack == 0.0
    planes = LinkHullPlanes("box", 0, n, d, np.zeros(3), float(np.linalg.norm(half)))
    inside = rng.uniform(-1, 1, (500, 3)) * half * 0.999
    sd = planes.signed_distance(inside)
    assert (sd < 0).all()
    np.testing.assert_allclose(sd, -(half - np.abs(inside)).min(axis=-1), atol=1e-9)  # depth to the nearest face
    outside = inside.copy()
    axis = rng.integers(0, 3, len(outside))
    gap = rng.uniform(0.001, 0.05, len(outside))
    outside[np.arange(len(outside)), axis] = (half[axis] + gap) * np.sign(rng.normal(size=len(outside)))
    np.testing.assert_allclose(planes.signed_distance(outside), gap, atol=1e-9)  # exact in front of a face
    np.testing.assert_allclose(hull_outside_distance(outside, box), gap, atol=1e-9)
    corner = half + np.array([0.03, 0.04, 0.0])  # past an edge: the planes give a lower bound, the hull the distance
    assert hull_outside_distance(corner[None], box)[0] == pytest.approx(0.05, abs=1e-9)
    assert 0 < planes.signed_distance(corner) <= 0.05
    assert hull_outside_distance(inside, box).max() == 0.0

    # a rounded body: at most 32 planes that contain it, loose by no more than their slack
    ball = rng.normal(size=(3000, 3))
    ball = 0.05 * ball / np.linalg.norm(ball, axis=-1, keepdims=True) * np.array([2.0, 1.0, 0.7])
    n, d, slack = reduce_hull_planes(ball, 32)
    planes = LinkHullPlanes("ball", 0, n, d, np.zeros(3), 0.1, slack)
    assert len(d) == 32 and 0 < slack < 0.01
    sd = planes.signed_distance(ball)
    assert sd.max() <= 1e-9 and sd.min() >= -slack - 1e-9
    assert (planes.signed_distance(0.5 * ball) < 0).all()
    assert (planes.signed_distance(ball * (1.0 + (slack + 1e-3) / 0.035)) > 0).all()
    pn, pd = planes.padded(40)
    np.testing.assert_allclose((ball @ pn.T - pd).max(axis=-1), sd, atol=1e-12)

    env = reduce_envelope(ball, tol=0.001, gap=0.02)
    assert len(env) < len(ball) // 4
    assert hull_outside_distance(ball, env).max() <= 0.001 + 1e-9
    assert np.linalg.norm(ball[:, None] - env[None], axis=-1).min(axis=1).max() <= 0.02 + 0.003


# ----------------------------------------------------------------------------------------------- bones
def test_bone_directions_ignore_twist_and_scale():
    plain, twisted = _walk(twist_deg=0.0), _walk(twist_deg=77.0)
    np.testing.assert_allclose(twisted.positions, plain.positions, atol=1e-12)  # a twist moves no joint
    assert np.abs(twisted.rotations - plain.rotations).max() > 0.5  # but turns the limb frames
    d = bone_directions(plain)
    assert d.shape == (plain.num_frames, 12, 3) and len(PARKOUR_BONES) == 12
    np.testing.assert_allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(bone_directions(twisted), d, atol=1e-12)
    # arbitrary rotations of every body frame, positions kept: nothing changes
    rng = np.random.default_rng(1)
    junk = Rotation.random(plain.rotations[..., 0, 0].size, random_state=rng).as_matrix().reshape(plain.rotations.shape)
    scrambled = replace(plain, rotations=junk)
    np.testing.assert_array_equal(bone_directions(scrambled), d)
    np.testing.assert_array_equal(limb_hinge_axes(scrambled)[0], limb_hinge_axes(plain)[0])
    np.testing.assert_array_equal(im.human_body_vertices(scrambled), im.human_body_vertices(plain))
    scaled = replace(plain, positions=2.5 * plain.positions)
    np.testing.assert_allclose(bone_directions(scaled), d, atol=1e-12)
    # the same bones from the 21 body vertices (the robot side uses these pairs)
    body = im.human_body_vertices(plain)
    a, b = im.BONE_VERTEX_PAIRS[:, 0], im.BONE_VERTEX_PAIRS[:, 1]
    v = body[:, b] - body[:, a]
    np.testing.assert_allclose(v / np.linalg.norm(v, axis=-1, keepdims=True), d, atol=1e-12)


def test_limb_hinge_axes_follow_the_bend():
    motion = _walk(twist_deg=-90.0)
    axes, conf = limb_hinge_axes(motion)
    assert axes.shape == (motion.num_frames, 4, 3) and conf.shape == (motion.num_frames, 4)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1.0, atol=1e-9)
    for k in (PARKOUR_LIMBS.index("left_leg"), PARKOUR_LIMBS.index("right_leg")):
        assert (axes[:, k, 1] > 0.99).all()  # knees bent in the sagittal plane hinge about the pelvis' left axis
        assert (conf[:, k] > 0.6).all()
    straight = parc_motion(  # the rest pose: no bend, no confidence, the prior takes over
        np.tile([0.0, 0.0, 0.9], (20, 1)),
        np.tile([0.0, 0.0, 0.0, 1.0], (20, 1)),
        np.tile([0.0, 0.0, 0.0, 1.0], (20, 14, 1)),
        30.0,
    )
    axes0, conf0 = limb_hinge_axes(straight)
    assert conf0.max() < 1e-6 and (axes0[:, :2, 1] > 0.99).all()


def test_human_body_vertices_on_contact_patches():
    motion = _walk()
    t = motion.num_frames
    free = im.human_body_vertices(motion)
    assert free.shape == (t, 21, 3)
    ankle = motion.positions[:, motion.index("left_foot")]
    heel, toe = free[:, im.BODY_VERTEX_NAMES.index("l_heel")], free[:, im.BODY_VERTEX_NAMES.index("l_toe")]
    np.testing.assert_allclose(np.linalg.norm(toe - heel, axis=-1), 0.177, atol=1e-9)  # the PARC foot box
    shin = ankle - motion.positions[:, motion.index("left_shin")]
    assert np.abs(np.sum((toe - heel) * shin, axis=-1)).max() < 1e-9  # a neutral ankle: the sole across the shin
    # a tilted patch under the left foot and one under the right hand
    n = np.array([0.3, 0.0, 1.0]) / np.linalg.norm([0.3, 0.0, 1.0])
    con = im.ContactPatches.none(t)
    con.activation[:, 0], con.activation[:, 3] = 1.0, 1.0
    con.point[:, 0], con.normal[:, 0] = ankle - 0.02 * n, n  # the ankle only 2 cm above its patch
    wrist = motion.positions[:, motion.index("right_hand")]
    con.point[:, 3], con.normal[:, 3] = wrist + 0.01 * n, n  # the wrist 1 cm inside its patch
    body = im.human_body_vertices(motion, con)
    v = {k: body[:, i] for i, k in enumerate(im.BODY_VERTEX_NAMES)}
    for name, e in (("l_heel", 0), ("l_toe", 0), ("r_palm", 3)):
        np.testing.assert_allclose(np.sum((v[name] - con.point[:, e]) * n, axis=-1), 0.0, atol=1e-12)  # on the patch
    np.testing.assert_allclose(np.sum((v["l_ankle"] - con.point[:, 0]) * n, axis=-1), 0.05, atol=1e-12)  # lifted
    np.testing.assert_allclose(np.sum((v["r_wrist"] - con.point[:, 3]) * n, axis=-1), 0.04, atol=1e-12)
    np.testing.assert_allclose(
        v["l_knee"] - free[:, im.BODY_VERTEX_NAMES.index("l_knee")], 0.5 * 0.03 * n[None] * np.ones((t, 1)), atol=1e-12
    )
    np.testing.assert_array_equal(v["r_heel"], free[:, im.BODY_VERTEX_NAMES.index("r_heel")])  # others untouched


# ----------------------------------------------------------------------------------------------- interaction mesh
def test_interaction_mesh_is_exact_for_a_scaled_human(scene):
    _, body, cand = scene
    data = im.build_interaction_mesh(body, cand, SIGMA)
    t = len(body)
    assert data.A.shape == (t, 21, 21) and data.C.shape == (t, 21, 3) and data.K.shape == (t,)
    assert data.terrain.shape == (t, 48, 3) and data.terrain_mask.sum(axis=1).max() <= 48
    np.testing.assert_allclose(data.body_ref, SIGMA * body, atol=1e-15)
    # the robot's terrain vertices are the scaled source terrain: T_r = sigma * T_s
    used = data.terrain[data.terrain_mask]
    scaled = SIGMA * cand.points
    assert np.abs(used[:, None] - scaled[None]).sum(axis=-1).min(axis=1).max() < 1e-12
    # B_r = sigma * B_s  ->  E_IM = 0
    assert np.abs(data.energy(SIGMA * body)).max() < 1e-12
    np.testing.assert_allclose(data.A, data.A.transpose(0, 2, 1), atol=1e-12)
    assert np.linalg.eigvalsh(data.A).min() > -1e-12
    np.testing.assert_allclose(data.C, -data.A @ data.body_ref, atol=1e-12)
    # any other pose costs energy, and the energy is the weighted Laplacian residual
    moved = SIGMA * body + 0.03 * np.random.default_rng(0).normal(size=body.shape)
    assert (data.energy(moved) > 1e-4).all()
    # the weights are scale-free (k = decay / sigma): A does not depend on sigma, C scales with it
    # (candidates off the grid: on it, equal distances are ties that rounding breaks differently at each scale)
    loose = replace(cand, points=cand.points + 0.004 * np.random.default_rng(3).normal(size=cand.points.shape))
    half, unit = im.build_interaction_mesh(body, loose, 0.5), im.build_interaction_mesh(body, loose, 1.0)
    np.testing.assert_allclose(half.A, unit.A, atol=1e-9)
    np.testing.assert_allclose(half.C, 0.5 * unit.C, atol=1e-9)


def test_laplacian_weights_and_vertex_weights(scene):
    _, body, cand = scene
    pts = np.concatenate([body[0], cand.points[:30]])
    nb = im._body_neighbors(pts, 6)
    lap = im.body_laplacian(pts, nb, 6.0)
    assert lap.shape == (21, 51)
    np.testing.assert_allclose(lap.sum(axis=1), 0.0, atol=1e-12)  # translation invariant
    np.testing.assert_allclose(np.diag(lap[:, :21]), 1.0)
    i, j = 3, nb[3]
    w = np.exp(-6.0 * np.linalg.norm(pts[j] - pts[i], axis=-1))
    np.testing.assert_allclose(lap[i, j], -w / w.sum(), atol=1e-12)
    assert all(len(n) >= 3 for n in nb)
    # proximity weight and the attenuation of anchored contact vertices
    t = len(body)
    st = im.InteractionMeshSettings(omega_sigma=0.0)
    clearance = np.full((t, 21), 10.0)
    clearance[:, im.BODY_VERTEX_NAMES.index("l_ankle")] = 0.0
    con = im.ContactPatches.none(t)
    con.activation[:, 0] = np.linspace(0.0, 1.0, t)
    con.point[:, 0] = body[:, im.BODY_VERTEX_NAMES.index("l_heel")] * [1.0, 1.0, 0.0]
    data = im.build_interaction_mesh(body, cand, SIGMA, contacts=con, clearance=clearance, settings=st)
    om = dict(zip(im.BODY_VERTEX_NAMES, data.omega.T, strict=True))
    np.testing.assert_allclose(om["l_ankle"], 1.0 * (1.0 + 3.0), atol=1e-12)  # omega_base * (1 + beta) at the terrain
    np.testing.assert_allclose(om["r_ankle"], 1.0, atol=1e-9)
    np.testing.assert_allclose(om["head"], 0.25, atol=1e-9)
    np.testing.assert_allclose(om["pelvis"], 0.5, atol=1e-9)
    for name in ("l_heel", "l_toe"):  # (1 - a_c): the anchor rows place these, the mesh lets go
        np.testing.assert_allclose(om[name], 1.0 - con.activation[:, 0], atol=1e-9)
    np.testing.assert_allclose(om["r_heel"], 1.0, atol=1e-9)
    assert om["l_heel"][-1] == 0.0
    assert np.abs(data.energy(data.body_ref)).max() < 1e-12


def test_interaction_mesh_gn_matches_autodiff_and_finite_differences(scene):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    _, body, cand = scene
    data = im.build_interaction_mesh(body, cand, SIGMA)
    t, nv, weight = 17, 9, 3.5
    a_t, c_t, k_t = jnp.asarray(data.A[t]), jnp.asarray(data.C[t]), float(data.K[t])
    rng = np.random.default_rng(2)
    base, lin = jnp.asarray(SIGMA * body[t]), jnp.asarray(rng.normal(size=(21, 3, nv)))
    quad = jnp.asarray(0.3 * rng.normal(size=(21, 3, nv)))

    def points(q):  # a smooth, non-linear stand-in for forward kinematics
        return base + lin @ q + quad @ jnp.sin(q)

    def energy(q):
        b = points(q)
        return weight * (jnp.sum(b * (a_t @ b + 2.0 * c_t)) + k_t)

    q = jnp.asarray(0.2 * rng.normal(size=nv))
    jac = jax.jacfwd(points)(q)
    h, g, e = im.interaction_mesh_gn(points(q), jac, a_t, c_t, weight, k_t)
    assert h.shape == (nv, nv) and g.shape == (nv,)
    assert float(e) == pytest.approx(float(energy(q)), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(np.asarray(g), np.asarray(jax.grad(energy)(q)), rtol=1e-10, atol=1e-10)
    eps = 1e-6
    fd = np.array(
        [
            (float(energy(q + eps * jnp.eye(nv)[i])) - float(energy(q - eps * jnp.eye(nv)[i]))) / (2 * eps)
            for i in range(nv)
        ]
    )
    np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-6, atol=1e-6)
    # Gauss-Newton Hessian: 2 w J^T (A x I3) J, symmetric positive semi-definite, exact for linear kinematics
    np.testing.assert_allclose(
        np.asarray(h), 2 * weight * np.einsum("kan,kl,lam->nm", np.asarray(jac), data.A[t], np.asarray(jac)), atol=1e-9
    )
    np.testing.assert_allclose(np.asarray(h), np.asarray(h).T, atol=1e-10)
    assert np.linalg.eigvalsh(np.asarray(h)).min() > -1e-9

    def linear_energy(q):
        b = base + lin @ q
        return weight * (jnp.sum(b * (a_t @ b + 2.0 * c_t)) + k_t)

    h_lin, g_lin, e_lin = im.interaction_mesh_gn(base + lin @ q, lin, a_t, c_t, weight, k_t)
    np.testing.assert_allclose(np.asarray(h_lin), np.asarray(jax.hessian(linear_energy)(q)), rtol=1e-9, atol=1e-9)
    dq = jnp.asarray(0.1 * rng.normal(size=nv))  # the quadratic model is the energy itself
    model = float(e_lin) + float(g_lin @ dq) + 0.5 * float(dq @ h_lin @ dq)
    assert model == pytest.approx(float(linear_energy(q + dq)), rel=1e-10, abs=1e-10)
    # zero energy and zero gradient at the scaled human
    h0, g0, e0 = jax.jit(im.interaction_mesh_gn)(base, lin, a_t, c_t, weight, k_t)
    assert abs(float(e0)) < 1e-11 and np.abs(np.asarray(g0)).max() < 1e-10


def test_topology_rebuilds_are_cross_faded(scene):
    _, body, cand = scene
    quiet = {"rebuild_disp": 1e9, "omega_sigma": 0.0}
    fade = im.build_interaction_mesh(body, cand, SIGMA, settings=im.InteractionMeshSettings(stride=5, fade=3, **quiet))
    jump = im.build_interaction_mesh(body, cand, SIGMA, settings=im.InteractionMeshSettings(stride=5, fade=1, **quiet))
    keep = im.build_interaction_mesh(
        body, cand, SIGMA, settings=im.InteractionMeshSettings(stride=10**6, fade=1, **quiet)
    )
    np.testing.assert_array_equal(np.flatnonzero(fade.rebuild), np.arange(0, len(body), 5))
    assert keep.rebuild.sum() == 1
    t0 = 5  # the first rebuild: `keep` holds the old topology at every frame, `jump` the new one from frame 5 on
    assert np.abs(jump.A[t0] - keep.A[t0]).max() > 1e-3, "the rebuild did not change the topology"
    for arr in ("A", "C", "K"):
        new, old, mix = getattr(jump, arr), getattr(keep, arr), getattr(fade, arr)
        np.testing.assert_allclose(mix[t0 - 1], old[t0 - 1], atol=1e-12)
        np.testing.assert_allclose(mix[t0], (new[t0] + 2 * old[t0]) / 3, atol=1e-12)
        np.testing.assert_allclose(mix[t0 + 1], (2 * new[t0 + 1] + old[t0 + 1]) / 3, atol=1e-12)
        np.testing.assert_allclose(mix[t0 + 2], new[t0 + 2], atol=1e-12)
    # no pop: the change a rebuild causes at its own frame (against the old topology at that frame) is a third of
    # the change without the fade, two thirds one frame later
    change = lambda d, t: np.abs(d.A[t] - keep.A[t]).max()  # noqa: E731
    assert change(fade, t0) == pytest.approx(change(jump, t0) / 3, rel=1e-9)
    assert change(fade, t0 + 1) == pytest.approx(2 * change(jump, t0 + 1) / 3, rel=1e-9)
    assert change(fade, t0 - 1) == 0.0
    # every topology has zero energy at the scaled human, so the blend has too
    assert np.abs(fade.energy(fade.body_ref)).max() < 1e-12
    # a contact that starts, and a vertex that moved more than 10 cm, force a rebuild at once
    con = im.ContactPatches.none(len(body))
    con.activation[7:, 2] = 1.0
    con.point[:, 2] = body[:, im.BODY_VERTEX_NAMES.index("l_palm")] - [0.0, 0.0, 0.05]
    forced = im.build_interaction_mesh(
        body, cand, SIGMA, contacts=con, settings=im.InteractionMeshSettings(stride=5, **quiet)
    )
    assert forced.rebuild[7] and not fade.rebuild[7]
    anchor = SIGMA * con.point[7, 2]  # the anchor is a terrain vertex from 10 frames before the contact
    assert np.abs(forced.terrain[0] - anchor).sum(axis=-1).min() < 1e-12
    fast = body + np.array([0.12, 0.0, 0.0]) * np.arange(len(body))[:, None, None]  # 12 cm more per frame
    assert im.build_interaction_mesh(fast, cand, 1.0, settings=im.InteractionMeshSettings(stride=5)).rebuild.all()
    assert not im.build_interaction_mesh(body, cand, 1.0, settings=im.InteractionMeshSettings(stride=5)).rebuild.all()


def test_space_warp_is_exact_at_terrain_features(scene):
    _, body, cand = scene
    v, pinned = cand.points, cand.pinned
    assert pinned.any() and (~pinned).any()
    w = im.warp_to_terrain_scale(SIGMA * v, v, SIGMA, 1.0, pinned=pinned)
    np.testing.assert_allclose(w[pinned], v[pinned], atol=1e-9)  # W(sigma * v_k) == v_k on the obstacles
    np.testing.assert_allclose(w[~pinned, 2], v[~pinned, 2], atol=1e-9)  # the floor keeps its height
    np.testing.assert_allclose(im.warp_to_terrain_scale(SIGMA * v, v, SIGMA, 1.0), v, atol=1e-9)  # all pinned
    for same in ("leg", SIGMA):  # a terrain scaled with the robot: the identity
        np.testing.assert_array_equal(
            im.warp_to_terrain_scale(SIGMA * body, v, SIGMA, same, pinned=pinned), SIGMA * body
        )
    half = im.warp_to_terrain_scale(SIGMA * v, v, SIGMA, 0.9, pinned=pinned)
    np.testing.assert_allclose(half[pinned], 0.9 * v[pinned], atol=1e-9)
    with pytest.raises(ValueError):
        im.warp_to_terrain_scale(body, v, SIGMA, "chain")
    # smooth: a small move of a point moves its image by a similar amount
    p = SIGMA * body[10]
    dw = im.warp_to_terrain_scale(p + 1e-4, v, SIGMA, 1.0, pinned=pinned) - im.warp_to_terrain_scale(
        p, v, SIGMA, 1.0, pinned=pinned
    )
    assert np.abs(dw).max() < 1e-3
    # far above everything the body is not stretched: the displacement is nearly the same for every vertex
    high = SIGMA * body[10] + [0.0, 0.0, 50.0]
    disp = im.warp_to_terrain_scale(high, v, SIGMA, 1.0, pinned=pinned) - high
    assert np.ptp(disp, axis=0).max() < 0.02

    # the true-size terrain goes through the same (A, C) interface
    true = im.build_interaction_mesh(body, cand, SIGMA, terrain_scale=1.0)
    leg = im.build_interaction_mesh(body, cand, SIGMA, terrain_scale="leg")
    assert true.A.shape == leg.A.shape and true.C.shape == leg.C.shape and true.terrain_scale == 1.0
    assert leg.terrain_scale == SIGMA
    assert np.abs(true.energy(true.body_ref)).max() < 1e-12
    used = true.terrain[true.terrain_mask]
    on_obstacle = np.abs(used[:, None] - v[pinned][None]).sum(axis=-1).min(axis=1) < 1e-9
    assert on_obstacle.any()  # the robot's terrain vertices are the obstacle's true vertices
    assert np.allclose(used[~on_obstacle, 2], 0.0, atol=1e-9)  # the rest lie on the floor
    assert used[:, 2].max() == pytest.approx(0.4, abs=1e-9) and leg.terrain[leg.terrain_mask][
        :, 2
    ].max() == pytest.approx(0.4 * SIGMA, abs=1e-9)
