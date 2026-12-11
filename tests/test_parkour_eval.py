"""The honest parkour metrics: the dense visual-mesh surface (coverage of every link, RP1's upper foot and G1's
rubber hand included), mesh penetration against the full-resolution mesh, terrain edges inside link hulls,
penetration between frames, sole tilt / coverage / stance motion, semantic contact and wrong-face contacts (a sole on
a steep curved-ramp band is none, a sole on a box side or a toe in a riser is one), anchor patch ids of another
segmentation version found again, the smoothness metrics (a smooth swing against a sawtooth and a one-frame spike),
touch-down snapping (a quintic landing against a one-frame snap, robot and human), the planned footholds (slope
anchors turned towards the fall line, foot anchors on walls) and the foot's turn from the pelvis heading, the pooled
summary, and the known failures of the existing (and the V4 / V5) results when they are on disk."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from emr import params, paths
from emr.eval import parkour as ev
from emr.geometry.terrain import Heightfield, segment_terrain
from emr.tasks.parkour import ParkourResult

pytest.importorskip("mujoco")

ROBOTS = ("unitree_g1", "roboparty_rp1")
HAND = {"unitree_g1": "left_wrist_yaw_link", "roboparty_rp1": "left_wrist_pitch_link"}


def _needs(robot: str) -> pytest.MarkDecorator:
    path = params.ROBOTS[robot].model_path
    return pytest.mark.skipif(path is None or not path.is_file(), reason=f"{robot} assets not fetched")


both = pytest.mark.parametrize("robot", [pytest.param(r, marks=_needs(r)) for r in ROBOTS])


def _q(robot: str, root: np.ndarray, quat: np.ndarray | None = None) -> np.ndarray:
    """Zero-joint configurations ``[T, 7 + n]`` with root positions ``root [T, 3]`` (and wxyz quaternions)."""
    root = np.atleast_2d(np.asarray(root, dtype=np.float64))
    q = np.zeros((len(root), 7 + len(ev.robot_surface(robot).mj.joint_names)))
    q[:, :3] = root
    q[:, 3:7] = [1.0, 0.0, 0.0, 0.0] if quat is None else quat
    return q


def _world(surface: ev.DenseRobotSurface, q: np.ndarray) -> np.ndarray:
    """Every dense surface point of the first configuration, in the world."""
    p = surface.pose(q[:1])
    return np.concatenate(
        [p["geom_pos"][0, g] + pts @ p["geom_mat"][0, g].T for g, pts in enumerate(surface.geom_points)]
    )


def _lowest(robot: str, quat: np.ndarray | None = None) -> float:
    """Lowest point of the robot with its root at the origin."""
    return float(_world(ev.robot_surface(robot), _q(robot, np.zeros(3), quat))[:, 2].min())


def _result(robot: str, q: np.ndarray, terrain: Heightfield, contacts: np.ndarray | None = None) -> ParkourResult:
    mj = ev.robot_surface(robot).mj
    meta = {"terrain_scale": 1.0, "effectors": ["left_foot", "right_foot"]}
    return ParkourResult(robot, 30.0, q, list(mj.joint_names), mj.config.root_link, {}, meta, terrain, contacts)


def _feet(robot: str) -> list[SimpleNamespace]:
    links = ev.robot_surface(robot).mj.foot_links
    return [
        SimpleNamespace(name=f"{side}_foot", kind="foot", human=f"{side}_foot", robot=(link,))
        for side, link in zip(("left", "right"), links, strict=True)
    ]


def _floor(z: float = 0.0, half: float = 2.0, dx: float = 0.05) -> Heightfield:
    return Heightfield.flat(half=half, z=z, dx=dx)


def _pitch(deg: float) -> np.ndarray:
    return np.array([np.cos(np.radians(deg) / 2), 0.0, np.sin(np.radians(deg) / 2), 0.0])


def _yaw(deg: np.ndarray) -> np.ndarray:
    a = np.radians(np.asarray(deg, dtype=np.float64)) / 2
    return np.stack([np.cos(a), np.zeros_like(a), np.zeros_like(a), np.sin(a)], axis=-1)


# ------------------------------------------------------------------------------------------- the dense surface


@both
def test_dense_surface_covers_every_vertex_of_every_link(robot):
    from scipy.spatial import ConvexHull, cKDTree

    s = ev.robot_surface(robot)
    m = s.mj.model
    assert len(s.geom_ids) == len(s.mj.visual_geoms) > 20 and s.num_points > 50_000
    assert {m.body(int(b)).name for b in m.geom_bodyid[s.geom_ids]} == set(s.links)
    worst = 0.0
    for g, pts in enumerate(s.geom_points):
        v = s.geom_vertices[g]
        tree = cKDTree(pts)
        worst = max(worst, float(tree.query(v)[0].max()))
        assert tree.query(v[ConvexHull(v).vertices])[0].max() < 1e-12  # the extreme points are kept exactly
        assert np.linalg.norm(pts - s.centers[g], axis=1).max() <= s.radii[g] + 1e-9
    assert worst <= ev.MESH_SPACING * np.sqrt(3.0) + 1e-9  # no mesh vertex is farther than a voxel diagonal
    # the links the solver's point sets missed: the whole foot (RP1: the housing above the sole slab) and the hand
    foot = s.link_points(s.mj.foot_links[0])
    assert (foot[:, 2] > -0.02).sum() > 500 and (foot[:, 2] < -0.026).sum() > 500
    assert foot[:, 2].max() > 0.02 and foot[:, 2].min() < -0.03
    hand = s.link_points(HAND[robot])
    assert len(hand) > 1000 and np.ptp(hand, axis=0).max() > 0.1


def _wall(x_cut: float, top: float) -> Heightfield:
    """Solid up to ``top`` for x > x_cut (a one-cell ramp), a floor far below before it."""
    xs = x_cut + (np.arange(101) - 50) * 0.02
    h = np.where(xs[:, None] <= x_cut + 1e-9, -2.0, top) * np.ones((1, 101))
    return Heightfield(h, (xs[0], -1.0), 0.02)


@both
def test_mesh_penetration_matches_the_full_resolution_mesh_on_foot_and_hand(robot):
    """Walls through the standing robot's feet and hands: the depth of each foot geom (RP1: the sole slab and the
    upper housing) and of each hand geom, measured on the dense samples, is that of its deepest mesh vertex."""
    s = ev.robot_surface(robot)
    p = s.pose(_q(robot, np.zeros(3)))
    hand_x = np.median((p["body_pos"][0, s.mj.model.body(HAND[robot]).id] + s.link_points(HAND[robot]))[:, 0])
    cases = ((s.mj.foot_links, _wall(0.0, -0.6), 4), ((HAND[robot],), _wall(float(hand_x), 2.0), 1))
    for links, wall, at_least in cases:
        pen = ev.mesh_penetration(s, wall, p["geom_pos"], p["geom_mat"])
        checked = 0
        for g, link in enumerate(s.geom_link):
            if link not in links:
                continue
            w = p["geom_pos"][0, g] + s.geom_vertices[g] @ p["geom_mat"][0, g].T
            inside = w[w[:, 2] < wall.height(w[:, :2])]
            ref = float(np.maximum(-ev._sdf_exact(wall, inside)[0], 0.0).max()) if len(inside) else 0.0
            assert pen["geom_depth"][g] == pytest.approx(ref, abs=1e-3)
            if ref > 0.02:  # this geom reaches well into the wall: its depth is how far it is past the wall face
                face = wall.min_point[0] + 50 * wall.dx
                assert w[:, 0].max() - face - wall.dx - 1e-3 <= ref <= w[:, 0].max() - face
                checked += 1
        assert checked >= (at_least if robot == "roboparty_rp1" else min(at_least, 2))  # RP1: two geoms per foot
        assert pen["depth"][0] == pytest.approx(pen["geom_depth"].max()) and pen["worst"][2] == pen["depth"][0]


@both
def test_a_floor_raised_into_the_soles_is_measured_to_the_millimetre(robot):
    low = _lowest(robot)
    t = 6
    res = _result(robot, _q(robot, np.zeros((t, 3))), _floor(low + 0.012))
    m = ev.honest_metrics(res, effectors=[])
    assert m["pen_mesh_max_mm"] == pytest.approx(12.0, abs=0.05)
    assert m["pen_mesh_p99_mm"] == pytest.approx(12.0, abs=0.05)
    assert m["pen_frames_pct_5mm"] == 100.0 and m["pen_frames_pct_10mm"] == 100.0 and m["pen_frames_pct_20mm"] == 0.0
    assert m["pen_swept_max_mm"] == pytest.approx(12.0, abs=0.05) and m["pen_mutual_max_mm"] >= m["pen_mesh_max_mm"]
    feet = set(ev.robot_surface(robot).mj.foot_links)
    assert set(m["per_link_pen_max_mm"]) == feet and m["worst"]["mesh"]["link"] in feet
    clear = ev.honest_metrics(_result(robot, _q(robot, np.zeros((t, 3))), _floor(low - 0.001)), effectors=[])
    assert clear["pen_mesh_max_mm"] == 0.0 and clear["pen_mutual_max_mm"] == 0.0 and clear["per_link_pen_max_mm"] == {}


# ------------------------------------------------------------------------- terrain edges inside the links


def test_edge_penetration_is_the_depth_inside_the_hull():
    cube = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.1, 0.1)])
    nrm, off = ev.hull_planes(cube)
    assert nrm.shape == (6, 3) and np.allclose(np.abs(off), 0.1)
    stub = SimpleNamespace(geom_ids=np.arange(1), hulls=[(nrm, off)], centers=np.zeros((1, 3)), radii=np.array([0.2]))
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # the cube turned 90 deg about z
    pos = np.array([[[1.0, 2.0, 0.5]], [[1.0, 2.0, 0.5]], [[5.0, 5.0, 5.0]]])
    mat = np.stack([np.eye(3), rot, np.eye(3)])[:, None]
    edge = np.array([[1.0, 2.07, 0.5], [1.0, 2.0, 0.59], [1.0, 2.15, 0.5], [3.0, 3.0, 3.0]])  # 3 cm, 1 cm deep, out
    out = ev.edge_penetration(stub, edge, pos, mat)
    assert np.allclose(out["depth"], [0.03, 0.03, 0.0]) and out["geom_depth"][0] == pytest.approx(0.03)
    assert out["worst"][0] == 0 and out["worst"][2] == pytest.approx(0.03)
    assert ev.edge_penetration(stub, np.zeros((0, 3)), pos, mat)["depth"].max() == 0.0
    # many facets: the reduced hull stays inside the true one and within a fraction of a millimetre of it
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(4000, 3))
    ball = 0.1 * ball / np.linalg.norm(ball, axis=1, keepdims=True)
    n2, o2 = ev.hull_planes(ball)
    assert len(n2) < 1100
    probe = 0.97 * ball[:200]
    depth = -(probe @ n2.T + o2).max(axis=1)
    assert np.all(depth > 0.0015) and np.all(depth <= 0.003 + 1e-9)


@_needs("unitree_g1")
def test_a_blade_between_the_vertices_of_the_g1_hand_is_caught_by_the_edge_check():
    """A thin ridge 15 mm into the rubber hand: no mesh vertex is inside it, the terrain edge is inside the hand."""
    robot = "unitree_g1"
    s = ev.robot_surface(robot)
    w = _world(s, _q(robot, np.zeros(3)))
    hand = w[(np.abs(w[:, 0] - 0.28) < 0.006) & (w[:, 1] > 0.05) & (w[:, 2] > -0.2)]
    assert len(hand) > 20  # the left hand crosses x = 0.28 in the zero pose
    tip = hand[:, 2].min() + 0.015
    xs = -1.0 + np.arange(101) * 0.02
    h = np.full((101, 101), -2.0)
    h[np.argmin(np.abs(xs - 0.28)), :] = tip
    blade = Heightfield(h, (-1.0, -1.0), 0.02)
    seg = segment_terrain(blade)
    ridge = np.isclose(seg.convex_edges[:, 2], tip)
    assert ridge.sum() > 150 and np.allclose(seg.convex_edges[ridge, 0], 0.28)
    m = ev.honest_metrics(_result(robot, _q(robot, np.zeros((3, 3))), blade), effectors=[], seg=seg)
    assert m["pen_mesh_max_mm"] < 1.0  # the blade is 0.3 mm thick there: the vertices miss it
    assert 11.0 <= m["pen_edge_in_hull_max_mm"] <= 30.0 and m["pen_mutual_max_mm"] == m["pen_edge_in_hull_max_mm"]
    assert m["worst"]["edge_in_hull"]["link"] in ("left_wrist_yaw_link", "right_wrist_yaw_link")
    assert {"left_wrist_yaw_link", "right_wrist_yaw_link"} <= set(m["per_link_pen_max_mm"])
    assert m["pen_mutual_frames_pct_10mm"] == 100.0 and m["pen_frames_pct_10mm"] == 0.0


# ------------------------------------------------------------------------------------------ between frames


def test_interpolation_is_linear_with_slerp_on_the_root():
    q = np.zeros((3, 9))
    q[:, 3:7] = _yaw(np.array([0.0, 90.0, 90.0]))
    q[:, 0] = [0.0, 1.0, 3.0]
    q[:, 7] = [0.0, 0.4, 0.4]
    sub = ev.interpolate_configurations(q, 4)
    assert sub.shape == (6, 9)
    assert np.allclose(sub[:, 0], [0.25, 0.5, 0.75, 1.5, 2.0, 2.5]) and np.allclose(sub[:3, 7], [0.1, 0.2, 0.3])
    assert np.allclose(sub[:3, 3:7], _yaw(np.array([22.5, 45.0, 67.5]))) and np.allclose(sub[3:, 3:7], q[1, 3:7])
    assert np.allclose(ev.slerp(q[0, 3:7], -q[1, 3:7], 0.5), _yaw(np.array(45.0)))  # the short way
    assert ev.interpolate_configurations(q[:1], 4).shape == (0, 9)
    assert ev.interpolate_configurations(q, 1).shape == (0, 9)


@_needs("unitree_g1")
def test_a_wall_crossed_between_two_frames_is_caught_by_the_swept_check():
    robot = "unitree_g1"
    low = _lowest(robot)
    xs = -2.0 + np.arange(81) * 0.05
    h = np.full((81, 81), low - 0.001)
    h[np.abs(xs) <= 0.05 + 1e-9, :] = low + 0.3  # a 30 cm wall across the path
    wall = Heightfield(h, (-2.0, -2.0), 0.05)
    q = _q(robot, np.array([[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0]]))  # before and behind the wall, one frame apart
    m = ev.honest_metrics(_result(robot, q, wall), effectors=[])
    assert m["pen_mesh_max_mm"] == 0.0 and m["pen_frames_pct_5mm"] == 0.0
    assert m["pen_swept_max_mm"] > 20.0
    assert ev.honest_metrics(_result(robot, q, wall), effectors=[], substeps=1)["pen_swept_max_mm"] == 0.0


# ------------------------------------------------------------------------------- soles and stance motion


@both
def test_sole_geometry_comes_from_the_foot_mesh(robot):
    s = ev.robot_surface(robot)
    for eff in _feet(robot):
        geo = s.effector(eff.name, eff.kind, eff.robot[0])
        assert geo.normal[2] < -0.99 and abs(geo.forward[0]) > 0.99 and geo.forward[0] > 0  # down, toes forward
        assert abs(geo.normal @ geo.forward) < 1e-9 and len(geo.sole_points) > 100
        pts = s.link_points(eff.robot[0])
        assert np.allclose(geo.sole_points @ geo.normal, (pts @ geo.normal).max())  # on the bottom plane
        length = np.ptp(geo.sole_points @ geo.forward)
        assert 0.17 < length < 0.24 and length <= np.ptp(pts @ geo.forward) + 1e-9  # the flat part of the foot
        assert len(geo.probe_points) > 500
    hand = s.effector("left_hand", "hand", HAND[robot])
    assert hand.normal[1] < -0.8 and len(hand.sole_points) == 0  # the left palm faces the body in the zero pose


@both
def test_flat_stance_has_a_flat_covered_still_sole(robot):
    t = 13
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 1e-4], (t, 1)))
    m = ev.honest_metrics(_result(robot, q, _floor(), np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    tilt, cover = (0.2, 95.0) if robot == "unitree_g1" else (2.5, 60.0)
    assert m["sole_tilt_flat_p50_deg"] < tilt and m["sole_coverage_flat_pct"] > cover
    assert m["sole_flat_frames"] == 2 * (t - 4) == m["stance_frames"] and m["sole_slope_frames"] == 0
    assert m["sole_gap_p90_mm"] < 8.0 and m["stance_drift_p95_mm"] < 1e-6 and m["stance_yaw_drift_p95_deg"] < 1e-6
    assert m["foot_ang_vel_p99_dps"] < 1e-4 and m["pen_mesh_max_mm"] == 0.0
    assert "semantic_foot_contact_acc_pct" not in m  # no clip: no human-side metrics
    assert m["honest_effectors"]["left_foot"]["robot_touch_pct"] == 100.0


@both
def test_a_foot_on_its_toes_or_turning_on_the_spot_is_seen(robot):
    t = 13
    quat = _pitch(20.0)  # toes down
    z = -_lowest(robot, quat) + 1e-4
    q = _q(robot, np.tile([0.0, 0.0, z], (t, 1)), quat)
    m = ev.honest_metrics(_result(robot, q, _floor(), np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["sole_tilt_flat_p50_deg"] == pytest.approx(20.0, abs=2.0) and m["sole_coverage_flat_pct"] < 20.0
    assert m["sole_gap_p90_mm"] > 40.0 and m["honest_effectors"]["left_foot"]["robot_touch_pct"] == 100.0
    # the whole robot turns 1 deg per frame about the vertical through its root: the planted feet slide and yaw
    quat = _yaw(np.arange(t) - (t - 1) / 2)
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 1e-4], (t, 1)), quat)
    m = ev.honest_metrics(_result(robot, q, _floor(), np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["stance_yaw_drift_p95_deg"] == pytest.approx(3.8, abs=0.3)  # frames 2..10: -4..4 deg from their mean
    assert m["foot_ang_vel_p99_dps"] == pytest.approx(30.0, abs=0.2) and m["stance_drift_p95_mm"] > 5.0
    assert m["sole_tilt_flat_p50_deg"] < 2.5


@both
def test_a_level_foot_over_a_slope_is_tilted_against_the_slope_patch(robot):
    t = 9
    xs = -2.0 + np.arange(81) * 0.05
    slope = Heightfield(np.tan(np.radians(20.0)) * xs[:, None] * np.ones((1, 81)), (-2.0, -2.0), 0.05)
    assert [p.kind for p in segment_terrain(slope).patches] == ["slope"]
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 0.08], (t, 1)))
    m = ev.honest_metrics(_result(robot, q, slope, np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["sole_slope_frames"] == 2 * (t - 4) and m["sole_flat_frames"] == 0
    assert m["sole_tilt_slope_p50_deg"] == pytest.approx(20.0, abs=2.0)
    assert m["sole_tilt_slope_p90_deg"] == pytest.approx(20.0, abs=2.0) and m["sole_coverage_slope_pct"] < 30.0
    assert "sole_tilt_flat_p50_deg" not in m


# ---------------------------------------------------------------------------------------- semantic contact


def _human(ankles: np.ndarray, t: int) -> SimpleNamespace:
    """A stand-in clip: ankles ``[2, 3]`` (left, right) held for ``t`` frames, the knees 40 cm above them."""
    names = ("left_shin", "left_foot", "right_shin", "right_foot")
    pos = np.stack([ankles[0] + [0, 0, 0.4], ankles[0], ankles[1] + [0, 0, 0.4], ankles[1]])
    motion = SimpleNamespace(
        fps=30.0, positions=np.tile(pos, (t, 1, 1)), parents=np.array([-1, 0, -1, 2]), index=names.index
    )
    return SimpleNamespace(motion=motion, terrain=None)


def _ankles(robot: str, q: np.ndarray) -> np.ndarray:
    s = ev.robot_surface(robot)
    p = s.pose(q[:1])
    return np.stack([p["body_pos"][0, s.mj.model.body(link).id] for link in s.mj.foot_links])


@_needs("unitree_g1")
def test_semantic_contact_needs_the_patch_the_anchor_and_the_normal():
    robot, t = "unitree_g1", 10
    lab = np.ones((t, 2), dtype=bool)
    z0 = -_lowest(robot) + 1e-4
    q = _q(robot, np.tile([0.0, 0.0, z0], (t, 1)))
    under = _ankles(robot, q) * [1.0, 1.0, 0.0] + [0.0, 0.0, 0.1]  # human ankles 10 cm above the floor, same xy
    res = _result(robot, q, _floor(), lab)
    m = ev.honest_metrics(res, _human(under, t), effectors=_feet(robot))
    assert m["semantic_foot_contact_acc_pct"] == 100.0 and m["wrong_face_foot_pct"] == 0.0
    assert m["semantic_foot_frames"] == 2 * t and m["foot_anchor_err_p50_mm"] < 0.5
    assert all(m[f"semantic_foot_{k}_pct"] == 100.0 for k in ("touch", "patch", "anchor", "normal"))
    # 8 cm away from the human's spot: same patch, wrong place
    m = ev.honest_metrics(res, _human(under + [0.08, 0.0, 0.0], t), effectors=_feet(robot))
    assert m["semantic_foot_contact_acc_pct"] == 0.0 and m["semantic_foot_anchor_pct"] == 0.0
    assert m["semantic_foot_patch_pct"] == 100.0 and m["foot_anchor_err_p50_mm"] == pytest.approx(80.0, abs=1.0)
    assert m["wrong_face_foot_pct"] == 0.0
    # an anchor carried by the result replaces the human median
    far = [
        {"effector": e.name, "start": 0, "stop": t, "patch_id": 0, "point": under[i] + [0.3, 0.0, 0.0]}
        for i, e in enumerate(_feet(robot))
    ]
    m = ev.honest_metrics(res, _human(under, t), effectors=_feet(robot), anchors=far)
    assert m["semantic_foot_anchor_pct"] == 0.0 and m["foot_anchor_err_p50_mm"] == pytest.approx(300.0, abs=1.0)
    # floating 5 cm above the spot: no touch
    hover = _result(robot, _q(robot, np.tile([0.0, 0.0, z0 + 0.05], (t, 1))), _floor(), lab)
    m = ev.honest_metrics(hover, _human(under, t), effectors=_feet(robot))
    assert m["semantic_foot_contact_acc_pct"] == 0.0 and m["semantic_foot_touch_pct"] == 0.0
    # standing on the toe tips at the right spot: it touches the right patch (the old metric's "contact") but the
    # sole is 25 deg off the patch
    quat = _pitch(25.0)
    qt = _q(robot, np.tile([0.0, 0.0, -_lowest(robot, quat) + 1e-4], (t, 1)), quat)
    toes = _ankles(robot, qt) * [1.0, 1.0, 0.0] + [0.0, 0.0, 0.1]
    m = ev.honest_metrics(_result(robot, qt, _floor(), lab), _human(toes, t), effectors=_feet(robot))
    assert m["semantic_foot_touch_pct"] == 100.0 and m["semantic_foot_patch_pct"] == 100.0
    assert m["semantic_foot_normal_pct"] == 0.0 and m["semantic_foot_contact_acc_pct"] == 0.0


@_needs("unitree_g1")
def test_a_foot_beside_the_box_the_human_stands_on_is_a_wrong_face_contact():
    robot, t = "unitree_g1", 10
    xs = -2.0 + np.arange(81) * 0.05
    h = np.zeros((81, 81))
    h[xs >= 0.25 - 1e-9, :] = 0.3  # a 30 cm step up at x = 0.2 .. 0.25
    step = Heightfield(h, (-2.0, -2.0), 0.05)
    seg = segment_terrain(step)
    top = next(p for p in seg.patches if p.kind == "support")
    lab = np.ones((t, 2), dtype=bool)
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 1e-4], (t, 1)))  # on the floor in front of the step
    on_top = _ankles(robot, q) * [0.0, 1.0, 0.0] + [0.45, 0.0, 0.4]  # the human stands on the step
    m = ev.honest_metrics(_result(robot, q, step, lab), _human(on_top, t), effectors=_feet(robot), seg=seg)
    assert m["semantic_foot_touch_pct"] == 100.0  # "in contact" for the old metric
    assert m["semantic_foot_patch_pct"] == 0.0 and m["semantic_foot_contact_acc_pct"] == 0.0
    assert m["wrong_face_foot_pct"] == 100.0 and m["wrong_face_foot_frames"] == 2 * t
    assert m["foot_anchor_err_p50_mm"] > 300.0
    # the toes pressed against the riser while the human stands on the floor patch... is a different patch too
    assert seg.vote_patch(np.tile([0.45, 0.1, 0.3], (4, 1)), np.tile([0.0, 0.0, 1.0], (4, 1)))[0] == top.patch_id
    # the robot on the step with the human: right
    up = _q(robot, np.tile([0.45, 0.0, 0.3 - _lowest(robot) + 1e-4], (t, 1)))
    m = ev.honest_metrics(
        _result(robot, up, step, lab), _human(_ankles(robot, up) * [1, 1, 0] + [0, 0, 0.4], t), effectors=_feet(robot)
    )
    assert m["semantic_foot_contact_acc_pct"] == 100.0 and m["wrong_face_foot_pct"] == 0.0


def _steep_band_course(deg: float = 63.0) -> tuple[Heightfield, Any]:
    """Level ground, a planar ramp of ``deg`` rising along x from -0.5 m to 0.5 m (the steep band of a curved ramp:
    ``n_z`` 0.45 at 63 deg, a slope by the segmentation, not a wall) and a level top behind it."""
    xs = -2.0 + np.arange(81) * 0.05
    h = np.clip(xs + 0.5, 0.0, 1.0)[:, None] * np.tan(np.radians(deg)) * np.ones((1, 81))
    hf = Heightfield(h, (-2.0, -2.0), 0.05)
    return hf, segment_terrain(hf)


def _soles_on(robot: str, normal: np.ndarray, at: np.ndarray, t: int) -> np.ndarray:
    """``[t, 7 + n]`` zero-joint configurations pitched so that the soles face the plane through ``at [3]`` with
    outward ``normal`` (in the x-z plane, facing -x), the ankles' midpoint over ``at`` and the robot's lowest point
    along the normal 0.1 mm off the plane (the body stands square off it)."""
    s = ev.robot_surface(robot)
    normal = np.asarray(normal, dtype=np.float64)
    offset = float(normal @ at)
    q = _q(robot, np.zeros(3), _pitch(-np.degrees(np.arccos(normal[2]))))
    q[0, :3] = at - _ankles(robot, q).mean(axis=0)
    gap = float((_world(s, q) @ normal).min()) - offset
    q[0, :3] += (1e-4 - gap) * normal
    return np.repeat(q, t, axis=0)


def _plane_anchors(robot: str, q: np.ndarray, patch: Any, t: int, pid: int | None = None) -> list[dict[str, Any]]:
    """Foot anchors over all ``t`` frames at the robot's ankles projected onto ``patch`` (stored id ``pid``)."""
    return [
        {"effector": e.name, "start": 0, "stop": t, "patch_id": patch.patch_id if pid is None else pid,
         "point": patch.project(ank).tolist(), "normal": patch.normal.tolist()}
        for e, ank in zip(_feet(robot), _ankles(robot, q), strict=True)
    ]  # fmt: skip


def test_a_stored_patch_id_of_another_segmentation_is_found_again():
    """Patch ids index the segmentation of the code that solved a result: an id that does not hold the anchor's
    point (another patch, past the last one) is found again at the point; at a crease both patches hold it, and the
    anchor's normal picks the one it is on. An id that holds its point stays, a negative one (no patch) too."""
    hf, seg = _slope_course()
    floor = next(p for p in seg.patches if p.kind != "wall" and p.normal[2] > 0.99 and p.z_range[1] < 0.01)
    slope = next(p for p in seg.patches if p.kind == "slope")
    box = next(p for p in seg.patches if p.normal[2] > 0.99 and p.z_range[0] > 0.3)
    spots = {floor.patch_id: (-1.0, 1.0), slope.patch_id: (1.0, 0.3), box.patch_id: (-1.5, -1.5)}
    n_p = len(seg.patches)
    for pid, xy in spots.items():
        p = seg.patches[pid]
        point = p.project(np.array([*xy, hf.height(np.array([xy]))[0]]))
        a = {"effector": "left_foot", "start": 0, "stop": 9, "patch_id": pid, "point": point.tolist()}
        assert ev.anchor_patch(seg, a) == pid and ev.anchor_patch(seg, {**a, "normal": p.normal.tolist()}) == pid
        for stale in ((pid + 1) % n_p, (pid + 3) % n_p, n_p + 4):
            assert ev.anchor_patch(seg, {**a, "patch_id": stale}) == pid
            assert ev.anchor_patch(seg, {**a, "patch_id": stale, "normal": p.normal.tolist()}) == pid
        assert ev.anchor_patch(seg, {**a, "patch_id": -1}) == -1  # no patch: the anchor's own normal is read
        assert ev.anchor_patch(seg, {k: v for k, v in a.items() if k != "point"} | {"patch_id": n_p + 4}) == n_p + 4
    # the toe of the slope (x = 0.5) lies on the floor and on the slope: the stored id stays when it holds the point
    # and its normal; a stale one goes to the patch with the anchor's normal
    toe = {"effector": "right_foot", "start": 0, "stop": 9, "point": [0.5, 0.0, 0.0]}
    for p in (floor, slope):
        assert ev.anchor_patch(seg, {**toe, "patch_id": p.patch_id}) == p.patch_id
        for stale in (box.patch_id, n_p + 1):
            assert ev.anchor_patch(seg, {**toe, "patch_id": stale, "normal": p.normal.tolist()}) == p.patch_id
    assert ev.anchor_patch(seg, {**toe, "patch_id": floor.patch_id, "normal": slope.normal.tolist()}) == slope.patch_id
    # re-homed copies keep the stored id; the footholds read the same off stale and right ids
    right = [
        {"effector": "left_foot", "start": 0, "stop": 9, "patch_id": slope.patch_id, "turned_deg": 60.0,
         "point": slope.project(np.array([1.0, 0.3, 0.3])).tolist(), "normal": slope.normal.tolist()},
        {"effector": "right_foot", "start": 9, "stop": 18, "patch_id": floor.patch_id, "turned_deg": 0.0,
         "point": [-1.0, 1.0, 0.0], "normal": [0.0, 0.0, 1.0]},
    ]  # fmt: skip
    stale = [{**right[0], "patch_id": box.patch_id}, {**right[1], "patch_id": n_p + 2}]
    homed = ev.rehome_anchors(stale, seg)
    assert [a["patch_id"] for a in homed] == [slope.patch_id, floor.patch_id]
    assert [a["stored_patch_id"] for a in homed] == [box.patch_id, n_p + 2]
    assert "stored_patch_id" not in ev.rehome_anchors(right, seg)[0]
    m = ev.foothold_metrics(stale, seg)
    assert m == ev.foothold_metrics(right, seg) and m["slope_foot_anchors"] == 1 and m["slope_foot_turn_max_deg"] == 60
    assert m["foothold_worst"]["slope_turn"]["patch_id"] == slope.patch_id


@_needs("unitree_g1")
def test_a_sole_on_a_steep_slope_band_is_no_wrong_face_a_box_side_or_a_toe_in_a_riser_is(monkeypatch):
    """Wrong face: a sole flat on the planned 63 deg slope band (its face ``n_z`` 0.45, below 0.7) is the planned
    face, also when the result's stored patch ids are stale; a sole pressed against the side of the box whose top is
    planned, and a toe pushed into a riser while the sole stands on the planned floor, are wrong faces."""
    robot, t = "unitree_g1", 6
    lab = np.ones((t, 2), dtype=bool)
    hf, seg = _steep_band_course()
    band = next(p for p in seg.patches if p.kind == "slope")
    assert 0.40 < band.normal[2] < 0.50 < ev.WRONG_FACE_NZ and band.normal[2] > ev.WALL_FOOT_NZ
    at = np.array([0.0, 0.0, float(hf.height(np.array([[0.0, 0.0]]))[0])])
    q = _soles_on(robot, band.normal, at, t)
    human = _human(_ankles(robot, q), t)
    res = _result(robot, q, hf, lab)
    m = ev.honest_metrics(res, human, effectors=_feet(robot), anchors=_plane_anchors(robot, q, band, t), seg=seg)
    assert m["semantic_foot_contact_acc_pct"] == 100.0 and m["semantic_foot_touch_pct"] == 100.0
    assert m["wrong_face_foot_frames"] == 2 * t and m["wrong_face_foot_pct"] == 0.0
    assert m["relocated_anchors"] == 0 and m["anchor_relocations"] == []
    with monkeypatch.context() as mp:  # without the slope exemption (the old rule): every frame a steep face
        mp.setattr(ev, "SLOPE_FACE_TOL_DEG", -1.0)
        old = ev.honest_metrics(res, human, effectors=_feet(robot), anchors=_plane_anchors(robot, q, band, t), seg=seg)
    assert old["wrong_face_foot_pct"] == 100.0 and old["wrong_face_foot_steep_face_pct"] == 100.0
    top = next(p for p in seg.patches if p.normal[2] > 0.99 and p.z_range[0] > 1.0)
    for stale in (top.patch_id, len(seg.patches) + 3):  # ids of another segmentation: found again on the band
        m2 = ev.honest_metrics(
            res, human, effectors=_feet(robot), anchors=_plane_anchors(robot, q, band, t, stale), seg=seg
        )
        assert m2["relocated_anchors"] == 2 and m2["anchor_relocations"][0].endswith(f"{stale}->{band.patch_id}")
        assert m2["semantic_foot_contact_acc_pct"] == 100.0 and m2["wrong_face_foot_pct"] == 0.0
    # a 60 cm box with a vertical side (one 85 deg cell): the soles pressed flat on its side, its top planned
    xs = -2.0 + np.arange(81) * 0.05
    h = np.zeros((81, 81))
    h[xs >= 0.25 - 1e-9, :] = 0.6
    box = Heightfield(h, (-2.0, -2.0), 0.05)
    seg_b = segment_terrain(box)
    side = next(p for p in seg_b.patches if p.kind == "wall")
    top = next(p for p in seg_b.patches if p.kind != "wall" and p.z_range[0] > 0.5)
    assert side.normal[0] == -1.0 and side.patch_id != top.patch_id
    face_n = np.array([-12.0, 0.0, 1.0]) / np.sqrt(145.0)  # the side's triangles: x = 0.2 + z / 12
    q = _soles_on(robot, face_n, np.array([0.2 + 0.35 / 12, 0.0, 0.35]), t)
    m = ev.honest_metrics(
        _result(robot, q, box, lab), _human(_ankles(robot, q), t), effectors=_feet(robot),
        anchors=_plane_anchors(robot, q, top, t), seg=seg_b,
    )  # fmt: skip
    assert m["semantic_foot_touch_pct"] == 100.0 and m["semantic_foot_patch_pct"] == 0.0
    assert m["wrong_face_foot_pct"] == 100.0 and m["wrong_face_foot_other_patch_pct"] == 100.0
    # standing on the floor in front of the box with the toes 3 mm into its side: the soles bear on the planned floor
    # (same patch), the closest point is on the side (n_z 0.08): a steep face on a level patch is still a wrong face
    floor = next(p for p in seg_b.patches if p.kind != "wall" and p.z_range[1] < 0.01)
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 1e-4], (t, 1)))
    s = ev.robot_surface(robot)
    pose = s.pose(q[:1])
    toe = max(
        float(((pose["body_pos"][0, b] + s.link_points(lk) @ pose["body_mat"][0, b].T) @ [1.0, 0.0, -1.0 / 12]).max())
        for lk in s.mj.foot_links
        for b in [s.mj.model.body(lk).id]
    )  # the deepest point past the riser face x = 0.2 + z / 12 (scaled: x - z / 12)
    q[:, 0] += 0.2 - toe + 0.003
    m = ev.honest_metrics(
        _result(robot, q, box, lab), _human(_ankles(robot, q), t), effectors=_feet(robot),
        anchors=_plane_anchors(robot, q, floor, t), seg=seg_b,
    )  # fmt: skip
    assert m["semantic_foot_patch_pct"] == 100.0 and m["wrong_face_foot_other_patch_pct"] == 0.0
    assert m["wrong_face_foot_pct"] == 100.0 and m["wrong_face_foot_steep_face_pct"] == 100.0


# ------------------------------------------------------------------------------------------------- pooling


def test_summarize_pools_the_honest_metrics():
    rows = [
        {
            "frames": 100, "pen_mesh_max_mm": 3.0, "pen_swept_max_mm": 4.0, "pen_frames_pct_10mm": 0.0,
            "semantic_foot_contact_acc_pct": 50.0, "semantic_foot_frames": 10,
            "wrong_face_hand_pct": 100.0, "wrong_face_hand_frames": 5,
            "sole_tilt_slope_p50_deg": 40.0, "sole_slope_frames": 30, "sole_tilt_flat_p50_deg": 1.0,
            "sole_flat_frames": 10, "stance_drift_p95_mm": 10.0, "stance_frames": 40,
            "human_terrain_misfit_slope_p50_mm": -90.0, "human_slope_stance_frames": 20,
            "per_link_pen_max_mm": {"foot": 3.0, "hand": 1.0}, "human_terrain_misfit_flagged": True,
            "worst": {"mesh": None},
        },
        {
            "frames": 300, "pen_mesh_max_mm": 26.0, "pen_swept_max_mm": 26.5, "pen_frames_pct_10mm": 4.0,
            "semantic_foot_contact_acc_pct": 100.0, "semantic_foot_frames": 30,
            "wrong_face_hand_frames": 0,
            "sole_tilt_slope_p50_deg": 10.0, "sole_slope_frames": 10, "sole_tilt_flat_p50_deg": 0.0,
            "sole_flat_frames": 90, "stance_drift_p95_mm": 2.0, "stance_frames": 100,
            "human_terrain_misfit_slope_p50_mm": None, "human_slope_stance_frames": 0,
            "per_link_pen_max_mm": {"foot": 26.0}, "human_terrain_misfit_flagged": False,
        },
    ]  # fmt: skip
    s = ev.summarize(rows)
    assert s["frames"] == 400 and s["pen_mesh_max_mm"] == 26.0 and s["pen_swept_max_mm"] == 26.5
    assert s["pen_frames_pct_10mm"] == pytest.approx(3.0)
    assert s["semantic_foot_frames"] == 40 and s["semantic_foot_contact_acc_pct"] == pytest.approx(87.5)
    assert s["wrong_face_hand_pct"] == 100.0 and s["wrong_face_hand_frames"] == 5
    assert s["sole_tilt_slope_p50_deg"] == pytest.approx(32.5) and s["sole_tilt_flat_p50_deg"] == pytest.approx(0.1)
    assert s["stance_drift_p95_mm"] == pytest.approx((10.0 * 40 + 2.0 * 100) / 140)
    assert s["human_terrain_misfit_slope_p50_mm"] == -90.0 and s["human_slope_stance_frames"] == 20
    assert s["per_link_pen_max_mm"] == {"foot": 26.0, "hand": 1.0} and s["human_terrain_misfit_flagged_clips"] == 1
    assert "worst" not in s


def test_summarize_pools_counts_rms_and_foothold_maxima():
    rows = [
        {
            "frames": 100, "accel_rms_rads2": 30.0, "ddq_max_dps2": 9000.0, "vel_flip_frames_pct": 10.0,
            "foot_anchors": 10, "slope_foot_anchors": 3, "wall_foot_anchors": 0, "slope_foot_turn_max_deg": 65.0,
            "slope_foot_turn_over_45deg_anchors": 2, "sole_slope_frames": 30, "foot_pelvis_yaw_slope_p90_deg": 90.0,
            "foot_pelvis_yaw_slope_max_deg": 104.0, "foothold_worst": {"slope_turn": None, "wall": []},
        },
        {
            "frames": 300, "accel_rms_rads2": 10.0, "ddq_max_dps2": 3000.0, "vel_flip_frames_pct": 2.0,
            "foot_anchors": 28, "slope_foot_anchors": 0, "wall_foot_anchors": 2, "sole_slope_frames": 10,
            "foot_pelvis_yaw_slope_p90_deg": 10.0, "foot_pelvis_yaw_slope_max_deg": 12.0,
        },
    ]  # fmt: skip
    s = ev.summarize(rows)
    # the pooled RMS is that of all the frames together, not the mean of the two RMS values
    assert s["accel_rms_rads2"] == pytest.approx(np.sqrt((100 * 30.0**2 + 300 * 10.0**2) / 400))
    assert s["ddq_max_dps2"] == 9000.0 and s["vel_flip_frames_pct"] == pytest.approx(4.0)
    assert s["foot_anchors"] == 38 and s["slope_foot_anchors"] == 3 and s["wall_foot_anchors"] == 2
    assert s["slope_foot_turn_max_deg"] == 65.0 and s["slope_foot_turn_over_45deg_anchors"] == 2
    assert s["foot_pelvis_yaw_slope_p90_deg"] == pytest.approx((90.0 * 30 + 10.0 * 10) / 40)  # over slope stance
    assert s["foot_pelvis_yaw_slope_max_deg"] == 104.0 and "foothold_worst" not in s


# ----------------------------------------------------------------------------------------------- smoothness


def _joints(angles: np.ndarray, root: np.ndarray | None = None) -> np.ndarray:
    """Configurations ``[T, 7 + n]`` of joint angles ``[T, n]`` (and root positions), identity root rotation."""
    angles = np.asarray(angles, dtype=np.float64)
    q = np.zeros((len(angles), 7 + angles.shape[1]))
    q[:, 3] = 1.0
    q[:, 7:] = angles
    if root is not None:
        q[:, :3] = root
    return q


def test_jitter_metrics_of_a_smooth_swing_match_the_analytic_acceleration():
    fps, t = 30.0, np.arange(300) / 30.0
    amp, w = 0.5, np.pi  # 0.5 rad at 0.5 Hz: peak speed 1.6 rad/s, peak acceleration 4.9 rad/s^2
    q = _joints(np.stack([amp * np.sin(w * t), amp * np.cos(w * t)], axis=-1))
    m = ev.jitter_metrics(q, fps)
    assert m["accel_rms_rads2"] == pytest.approx(amp * w * w / np.sqrt(2.0), rel=2e-3)
    assert np.degrees(amp * w * w) * 0.95 < m["ddq_p95_dps2"] <= m["ddq_max_dps2"] <= np.degrees(amp * w * w) + 1e-6
    assert m["vel_flip_frames_pct"] == 0.0  # it reverses only at its slow turning points
    assert m["root_accel_p95_ms2"] == 0.0
    # the same poses at twice the frame rate (every other frame): four times the acceleration
    slow = ev.jitter_metrics(q[::2], fps / 2.0)
    assert slow["accel_rms_rads2"] == pytest.approx(m["accel_rms_rads2"], rel=5e-3)
    assert ev.jitter_metrics(q[::2], fps)["accel_rms_rads2"] == pytest.approx(4.0 * slow["accel_rms_rads2"])


def test_jitter_metrics_see_a_buzzing_joint_and_a_one_frame_spike():
    fps, t_len = 30.0, 60
    smooth = np.linspace(0.0, 1.0, t_len)[:, None] * np.ones((1, 3))  # constant velocity: no acceleration
    calm = ev.jitter_metrics(_joints(smooth), fps)
    assert calm["accel_rms_rads2"] < 1e-9 and calm["ddq_max_dps2"] < 1e-6 and calm["vel_flip_frames_pct"] == 0.0
    # a sawtooth of +-0.02 rad on one joint: it reverses every frame at 1.2 rad/s, 72 rad/s^2
    saw = smooth.copy()
    saw[:, 1] += 0.02 * (-1.0) ** np.arange(t_len)
    m = ev.jitter_metrics(_joints(saw), fps, joint_names=["a", "b", "c"])
    assert m["vel_flip_frames_pct"] == 100.0
    assert m["ddq_max_dps2"] == pytest.approx(np.degrees(4 * 0.02 * fps * fps))
    assert m["ddq_p95_dps2"] == pytest.approx(m["ddq_max_dps2"])
    assert m["accel_rms_rads2"] == pytest.approx(4 * 0.02 * fps * fps / np.sqrt(3.0))  # one joint of three
    assert m["jitter_worst"]["joint"] == 1 and m["jitter_worst"]["joint_name"] == "b"
    # a sawtooth slower than the reversal speed is not counted as a reversal (still seen in the accelerations)
    slow = smooth.copy()
    slow[:, 1] += 0.004 * (-1.0) ** np.arange(t_len)  # 0.24 rad/s
    assert ev.jitter_metrics(_joints(slow), fps)["vel_flip_frames_pct"] == 0.0
    # one frame 0.05 rad off: the joint reverses into it and out of it, its largest acceleration is at it
    spike = smooth.copy()
    spike[25, 2] += 0.05
    m = ev.jitter_metrics(_joints(spike), fps)
    assert m["vel_flip_frames_pct"] == pytest.approx(100.0 * 2 / (t_len - 2))
    assert m["ddq_max_dps2"] == pytest.approx(np.degrees(2 * 0.05 * fps * fps))
    assert m["jitter_worst"] == {"frame": 25, "joint": 2}
    assert m["ddq_p95_dps2"] < m["ddq_max_dps2"]  # 3 of 58 inner frames: above the 95th percentile


def test_jitter_metrics_root_acceleration_and_short_clips():
    fps, t = 30.0, np.arange(40) / 30.0
    root = np.stack([2.0 * t, np.zeros_like(t), 1.0 - 0.5 * 9.81 * t * t], axis=-1)  # a throw: g downwards
    m = ev.jitter_metrics(_joints(np.zeros((40, 2)), root), fps)
    assert m["root_accel_p95_ms2"] == pytest.approx(9.81) and m["accel_rms_rads2"] == 0.0
    pelvis = root + [0.0, 0.0, 0.1]  # another point given for the root: the same acceleration
    assert ev.jitter_metrics(_joints(np.zeros((40, 2)), root), fps, pelvis)["root_accel_p95_ms2"] == pytest.approx(9.81)
    for t_len in (1, 2):
        short = ev.jitter_metrics(_joints(np.ones((t_len, 2))), fps)
        assert set(short) == set(ev._JITTER_KEYS) and all(v == 0.0 for v in short.values())


# ------------------------------------------------------------------------------------------ touch-down snapping


def _landing(t_len: int, a: int, drop: float, snap: float = 0.0, frames: int = 12) -> np.ndarray:
    """``[t_len, 3]`` a contact point that comes down ``drop`` along a quintic (zero speed and acceleration at both
    ends) over ``frames`` frames ending at frame ``a`` and rests there; with ``snap`` the quintic ends ``snap``
    short (above the surface) at ``a - 1`` and the point jumps down in the one frame to ``a``."""
    s = np.clip((np.arange(t_len) - (a - frames)) / (frames - (1 if snap else 0)), 0.0, 1.0)
    z = drop - (drop - snap) * (10 * s**3 - 15 * s**4 + 6 * s**5)
    z[a:] = 0.0
    return np.stack([np.zeros(t_len), np.zeros(t_len), z], axis=-1)


def test_snapping_metrics_tell_a_smooth_landing_from_a_one_frame_snap():
    fps, t_len, a = 30.0, 60, 30
    lab = np.zeros((t_len, 1), dtype=bool)
    lab[a:] = True
    smooth = ev.snapping_metrics(_landing(t_len, a, 0.10)[:, None], lab, ["foot"], fps)
    peak = 5.7735 * 0.10 / (12 / fps) ** 2  # the quintic's largest acceleration: 3.6 m/s^2
    assert smooth["td_foot_touchdowns"] == 1 and smooth["lo_foot_liftoffs"] == 0
    assert smooth["td_foot_accel_max_ms2"] <= peak * 1.05 and smooth["td_foot_jerk_p95_ms3"] < 150.0
    assert smooth["td_foot_snap_ratio_p95"] <= 2.0  # decelerating into the contact: no more than the approach
    # the same landing ending 4 cm short, then pulled onto the surface in one frame
    snap = ev.snapping_metrics(_landing(t_len, a, 0.10, snap=0.04)[:, None], lab, ["foot"], fps)
    assert snap["td_foot_accel_max_ms2"] == pytest.approx(0.04 * fps**2, rel=0.15)  # 36 m/s^2 at the jump
    assert snap["td_foot_jerk_p95_ms3"] > 2000.0 > 10 * smooth["td_foot_jerk_p95_ms3"]
    assert snap["td_foot_snap_ratio_p95"] > 15.0 > 7.5 * smooth["td_foot_snap_ratio_p95"]
    assert snap["snap_worst"] == {
        "effector": "0", "frame": a, "snap_ratio": round(snap["td_foot_snap_ratio_max"], 2),
        "accel_ms2": round(snap["td_foot_accel_max_ms2"], 1),
    }  # fmt: skip
    assert snap["td_snap_ratio_p95"] == snap["td_foot_snap_ratio_p95"]  # one effector: pooled = feet
    # the smooth landing peaks in its deceleration, 2 - 3 frames before the contact; the snap at the jump
    assert 2.0 <= smooth["td_foot_peak_lead_p50"] <= 3.0 and snap["td_foot_peak_lead_p50"] <= 1.0
    # against a reference (the human) that lands smoothly: as hard as it, or ten times as hard
    ref = _landing(t_len, a, 0.10)[:, None]
    assert ev.snapping_metrics(ref, lab, ["foot"], fps, reference=ref)["td_foot_vs_human_p50"] == pytest.approx(1.0)
    vs = ev.snapping_metrics(_landing(t_len, a, 0.10, snap=0.04)[:, None], lab, ["foot"], fps, reference=ref)
    ref_peak = smooth["td_foot_accel_max_ms2"]
    assert vs["td_foot_vs_human_p95"] == pytest.approx(snap["td_foot_accel_max_ms2"] / ref_peak) and ref_peak < peak
    assert vs["td_foot_vs_human_p95"] > 8.0
    assert "td_foot_vs_human_p50" not in snap  # no reference: no comparison


def test_snapping_metrics_per_kind_lift_offs_swing_and_edges():
    """Feet and hands apart and pooled; an interval from frame 0 has no touch-down, one to the end no lift-off; a
    hand pulled off its contact in one frame is a lift-off snap; the swing ratio needs mid-swing frames."""
    fps, t_len = 30.0, 80
    foot = _landing(t_len, 40, 0.10)  # stands from 40 to the end
    hand = np.zeros((t_len, 3))
    hand[50:, 2] = 0.05  # on its contact over [0, 50), then jumps 5 cm up
    lab = np.zeros((t_len, 2), dtype=bool)
    lab[40:, 0] = True
    lab[:50, 1] = True
    m = ev.snapping_metrics(np.stack([foot, hand], axis=1), lab, ["foot", "hand"], fps, prefix="x_", names=["lf", "lh"])
    assert m["x_td_foot_touchdowns"] == 1 and m["x_lo_foot_liftoffs"] == 0
    assert m["x_td_hand_touchdowns"] == 0 and m["x_lo_hand_liftoffs"] == 1 and "x_td_hand_accel_p95_ms2" not in m
    assert m["x_lo_hand_accel_p95_ms2"] == pytest.approx(0.05 * fps**2) and m["x_lo_hand_jerk_p95_ms3"] > 2000.0
    assert m["x_td_touchdowns"] == 1 and m["x_lo_liftoffs"] == 1 and m["x_snap_worst"]["effector"] == "lf"
    assert m["x_td_accel_p95_ms2"] == m["x_td_foot_accel_p95_ms2"]
    assert m["x_td_foot_swing_ratio_p95"] > 0.0  # frames 0 .. 33 swing (a boundary at 40)
    assert all(k.startswith("x_") for k in m)
    lab_all = np.ones((t_len, 2), dtype=bool)  # in contact throughout: no events, no swing
    none = ev.snapping_metrics(np.stack([foot, hand], axis=1), lab_all, ["foot", "hand"], fps)
    assert none["td_touchdowns"] == 0 and none["lo_liftoffs"] == 0 and "td_accel_p95_ms2" not in none
    assert ev.snapping_metrics(np.zeros((2, 1, 3)), np.array([[False], [True]]), ["foot"], fps)["td_touchdowns"] == 0


@_needs("unitree_g1")
def test_honest_metrics_report_the_touch_down_snapping_of_the_robot_and_the_human():
    """The robot comes down onto the floor along a quintic, or ends 4 cm above it and is pulled down in one frame;
    its soles' centres carry the root's motion (zero joints). The human's ankles land smoothly in both."""
    robot, t, a = "unitree_g1", 40, 24
    lab = np.zeros((t, 2), dtype=bool)
    lab[a:] = True
    z0 = -_lowest(robot) + 1e-4
    human_pos = None
    out = {}
    for name, snap in (("smooth", 0.0), ("snap", 0.04)):
        root = _landing(t, a, 0.10, snap) + [0.0, 0.0, z0]
        q = _q(robot, root)
        ank = np.stack([_ankles(robot, q[i : i + 1]) for i in range(t)])  # [T, 2, 3]
        if human_pos is None:
            human_pos = ank * [1.0, 1.0, 0.0] + _landing(t, a, 0.10)[:, None, 2:] * [0, 0, 1] + [0.0, 0.0, 0.1]
        names = ("left_shin", "left_foot", "right_shin", "right_foot")
        knee = human_pos + [0.0, 0.0, 0.4]
        pos = np.stack([knee[:, 0], human_pos[:, 0], knee[:, 1], human_pos[:, 1]], axis=1)
        motion = SimpleNamespace(fps=30.0, positions=pos, parents=np.array([-1, 0, -1, 2]), index=names.index)
        out[name] = ev.honest_metrics(
            _result(robot, q, _floor(), lab), SimpleNamespace(motion=motion, terrain=None), effectors=_feet(robot)
        )
    smooth, snap = out["smooth"], out["snap"]
    assert smooth["td_foot_touchdowns"] == 2 and smooth["human_td_foot_touchdowns"] == 2
    assert smooth["td_foot_snap_ratio_p95"] <= 2.0 and smooth["td_foot_jerk_p95_ms3"] < 150.0
    assert snap["td_foot_snap_ratio_p95"] > 15.0 and snap["td_foot_jerk_p95_ms3"] > 2000.0
    assert snap["td_foot_accel_max_ms2"] == pytest.approx(0.04 * 900.0, rel=0.15)
    assert snap["snap_worst"]["frame"] == a and snap["snap_worst"]["effector"] in ("left_foot", "right_foot")
    assert smooth["td_foot_vs_human_p95"] == pytest.approx(1.0) and snap["td_foot_vs_human_p50"] > 8.0
    assert "human_td_foot_vs_human_p50" not in snap and snap["human_td_foot_peak_lead_p50"] >= 2.0
    for m in (smooth, snap):  # the human is the same in both, and lands like the smooth robot
        assert m["human_td_foot_snap_ratio_p95"] <= 2.0 and m["human_td_foot_jerk_p95_ms3"] < 150.0
        assert m["human_td_foot_accel_p95_ms2"] == pytest.approx(smooth["td_foot_accel_p95_ms2"], rel=1e-6)
    assert "td_hand_touchdowns" not in snap and "human_td_hand_accel_p95_ms2" not in snap


def test_summarize_pools_the_touch_down_metrics():
    rows = [
        {"frames": 100, "td_foot_touchdowns": 6, "td_foot_accel_p95_ms2": 40.0, "td_foot_accel_max_ms2": 60.0,
         "td_foot_snap_ratio_p95": 3.0, "td_foot_snap_ratio_max": 9.0, "td_touchdowns": 8, "td_jerk_p95_ms3": 900.0,
         "human_td_foot_touchdowns": 6, "human_td_foot_accel_p95_ms2": 20.0, "lo_hand_liftoffs": 2,
         "lo_hand_accel_p95_ms2": 30.0, "snap_worst": {"frame": 3}},
        {"frames": 300, "td_foot_touchdowns": 2, "td_foot_accel_p95_ms2": 80.0, "td_foot_accel_max_ms2": 90.0,
         "td_foot_snap_ratio_p95": 1.0, "td_foot_snap_ratio_max": 1.5, "td_touchdowns": 2, "td_jerk_p95_ms3": 400.0,
         "human_td_foot_touchdowns": 2, "human_td_foot_accel_p95_ms2": 40.0, "lo_hand_liftoffs": 0},
    ]  # fmt: skip
    s = ev.summarize(rows)
    assert s["td_foot_touchdowns"] == 8 and s["td_touchdowns"] == 10 and s["lo_hand_liftoffs"] == 2
    assert s["td_foot_accel_p95_ms2"] == pytest.approx((6 * 40.0 + 2 * 80.0) / 8)  # over the touch-downs
    assert s["td_foot_accel_max_ms2"] == 90.0 and s["td_foot_snap_ratio_max"] == 9.0
    assert s["td_foot_snap_ratio_p95"] == pytest.approx((6 * 3.0 + 2 * 1.0) / 8)
    assert s["td_jerk_p95_ms3"] == pytest.approx((8 * 900.0 + 2 * 400.0) / 10)
    assert s["human_td_foot_accel_p95_ms2"] == pytest.approx(25.0) and s["lo_hand_accel_p95_ms2"] == 30.0
    assert "snap_worst" not in s
    assert ev._weight_key("human_td_hand_jerk_p95_ms3") == "human_td_hand_touchdowns"
    assert ev._weight_key("td_snap_ratio_p95") == "td_touchdowns"
    assert ev._weight_key("lo_accel_p95_ms2") == "lo_liftoffs"
    assert ev._weight_key("wrong_face_foot_steep_face_pct") == "wrong_face_foot_frames"


# ------------------------------------------------------------------------------------------------ footholds


def _slope_course() -> tuple[Heightfield, Any]:
    """Level ground, a 30 deg slope rising along x from 0.5 m to 1.5 m with a level top behind it, and a 40 cm box
    in a corner (its two inner faces are walls)."""
    xs = -2.0 + np.arange(81) * 0.05
    h = np.clip(xs - 0.5, 0.0, 1.0)[:, None] * np.tan(np.radians(30.0)) * np.ones((1, 81))
    h[:20, :20] = 0.4
    hf = Heightfield(h, (-2.0, -2.0), 0.05)
    return hf, segment_terrain(hf)


def test_foothold_metrics_flag_turned_slope_anchors_and_feet_on_walls():
    _, seg = _slope_course()
    pid = {k: [p.patch_id for p in seg.patches if p.kind == k] for k in ("slope", "wall")}
    level = next(p.patch_id for p in seg.patches if p.normal[2] > 0.99)
    assert len(pid["slope"]) == 1 and len(pid["wall"]) == 2
    slope, wall = pid["slope"][0], pid["wall"][0]

    def anchor(eff, start, patch, turned=0.0, **kw):
        return {"effector": eff, "start": start, "stop": start + 10, "patch_id": patch, "turned_deg": turned, **kw}

    anchors = [
        anchor("left_foot", 0, level, 80.0),  # a big turn on level ground is not a slope turn
        anchor("right_foot", 10, slope, 65.0),
        anchor("left_foot", 20, slope, 20.0),
        anchor("right_foot", 30, slope, 50.0),
        anchor("left_foot", 40, wall),
        anchor("right_hand", 50, wall),  # a hand on a wall is fine
        anchor("right_foot", 60, -1, normal=[0.96, 0.0, 0.28]),  # no patch: its own normal, steep
    ]
    m = ev.foothold_metrics(anchors, seg)
    assert m["foot_anchors"] == 6 and m["slope_foot_anchors"] == 3 and m["wall_foot_anchors"] == 2
    assert m["slope_foot_turn_max_deg"] == 65.0 and m["slope_foot_turn_over_45deg_anchors"] == 2
    assert m["foothold_worst"] == {
        "slope_turn": {"anchor": "right_foot[10,20)", "turned_deg": 65.0, "patch_id": slope},
        "wall": ["left_foot[40,50)", "right_foot[60,70)"],
    }
    # the effector kinds come from the config when given (a foot need not be named *_foot)
    renamed = [{**a, "effector": a["effector"].replace("right_foot", "rf")} for a in anchors]
    m2 = ev.foothold_metrics(renamed, seg, {"left_foot": "foot", "rf": "foot", "right_hand": "hand"})
    assert m2["foot_anchors"] == 6 and m2["slope_foot_turn_max_deg"] == 65.0 and m2["wall_foot_anchors"] == 2
    # older results whose anchors carry no turn: counted, no turn reported; no slope anchor: no turn either
    m3 = ev.foothold_metrics([{k: v for k, v in a.items() if k != "turned_deg"} for a in anchors], seg)
    assert m3["slope_foot_anchors"] == 3 and "slope_foot_turn_max_deg" not in m3
    m4 = ev.foothold_metrics(anchors[:1], seg)
    assert m4 == {
        "foot_anchors": 1,
        "slope_foot_anchors": 0,
        "wall_foot_anchors": 0,
        "foothold_worst": {"slope_turn": None, "wall": []},
    }


def test_foothold_metrics_count_a_slope_turn_either_way():
    _, seg = _slope_course()
    slope = next(p.patch_id for p in seg.patches if p.kind == "slope")
    anchors = [
        {"effector": "left_foot", "start": 0, "stop": 10, "patch_id": slope, "turned_deg": -65.0},
        {"effector": "right_foot", "start": 10, "stop": 20, "patch_id": slope, "turned_deg": 10.0},
    ]
    m = ev.foothold_metrics(anchors, seg)
    assert m["slope_foot_turn_max_deg"] == 65.0 and m["slope_foot_turn_over_45deg_anchors"] == 1
    assert m["foothold_worst"]["slope_turn"]["anchor"] == "left_foot[0,10)"


@_needs("unitree_g1")
def test_honest_metrics_carry_the_footholds_and_the_smoothness_of_a_result():
    robot, t = "unitree_g1", 9
    hf, seg = _slope_course()
    q = _q(robot, np.tile([-1.0, 1.0, 0.0 - _lowest(robot) + 1e-4], (t, 1)))  # standing on the level ground
    q[:, 7] = 0.02 * (-1.0) ** np.arange(t)  # one buzzing joint
    slope = next(p.patch_id for p in seg.patches if p.kind == "slope")
    anchors = [{"effector": "left_foot", "start": 0, "stop": t, "patch_id": slope, "point": [1, 0, 0.3]}]
    anchors[0]["turned_deg"] = 60.0  # the planner turned this slope foot 60 deg
    res = _result(robot, q, hf, np.zeros((t, 2), dtype=bool))
    m = ev.honest_metrics(res, effectors=_feet(robot), anchors=anchors, seg=seg)
    assert m["slope_foot_anchors"] == 1 and m["slope_foot_turn_max_deg"] == 60.0
    assert m["slope_foot_turn_over_45deg_anchors"] == 1 and m["wall_foot_anchors"] == 0
    assert m["vel_flip_frames_pct"] == 100.0 and m["jitter_worst"]["joint_name"] == res.joint_names[0]
    assert m["ddq_max_dps2"] == pytest.approx(np.degrees(4 * 0.02 * 900.0))
    plain = ev.honest_metrics(res, effectors=_feet(robot), seg=seg)  # no anchors: no foothold metrics
    assert "foot_anchors" not in plain and "foothold_worst" not in plain and "accel_rms_rads2" in plain


@both
def test_a_foot_turned_from_the_pelvis_is_seen_on_level_ground_and_on_a_slope(robot):
    """The left hip turns its foot 60 deg out while the right one stays: the stance of the left foot is 60 deg off
    the pelvis heading, the right one's 0, which no anchor needs to report."""
    t = 13
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 0.01], (t, 1)))
    names = list(ev.robot_surface(robot).mj.joint_names)
    m = ev.honest_metrics(_result(robot, q, _floor(), np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["foot_pelvis_yaw_flat_max_deg"] < 0.5 and m["foot_pelvis_yaw_flat_p90_deg"] < 0.5
    turned = q.copy()
    turned[:, 7 + names.index("left_hip_yaw_joint")] = np.radians(60.0) * (1.0 if robot == "unitree_g1" else -1.0)
    m = ev.honest_metrics(_result(robot, turned, _floor(), np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["foot_pelvis_yaw_flat_max_deg"] == pytest.approx(60.0, abs=2.0)  # (G1's yaw axis leans 10 deg)
    assert m["foot_pelvis_yaw_flat_p90_deg"] == pytest.approx(m["foot_pelvis_yaw_flat_max_deg"], abs=1e-6)
    # over a 20 deg slope along x the level robot's feet and pelvis point the same way in the slope's plane
    xs = -2.0 + np.arange(81) * 0.05
    slope = Heightfield(np.tan(np.radians(20.0)) * xs[:, None] * np.ones((1, 81)), (-2.0, -2.0), 0.05)
    q = _q(robot, np.tile([0.0, 0.0, -_lowest(robot) + 0.08], (t, 1)))
    m = ev.honest_metrics(_result(robot, q, slope, np.ones((t, 2), dtype=bool)), effectors=_feet(robot))
    assert m["sole_slope_frames"] == 2 * (t - 4) and m["foot_pelvis_yaw_slope_max_deg"] < 0.5
    assert "foot_pelvis_yaw_flat_p90_deg" not in m


# --------------------------------------------------------- the failures of the existing results (if on disk)


def _old_result(robot: str, clip: str) -> ParkourResult | None:
    d = paths.OUTPUTS_DIR / "parkour" / "all" / robot
    files = sorted(d.glob(f"*{clip}_Sk*.npz")) if d.is_dir() else []
    return ParkourResult.load(files[0]) if files else None


@_needs("roboparty_rp1")
def test_old_rp1_slope_result_has_its_foot_26_mm_inside_a_wall():
    res = _old_result("roboparty_rp1", "PKO010_斜面跑酷_04")
    if res is None:
        pytest.skip("no existing parkour results")
    m = ev.honest_metrics(res)  # no clip: the robot-side metrics
    assert 24.0 < m["pen_mesh_max_mm"] < 28.0 and m["worst"]["mesh"]["link"] == "right_ankle_roll_link"
    assert m["pen_frames_pct_10mm"] > 2.0 and m["pen_frames_pct_20mm"] > 1.0
    assert next(iter(m["per_link_pen_max_mm"])) == "right_ankle_roll_link"
    assert m["sole_tilt_slope_p90_deg"] > 40.0 and m["sole_coverage_slope_pct"] < 40.0


@_needs("unitree_g1")
def test_old_g1_ramp_result_has_a_box_edge_2_cm_inside_its_hand():
    res = _old_result("unitree_g1", "PKO008_梯形越障_斜坡_05")
    if res is None:
        pytest.skip("no existing parkour results")
    m = ev.honest_metrics(res)
    assert 16.5 < m["pen_mesh_max_mm"] < 20.0 and 19.0 < m["pen_mutual_max_mm"] < 23.0
    assert m["worst"]["mesh"]["link"] == "left_wrist_yaw_link" and m["pen_swept_max_mm"] >= m["pen_mesh_max_mm"]
    assert m["pen_frames_pct_10mm"] > 1.5 and m["pen_frames_pct_20mm"] == 0.0


@pytest.mark.parametrize("robot", [pytest.param(r, marks=_needs(r)) for r in ROBOTS])
def test_tracking_metrics_see_a_robot_left_behind(robot):
    """A result that follows the human scores zero stuck frames; the same poses held back 40 cm for a tenth of the
    clip are stuck there, which no contact or penetration metric would show."""
    from emr.datasets.parc_ms import ParkourClip
    from emr.eval.parkour import STUCK_DIST, summarize, tracking_metrics
    from emr.human.parc import parc_motion, parc_rest_ground
    from emr.tasks.parkour import ParkourRetargeter

    t = 60
    root = np.zeros((t, 3))
    root[:, 0] = np.linspace(0.0, 1.0, t)  # the human walks 1 m along x
    root[:, 2] = -parc_rest_ground()
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (t, 1))
    motion = parc_motion(root, quat, np.tile(quat[:, None], (1, 14, 1)), 30.0)
    clip = ParkourClip("walk", motion, np.zeros((t, 15)), None, {"task": "synthetic"})
    eng = ParkourRetargeter(robot, refine=False)
    scale = 0.75
    pelvis = motion.positions[:, motion.index("pelvis")] * scale
    q = np.stack([eng.initial_pose(p, np.eye(3)) for p in pelvis])
    res = SimpleNamespace(q=q, meta={"terrain_scale": scale})
    m = tracking_metrics(res, clip, eng)
    assert m["root_pos_err_max_mm"] < 1.0 and m["stuck_frames_pct"] == 0.0 and m["root_rot_err_p95_deg"] < 1.0
    assert 0.0 < m["body_mpjpe_mm"] < 250.0  # the rest pose of the robot against the human's T pose
    held = q.copy()
    held[30:36, 0] -= STUCK_DIST + 0.15
    m2 = tracking_metrics(SimpleNamespace(q=held, meta={"terrain_scale": scale}), clip, eng)
    assert m2["stuck_frames_pct"] == pytest.approx(10.0) and m2["root_pos_err_max_mm"] == pytest.approx(400.0, abs=1.0)
    assert m2["root_worst"]["frame"] in range(30, 36) and m2["root_pos_err_p95_mm"] > 250.0
    # continuity: the robot that follows the human takes the human's steps (12.7 mm a frame here)
    step = 1000.0 * scale / (t - 1)
    assert m["root_step_max_mm"] == pytest.approx(step, abs=0.1) and m["root_offset_step_max_mm"] < 0.1
    assert m["root_step_ratio_max"] == pytest.approx(step / 20.0, abs=0.01)  # the human's step floored at 20 mm
    assert m["frozen_frames"] == 0 and m["root_step_over_200mm_frames"] == 0
    # one that stands still for four frames and then covers the gap in one: frozen, then a jump
    frozen = q.copy()
    frozen[30:34] = q[29]
    m3 = tracking_metrics(SimpleNamespace(q=frozen, meta={"terrain_scale": scale}), clip, eng)
    assert m3["frozen_frames"] == 4 and m3["step_worst"]["root_step"]["frame"] == 33
    assert m3["root_step_max_mm"] == pytest.approx(5 * step, abs=0.2)
    assert m3["root_step_ratio_max"] == pytest.approx(5 * step / 20.0, abs=0.02)
    assert m3["root_offset_step_max_mm"] == pytest.approx(4 * step, abs=0.2)
    assert m2["root_step_over_200mm_frames"] == 2 and m2["frozen_frames"] == 0  # held back: two jumps, not frozen
    rows = [{"frames": t, **{k: v for k, v in r.items() if k not in ("root_worst", "step_worst")}} for r in (m, m2, m3)]
    pooled = summarize(rows)
    assert pooled["frozen_frames"] == 4 and pooled["root_step_ratio_max"] == m2["root_step_ratio_max"]
    assert pooled["root_step_max_mm"] == pytest.approx(400.0, abs=15.0)
    pooled = summarize(rows[:2])
    assert pooled["root_pos_err_max_mm"] == pytest.approx(400.0, abs=1.0)
    assert pooled["stuck_frames_pct"] == pytest.approx(5.0)


# ------------------------------------------- the V4 results (if on disk): their slope twists and wall footholds


def _v4_result(robot: str, clip: str) -> ParkourResult | None:
    d = paths.OUTPUTS_DIR / "parkour" / "v4" / robot
    files = sorted(d.glob(f"*{clip}_Sk*.npz")) if d.is_dir() else []
    return ParkourResult.load(files[0]) if files else None


def _rehomed(res: ParkourResult) -> tuple[list[dict[str, Any]], Any]:
    """A stored result's own anchors with their patches found again in the current segmentation of its terrain,
    and that segmentation. A result's ``patch_id`` indexes the segmentation of the code that solved it, and V5
    cuts every curved ramp into planar slope bands, which renumbers the patches after the first ramp: read against
    the V5 segmentation, V4's ids point at other patches (its 65 deg slope anchor at a level top). The patch of an
    anchor is the one under its point, its sole pushing along its own normal (the scene's vote)."""
    seg = segment_terrain(res.terrain)
    out = []
    for a in res.meta["anchors"]:
        point = np.asarray(a["point"], dtype=np.float64)[None]
        pid, _ = seg.vote_patch(point, np.asarray(a["normal"], dtype=np.float64)[None])
        out.append({**a, "patch_id": int(pid)})
    return out, seg


@pytest.mark.parametrize("robot", [pytest.param(r, marks=_needs(r)) for r in ROBOTS])
def test_v4_slope_run_turns_a_slope_foot_65_deg_and_twists_the_robot_foot_off_its_pelvis(robot):
    """V4 on the slope run: the planner turned one slope foot anchor 65 deg, and the robot's foot ends far more off
    its pelvis heading on the slopes (G1: over 90 deg, in a stance whose anchor was not turned at all) than on
    level ground (about 12 deg, the human's own toe-out). The smoothness is the solver's own record of it. The
    footholds are read on the current segmentation (:func:`_rehomed`): all five slope anchors are on slope bands."""
    res = _v4_result(robot, "PKO010_斜面跑酷_04")
    if res is None:
        pytest.skip("no V4 parkour results")
    anchors, seg = _rehomed(res)
    stale = [a["patch_id"] for a in res.meta["anchors"]] != [a["patch_id"] for a in anchors]
    assert stale  # the stored ids index V4's segmentation, not this one
    m = ev.honest_metrics(res, anchors=anchors, seg=seg)  # no clip: the robot-side metrics and the footholds
    assert m["slope_foot_anchors"] == 5 and m["slope_foot_turn_max_deg"] == 65.0
    assert m["slope_foot_turn_over_45deg_anchors"] == 1 and m["wall_foot_anchors"] == 0
    assert m["foothold_worst"]["slope_turn"]["anchor"] == "left_foot[159,167)"
    for a in anchors:  # each slope anchor lies on its band's plane, with the band's normal
        p = seg.patches[a["patch_id"]]
        if a["effector"].endswith("_foot") and p.kind == "slope":
            assert abs(p.signed_distance(np.asarray(a["point"])[None])[0]) < 0.02
            assert np.degrees(np.arccos(np.clip(np.asarray(a["normal"]) @ p.normal, -1.0, 1.0))) < 3.0
    assert m["foot_pelvis_yaw_flat_p90_deg"] < 15.0
    assert m["foot_pelvis_yaw_slope_max_deg"] > (90.0 if robot == "unitree_g1" else 60.0)
    assert m["foot_pelvis_yaw_slope_p90_deg"] > 3.0 * m["foot_pelvis_yaw_flat_p90_deg"]
    assert m["accel_rms_rads2"] == pytest.approx(res.meta["refine"]["accel_rms_after"], rel=1e-9)
    assert m["vel_flip_frames_pct"] > 20.0 and m["jitter_worst"]["joint_name"] == "right_ankle_pitch_joint"


@pytest.mark.parametrize("robot", [pytest.param(r, marks=_needs(r)) for r in ROBOTS])
def test_v4_combined_run_sets_two_soles_upright_one_on_a_wall_one_on_a_steep_ramp_band(robot):
    """V4 on the combined run planned two foot anchors with an upright sole (their own normals horizontal: on a wall
    by V4's segmentation). On the true terrain only one is on a wall, the vertical side of a 1.3 m box; the other is
    on the steep upper band of a curved ramp (64 deg, a slope a sole bears on, which V4 took for a wall), its sole
    set 25 deg off the surface. The V5 planner puts neither foot there on a wall (``test_parkour_solver.py``)."""
    res = _v4_result(robot, "PKO015_组合跑_01")
    if res is None:
        pytest.skip("no V4 parkour results")
    anchors, seg = _rehomed(res)
    upright = ev.foothold_metrics([{**a, "patch_id": -1} for a in anchors], seg)  # by their own sole normals
    assert upright["wall_foot_anchors"] == 2
    assert upright["foothold_worst"]["wall"] == ["left_foot[275,304)", "right_foot[382,394)"]
    m = ev.honest_metrics(res, anchors=anchors, seg=seg)
    assert m["wall_foot_anchors"] == 1 and m["foothold_worst"]["wall"] == ["right_foot[382,394)"]
    (ramp,) = [a for a in anchors if a["effector"] == "left_foot" and a["start"] == 275]
    band = seg.patches[ramp["patch_id"]]
    assert band.kind == "slope" and 60.0 < band.tilt_deg < 72.5 and band.normal[2] >= ev.WALL_FOOT_NZ
    sole_off = np.degrees(np.arccos(np.clip(np.asarray(ramp["normal"]) @ band.normal, -1.0, 1.0)))
    assert ramp["normal"][2] < ev.WALL_FOOT_NZ and 20.0 < sole_off < 30.0  # the sole upright, 25 deg off the band
    assert m["slope_foot_anchors"] == 6 and m["slope_foot_turn_max_deg"] == 0.0
    assert m["vel_flip_frames_pct"] > 35.0  # the most buzzing of the ten clips


# ------------------------------- the V4 / V5 results with their clips (if on disk): stale ids, a ramp hand, snapping


def _with_clip(run: str, robot: str, clip: str) -> tuple[ParkourResult, Any]:
    """A stored result of ``parkour/<run>/<robot>`` and its human clip at the result's frames (skips without them)."""
    from emr.datasets.parc_ms import clip_from_meta

    d = paths.OUTPUTS_DIR / "parkour" / run / robot
    files = sorted(d.glob(f"*{clip}_Sk*.npz")) if d.is_dir() else []
    if not files:
        pytest.skip(f"no {run} parkour results")
    res = ParkourResult.load(files[0])
    try:
        human = clip_from_meta(res.meta["human_meta"], None)
    except FileNotFoundError as exc:
        pytest.skip(f"parkour clip data not found: {exc}")
    return res, human.resample(res.fps) if abs(human.motion.fps - res.fps) > 1e-6 else human


@_needs("unitree_g1")
def test_v4_stale_patch_ids_are_found_again_on_the_trapezoid_ramp():
    """V4 stored its anchors' patch ids in V4's segmentation; read against the current one its ramp hands scored 0 %
    semantic contact and 100 % wrong face. The evaluator finds its 7 renumbered anchors again (as the hand-made remap
    of the V5 report did) and scores the hands on the ramp top as that remap did (97.8 %)."""
    res, clip = _with_clip("v4", "unitree_g1", "PKO008_梯形越障_斜坡_05")
    m = ev.honest_metrics(res, clip)
    assert m["relocated_anchors"] == 7 and len(m["anchor_relocations"]) == 7
    assert m["semantic_hand_contact_acc_pct"] > 95.0 and m["wrong_face_hand_pct"] == 0.0
    assert m["semantic_foot_contact_acc_pct"] > 95.0


@_needs("unitree_g1")
def test_v5_ramp_hand_on_its_steep_band_is_no_wrong_face_and_its_feet_are_pulled_in_early():
    """V5 on the trapezoid ramp: the left hand on the 58 deg band of the curved ramp is on its planned patch, which
    the old rule counted as a wrong face in 36 % of the hand frames. Its feet peak in acceleration five frames before
    a touch-down, in the middle of the contact rows' ten-frame approach, where the human's ankles peak one frame
    before it (their heel strike)."""
    res, clip = _with_clip("v5", "unitree_g1", "PKO008_梯形越障_斜坡_05")
    m = ev.honest_metrics(res, clip)
    assert m["relocated_anchors"] == 0 and m["semantic_hand_contact_acc_pct"] > 90.0
    assert m["wrong_face_hand_pct"] == 0.0 and m["wrong_face_hand_frames"] > 40
    assert m["td_foot_touchdowns"] == m["human_td_foot_touchdowns"] > 8
    assert m["td_foot_peak_lead_p50"] >= m["human_td_foot_peak_lead_p50"] + 3.0
    assert m["td_foot_accel_p95_ms2"] > m["human_td_foot_accel_p95_ms2"] and m["td_foot_vs_human_p95"] > 2.0
