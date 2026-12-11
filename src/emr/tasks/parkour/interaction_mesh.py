"""Human-terrain interaction mesh of the parkour task (numpy precompute, JAX Gauss-Newton helper).

The mesh ties 21 body vertices (:data:`BODY_VERTEX_NAMES`) to each other and to terrain vertices sampled around the
body, in the manner of OmniRetarget and of :mod:`emr.tasks.dexterous.interaction_mesh`. For
every body vertex ``i`` with Delaunay neighbours ``N(i)`` (body and terrain vertices)::

    w_ij     = exp(-k |p_i - p_j|) / sum_{l in N(i)} exp(-k |p_i - p_l|)        k = decay / sigma
    delta_i  = p_i - sum_{j in N(i)} w_ij p_j                                    (Laplacian coordinate)
    E        = sum_i omega_i | delta_i(robot) - delta_i(source) |^2

All of it is evaluated in the robot's world: the source is the human's body vertices and the terrain scaled by
``sigma`` (the leg ratio) and, for a terrain of another size, carried by the space warp
(:func:`warp_to_terrain_scale`). With ``L = [L_B  L_T]`` the body rows of the Laplacian, ``B`` the robot's body
vertices ``[21, 3]`` and ``T_r`` the robot's terrain vertices::

    r = L_B B + L_T T_r - target             target = L [B_w ; T_w]  (the warped source)
    E = tr(r^T Omega r) = tr(B^T A B) + 2 tr(B^T C) + K
    A = L_B^T Omega L_B          [21, 21]  symmetric, positive semi-definite
    C = L_B^T Omega (L_T T_r - target)     [21, 3]
    K = tr((L_T T_r - target)^T Omega (L_T T_r - target))

:func:`build_interaction_mesh` returns ``A [T, 21, 21]``, ``C [T, 21, 3]`` and ``K [T]`` per frame
(:class:`InteractionMeshData`); :func:`interaction_mesh_gn` turns one frame into the Gauss-Newton Hessian and
gradient of a velocity step. A robot that is the warped source (``B = B_w``) has zero energy.

Topology. The Delaunay tetrahedralisation is rebuilt every ``stride`` frames, and at once when a contact starts or
ends or a body vertex has moved more than ``rebuild_disp``; the terrain vertices are re-sampled at each rebuild.
Between rebuilds the edges are kept and the weights follow the vertices. Each frame's ``(A, C, K)`` is the mean over
the topologies of the last ``fade`` frames, each evaluated at the current frame, so a rebuild changes the arrays by
``1 / fade`` of the topology difference per frame instead of at once.

Weights. ``omega_i = omega_base_i * (1 + beta * exp(-d_i / d_0))`` with ``d_i`` the vertex's distance to the terrain
(the proximity term is smoothed over a frame or two),
times ``(1 - a_c)`` on the heel, toe and palm vertices of an effector whose contact anchor is active (activation
``a_c``): the anchor rows place those vertices, the mesh places the rest of the body, and nothing is counted twice.

Body vertices of the human (:func:`human_body_vertices`) come from joint positions and bone directions only: the
data's foot, hand and head rotations are never read.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BODY_VERTEX_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso",
    "head",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
    "l_heel",
    "r_heel",
    "l_toe",
    "r_toe",
    "l_palm",
    "r_palm",
)
N_BODY = len(BODY_VERTEX_NAMES)
_V = {name: i for i, name in enumerate(BODY_VERTEX_NAMES)}
EFFECTORS: tuple[str, ...] = ("left_foot", "right_foot", "left_hand", "right_hand")
# the body vertices an effector's contact anchor places (their mesh weight fades with the activation)
EFFECTOR_VERTICES: dict[str, tuple[str, ...]] = {
    "left_foot": ("l_heel", "l_toe"),
    "right_foot": ("r_heel", "r_toe"),
    "left_hand": ("l_palm",),
    "right_hand": ("r_palm",),
}
OMEGA_BASE: np.ndarray = np.array(
    [
        0.25 if n == "head" else 0.5 if n in ("pelvis", "torso") or n[2:] in ("shoulder", "hip") else 1.0
        for n in BODY_VERTEX_NAMES
    ]
)
# (proximal, distal) body vertices of the twelve bones of frames.PARKOUR_BONES, in that order
BONE_VERTEX_PAIRS: np.ndarray = np.array(
    [
        (_V[a], _V[b])
        for a, b in (
            ("l_hip", "l_knee"),
            ("r_hip", "r_knee"),
            ("l_knee", "l_ankle"),
            ("r_knee", "r_ankle"),
            ("l_shoulder", "l_elbow"),
            ("r_shoulder", "r_elbow"),
            ("l_elbow", "l_wrist"),
            ("r_elbow", "r_wrist"),
            ("pelvis", "torso"),
            ("torso", "head"),
            ("torso", "l_shoulder"),
            ("torso", "r_shoulder"),
        )
    ]
)
# priority classes of terrain candidates (lower is kept first)
ANCHOR, EDGE, SUPPORT, BASE, FLOOR = 0, 1, 2, 3, 4


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# --------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class ContactPatches:
    """Contacts of the four effectors (:data:`EFFECTORS` order) per frame, in the human's frame and scale.

    ``activation [T, 4]`` in ``[0, 1]``: how active the effector's contact anchor is. ``point [T, 4, 3]``: the
    contact point on its terrain patch (the anchor; read only where the activation is positive or about to be).
    ``normal [T, 4, 3]``: the unit normal of that patch, out of the terrain."""

    activation: np.ndarray
    point: np.ndarray
    normal: np.ndarray

    def __post_init__(self) -> None:
        t = len(self.activation)
        if self.activation.shape != (t, 4) or self.point.shape != (t, 4, 3) or self.normal.shape != (t, 4, 3):
            raise ValueError("ContactPatches needs activation [T, 4], point [T, 4, 3] and normal [T, 4, 3]")

    @classmethod
    def none(cls, frames: int) -> ContactPatches:
        """No contact in any frame."""
        n = np.zeros((frames, 4, 3))
        n[..., 2] = 1.0
        return cls(np.zeros((frames, 4)), np.zeros((frames, 4, 3)), n)


@dataclass(frozen=True)
class TerrainCandidates:
    """Points of the terrain the mesh may use as vertices, in the human's frame and scale.

    ``points [M, 3]``; ``priority [M]`` (:data:`EDGE` convex edges and corners, :data:`SUPPORT` tops and slopes,
    :data:`BASE` the foot of walls, :data:`FLOOR` the floor; lower is kept first); ``pinned [M]``: True for points of
    obstacles, which the space warp carries exactly to their place on a terrain of another size (floor points keep
    only their height: a floor is the same anywhere)."""

    points: np.ndarray
    priority: np.ndarray
    pinned: np.ndarray

    def __post_init__(self) -> None:
        m = len(self.points)
        if self.points.shape != (m, 3) or self.priority.shape != (m,) or self.pinned.shape != (m,):
            raise ValueError("TerrainCandidates needs points [M, 3], priority [M] and pinned [M]")

    @classmethod
    def from_heightfield(
        cls,
        terrain: Any,
        *,
        edge_step: float = 0.08,
        level_tol: float = 0.01,
        support_stride: int = 2,
        floor_stride: int = 3,
    ) -> TerrainCandidates:
        """Candidates from the grid of a heightfield (``terrain.hf [nx, ny]``, ``terrain.min_point``, ``terrain.dx``,
        ``terrain.floor_level()``): grid nodes that stand more than ``edge_step`` above a neighbour (the top of a
        wall or a step: an edge), nodes that far below a neighbour (the foot of a wall), every ``support_stride``-th
        other node above the floor (tops and slopes) and every ``floor_stride``-th floor node. A patch
        decomposition of the terrain gives better candidates (true edges and corners); this is the default when
        none is at hand."""
        hf = np.asarray(terrain.hf, dtype=np.float64)
        nx, ny = hf.shape
        pad = np.pad(hf, 1, mode="edge")
        nb = np.stack([pad[1 + a : 1 + a + nx, 1 + b : 1 + b + ny] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        lo, hi = nb.min(axis=0), nb.max(axis=0)
        edge = hf - lo > edge_step
        base = (hi - hf > edge_step) & ~edge
        floor = (np.abs(hf - float(terrain.floor_level())) < level_tol) & ~edge & ~base
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        coarse = lambda s: (i % s == 0) & (j % s == 0)  # noqa: E731
        support = ~edge & ~base & ~floor & coarse(max(int(support_stride), 1))
        floor_keep = floor & coarse(max(int(floor_stride), 1))
        origin = np.asarray(terrain.min_point, dtype=np.float64)[:2]
        xyz = np.stack([origin[0] + i * terrain.dx, origin[1] + j * terrain.dx, hf], axis=-1)
        pts, pri = [], []
        for mask, cls_id in ((edge, EDGE), (support, SUPPORT), (base, BASE), (floor_keep, FLOOR)):
            pts.append(xyz[mask])
            pri.append(np.full(int(mask.sum()), cls_id))
        points, priority = np.concatenate(pts), np.concatenate(pri).astype(np.int64)
        return cls(points, priority, priority != FLOOR)


@dataclass(frozen=True)
class InteractionMeshSettings:
    """Settings of :func:`build_interaction_mesh` (lengths in metres of the human's scale; they are multiplied by
    ``sigma`` where they act in the robot's world).

    ``terrain_vertices``: the most terrain vertices per frame. ``stride``: frames between rebuilds of the topology.
    ``fade``: frames over which a rebuild is cross-faded. ``decay``: ``k * sigma`` of the edge weights (6: an edge
    of 0.5 m has 5 % of the weight of a zero-length edge). ``beta`` / ``d0``: the proximity weight
    ``1 + beta * exp(-d / d0)``; ``omega_sigma``: its smoothing over time (frames; a fast vertex passing an edge
    changes its distance, and with it the weight, by a large step per frame). ``radius``: terrain vertices are
    taken within this distance of the body's centre.
    ``rebuild_disp``: a body vertex that moved this far since the last rebuild forces one. ``anchor_lookahead``: a
    contact anchor is a terrain vertex this many frames before it becomes active. ``spacing``: the smallest distance
    between terrain vertices of the classes :data:`EDGE`, :data:`SUPPORT`, :data:`BASE`, :data:`FLOOR`.
    ``contact_attenuation``: the share of the mesh weight an active anchor removes from its own vertices (1: all of
    it). ``min_separation``: a terrain candidate closer than this to a body vertex is skipped (coincident points
    have no Delaunay edge). ``neighbors``: nearest neighbours used when the tetrahedralisation fails."""

    terrain_vertices: int = 48
    stride: int = 4
    fade: int = 3
    decay: float = 6.0
    beta: float = 3.0
    d0: float = 0.15
    omega_sigma: float = 1.0
    radius: float = 1.2
    rebuild_disp: float = 0.10
    anchor_lookahead: int = 10
    spacing: tuple[float, float, float, float] = (0.10, 0.15, 0.20, 0.30)
    contact_attenuation: float = 1.0
    min_separation: float = 0.002
    neighbors: int = 6
    omega_base: tuple[float, ...] = tuple(float(x) for x in OMEGA_BASE)
    warp_power: float = 4.0


@dataclass(frozen=True)
class InteractionMeshData:
    """Per-frame interaction-mesh arrays of a clip, in the robot's world (module docstring).

    ``A [T, 21, 21]``, ``C [T, 21, 3]``, ``K [T]``: the energy of body vertices ``B`` is ``tr(B^T A B) + 2 tr(B^T C)
    + K``. ``body_ref [T, 21, 3]``: the warped source body vertices (zero energy; a start pose and a reference).
    ``omega [T, 21]``: the vertex weights. ``terrain [T, N, 3]`` / ``terrain_mask [T, N]``: the terrain vertices of
    the frame's newest topology, padded. ``rebuild [T]``: frames where the topology was rebuilt. ``topology [T]``:
    the id of each frame's newest topology."""

    A: np.ndarray
    C: np.ndarray
    K: np.ndarray
    body_ref: np.ndarray
    omega: np.ndarray
    terrain: np.ndarray
    terrain_mask: np.ndarray
    rebuild: np.ndarray
    topology: np.ndarray
    sigma: float
    terrain_scale: float
    settings: InteractionMeshSettings = field(default_factory=InteractionMeshSettings)

    @property
    def num_frames(self) -> int:
        return len(self.A)

    def energy(self, body: np.ndarray, frames: Any = None) -> np.ndarray:
        """Energy ``[F]`` of body vertices ``body [F, 21, 3]`` at ``frames`` (default all)."""
        f = slice(None) if frames is None else frames
        return interaction_mesh_energy(body, self.A[f], self.C[f], self.K[f])

    def jax(self) -> dict[str, Any]:
        """``A``, ``C``, ``K``, ``omega`` and ``body_ref`` as JAX arrays (the per-frame inputs of a scan)."""
        import jax.numpy as jnp

        return {k: jnp.asarray(getattr(self, k)) for k in ("A", "C", "K", "omega", "body_ref")}


# --------------------------------------------------------------------------------------------- human vertices
def human_body_vertices(
    motion: Any,
    contacts: ContactPatches | None = None,
    *,
    ankle_height: float | None = None,
    heel_offset: float | None = None,
    toe_offset: float | None = None,
    palm_offset: float | None = None,
    head_offset: float = 0.175,
    lift_joints: bool = True,
    hinge: np.ndarray | None = None,
) -> np.ndarray:
    """The 21 body vertices ``[T, 21, 3]`` of a PARC motion (human frame and scale), from joint positions only.

    Pelvis, torso, shoulders, elbows, wrists, hips, knees and ankles are the joints. The head is ``head_offset``
    past the head joint along the neck (torso joint to head joint). Without contact a foot is neutral on its shin:
    up along the shin, left along the knee's hinge axis (:func:`~.frames.limb_hinge_axes`, or ``hinge [T, 4, 3]``),
    heel ``heel_offset`` behind and toe ``toe_offset`` ahead of the ankle, ``ankle_height`` below it; the palm is
    ``palm_offset`` past the wrist along the forearm. Defaults: the PARC foot box and hand sphere.

    In contact (``contacts``, activation ``a``) the vertices are rebuilt on the contact patch and blended by ``a``:
    heel and toe lie on the patch plane under the ankle, along the foot's heading projected on the plane; the palm
    is the wrist's projection on the plane. With ``lift_joints`` an ankle (wrist) that is closer to the patch plane
    than ``ankle_height`` (``palm_offset``), which a planted foot (hand) cannot be, is raised to it along the patch
    normal, and the knee (elbow) by half as much: the hhtools slopes put the human up to 20 cm inside them."""
    from emr.human.parc import PARC_FOOT_BOX, PARC_HAND_RADIUS, PARC_SOLE_OFFSET
    from emr.tasks.parkour.frames import PARKOUR_LIMBS, limb_hinge_axes

    (cx, _, _), (hx, _, _) = PARC_FOOT_BOX
    ankle_height = -PARC_SOLE_OFFSET if ankle_height is None else float(ankle_height)
    heel_offset = hx - cx if heel_offset is None else float(heel_offset)
    toe_offset = hx + cx if toe_offset is None else float(toe_offset)
    palm_offset = PARC_HAND_RADIUS if palm_offset is None else float(palm_offset)
    p = motion.positions
    t = len(p)
    joint = {
        "pelvis": "pelvis",
        "torso": "torso",
        "l_shoulder": "left_upper_arm",
        "r_shoulder": "right_upper_arm",
        "l_elbow": "left_lower_arm",
        "r_elbow": "right_lower_arm",
        "l_wrist": "left_hand",
        "r_wrist": "right_hand",
        "l_hip": "left_thigh",
        "r_hip": "right_thigh",
        "l_knee": "left_shin",
        "r_knee": "right_shin",
        "l_ankle": "left_foot",
        "r_ankle": "right_foot",
    }
    out = np.zeros((t, N_BODY, 3))
    for name, j in joint.items():
        out[:, _V[name]] = p[:, motion.index(j)]
    neck = _unit(p[:, motion.index("head")] - p[:, motion.index("torso")])
    out[:, _V["head"]] = p[:, motion.index("head")] + head_offset * neck
    hinge = limb_hinge_axes(motion)[0] if hinge is None else np.asarray(hinge)
    con = ContactPatches.none(t) if contacts is None else contacts
    for e, eff in enumerate(EFFECTORS):
        s = eff[0]
        a, x0, n = con.activation[:, e, None], con.point[:, e], _unit(con.normal[:, e])
        active = a[:, 0] > 0
        if eff.endswith("foot"):
            ia, ik = _V[f"{s}_ankle"], _V[f"{s}_knee"]
            ankle, knee = out[:, ia].copy(), out[:, ik].copy()
            up = _unit(knee - ankle)
            left = hinge[:, PARKOUR_LIMBS.index(f"{eff.split('_')[0]}_leg")]
            left = _unit(left - np.sum(left * up, axis=-1, keepdims=True) * up)
            fwd = np.cross(left, up)
            heel = ankle - heel_offset * fwd - ankle_height * up
            toe = ankle + toe_offset * fwd - ankle_height * up
            h = np.sum((ankle - x0) * n, axis=-1, keepdims=True)
            if lift_joints:
                lift = np.where(active[:, None], a * np.maximum(ankle_height - h, 0.0), 0.0) * n
                out[:, ia], out[:, ik] = ankle + lift, knee + 0.5 * lift
            base = ankle - h * n
            fwd_t = fwd - np.sum(fwd * n, axis=-1, keepdims=True) * n
            alt = left - np.sum(left * n, axis=-1, keepdims=True) * n  # the foot points along the normal: use left
            fwd_t = np.where(np.linalg.norm(fwd_t, axis=-1, keepdims=True) > 0.2, _unit(fwd_t), np.cross(_unit(alt), n))
            w = np.where(active[:, None], a, 0.0)
            out[:, _V[f"{s}_heel"]] = (1 - w) * heel + w * (base - heel_offset * fwd_t)
            out[:, _V[f"{s}_toe"]] = (1 - w) * toe + w * (base + toe_offset * fwd_t)
        else:
            iw, ie = _V[f"{s}_wrist"], _V[f"{s}_elbow"]
            wrist, elbow = out[:, iw].copy(), out[:, ie].copy()
            palm = wrist + palm_offset * _unit(wrist - elbow)
            h = np.sum((wrist - x0) * n, axis=-1, keepdims=True)
            if lift_joints:
                lift = np.where(active[:, None], a * np.maximum(palm_offset - h, 0.0), 0.0) * n
                out[:, iw], out[:, ie] = wrist + lift, elbow + 0.5 * lift
            w = np.where(active[:, None], a, 0.0)
            out[:, _V[f"{s}_palm"]] = (1 - w) * palm + w * (wrist - h * n)
    return out


# --------------------------------------------------------------------------------------------- space warp
def warp_to_terrain_scale(
    points: np.ndarray,
    features: np.ndarray,
    sigma: float,
    terrain_scale: float | str = 1.0,
    *,
    pinned: np.ndarray | None = None,
    power: float = 4.0,
    chunk: int = 4096,
) -> np.ndarray:
    """Carry ``points [..., 3]`` of the scaled space (human positions times ``sigma``) to the world of a terrain of
    scale ``terrain_scale`` (``1.0``: the obstacles at their true size; ``"leg"`` or ``sigma``: the terrain scaled
    with the robot, where the warp is the identity).

    ``features [K, 3]`` are terrain feature vertices ``v_k`` at the human's scale (edges, corners, patch samples, the
    floor). The warp ``W`` adds a displacement interpolated from the features' own displacements
    ``(terrain_scale - sigma) * v_k`` with inverse-distance weights ``1 / |x - sigma v_k| ** power``, so:

    * ``W(sigma * v_k) == terrain_scale * v_k`` at every pinned feature (``pinned [K]``, default all): the body meets
      the obstacle where it really is;
    * away from the obstacles the displacement is nearly constant, so strides keep the robot's size there; between
      two obstacles the ground is stretched;
    * features that are not pinned (the floor) fix the height only: the horizontal displacement comes from the
      pinned features alone, the vertical one from all of them (a floor stays a floor).

    The weights have zero slope at a feature (``power > 1``): close to an obstacle the warp is a translation."""
    x = np.asarray(points, dtype=np.float64)
    tau = float(sigma) if isinstance(terrain_scale, str) else float(terrain_scale)
    if isinstance(terrain_scale, str) and terrain_scale != "leg":
        raise ValueError(f"terrain_scale must be a number or 'leg', got {terrain_scale!r}")
    v = np.asarray(features, dtype=np.float64).reshape(-1, 3)
    if tau == float(sigma) or len(v) == 0:
        return x.copy()
    pin = np.ones(len(v), dtype=bool) if pinned is None else np.asarray(pinned, dtype=bool)
    src, disp = sigma * v, (tau - sigma) * v
    flat = x.reshape(-1, 3)
    out = flat.copy()

    def interpolate(q: np.ndarray, sel: np.ndarray, cols: slice) -> np.ndarray:
        d2 = np.sum((q[:, None] - src[sel][None]) ** 2, axis=-1)
        near = d2.argmin(axis=1)
        hit = d2[np.arange(len(q)), near] < 1e-18
        w = 1.0 / np.maximum(d2, 1e-30) ** (0.5 * power)
        w /= w.max(axis=1, keepdims=True)  # keeps the sum finite next to a feature
        val = (w @ disp[sel][:, cols]) / w.sum(axis=1, keepdims=True)
        return np.where(hit[:, None], disp[sel][near][:, cols], val)

    every = np.ones(len(v), dtype=bool)
    for s in range(0, len(flat), chunk):
        q = flat[s : s + chunk]
        if pin.any():
            out[s : s + chunk, :2] += interpolate(q, pin, slice(0, 2))
        out[s : s + chunk, 2:] += interpolate(q, every, slice(2, 3))
    return out.reshape(x.shape)


# --------------------------------------------------------------------------------------------- Laplacian
def _body_neighbors(points: np.ndarray, k: int) -> list[np.ndarray]:
    """Neighbours of the first 21 vertices in the Delaunay tetrahedralisation of ``points [N, 3]``; a vertex the
    tetrahedralisation leaves out (or all of them when it fails) gets its ``k`` nearest vertices."""
    from scipy.spatial import Delaunay, QhullError

    nb: list[np.ndarray] = [np.zeros(0, dtype=np.int64)] * N_BODY
    try:
        indptr, idx = Delaunay(points).vertex_neighbor_vertices
        nb = [np.asarray(idx[indptr[i] : indptr[i + 1]], dtype=np.int64) for i in range(N_BODY)]
    except (QhullError, ValueError):
        pass
    for i in range(N_BODY):
        if len(nb[i]) == 0:
            d = np.linalg.norm(points - points[i], axis=-1)
            d[i] = np.inf
            nb[i] = np.argsort(d)[: min(k, len(points) - 1)].astype(np.int64)
    return nb


def body_laplacian(points: np.ndarray, neighbors: list[np.ndarray], k: float) -> np.ndarray:
    """Body rows ``[21, N]`` of the Laplacian of vertices ``points [N, 3]`` (the 21 body vertices first):
    ``L[i, i] = 1``, ``L[i, j] = -w_ij`` with ``w_ij = exp(-k |p_i - p_j|)`` normalised over the neighbours of
    ``i``."""
    lap = np.zeros((N_BODY, len(points)))
    for i, nb in enumerate(neighbors):
        w = np.exp(-k * np.linalg.norm(points[nb] - points[i], axis=-1))
        lap[i, nb] = -w / max(float(w.sum()), 1e-300)
        lap[i, i] = 1.0
    return lap


def _quadratic(
    body: np.ndarray,
    terrain: np.ndarray,
    terrain_robot: np.ndarray,
    neighbors: list[np.ndarray],
    k: float,
    omega: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    lap = body_laplacian(np.concatenate([body, terrain]), neighbors, k)
    lb, lt = lap[:, :N_BODY], lap[:, N_BODY:]
    d = lt @ (terrain_robot - terrain) - lb @ body  # L_T T_r - L [B_w ; T_w]
    wl = omega[:, None] * lb
    return lb.T @ wl, wl.T @ d, float(np.sum(omega[:, None] * d * d))


def _select_terrain(
    cand: np.ndarray,
    priority: np.ndarray,
    body: np.ndarray,
    anchors: np.ndarray,
    previous: np.ndarray,
    st: InteractionMeshSettings,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Terrain vertices of one topology: the anchors, then the candidates within the radius of the body's centre,
    class by class (edges, support, wall feet, floor). Within a class the vertices of the previous topology come
    first (so the set changes little between rebuilds), then the others, each group from the nearest to the body
    outward; a candidate is taken when it is farther than the class spacing from every vertex chosen so far.
    Returns the anchor points used and the candidate indices."""
    budget = int(st.terrain_vertices)
    sep = st.min_separation * sigma
    chosen = np.zeros((0, 3))

    def apart(p: np.ndarray, dist: float) -> bool:
        return len(chosen) == 0 or float(np.linalg.norm(chosen - p, axis=-1).min()) > dist

    for a in anchors[:budget]:
        if np.linalg.norm(body - a, axis=-1).min() > sep and apart(a, sep):
            chosen = np.concatenate([chosen, a[None]])
    n_anchor = len(chosen)
    near = np.flatnonzero(np.linalg.norm(cand - body.mean(axis=0), axis=-1) <= st.radius * sigma)
    to_body = np.linalg.norm(cand[near][:, None] - body[None], axis=-1).min(axis=1) if len(near) else np.zeros(0)
    near, to_body = near[to_body > sep], to_body[to_body > sep]
    was = np.zeros(len(cand), dtype=bool)
    was[previous] = True
    picked: list[int] = []
    for cls_id, spacing in zip((EDGE, SUPPORT, BASE, FLOOR), st.spacing, strict=True):
        sel = priority[near] == cls_id
        idx, d = near[sel], to_body[sel]
        order = np.lexsort((d, ~was[idx]))  # the previous topology's vertices first, each group nearest first
        for j in idx[order]:
            if len(chosen) >= budget:
                break
            if apart(cand[j], spacing * sigma):
                picked.append(int(j))
                chosen = np.concatenate([chosen, cand[j][None]])
    return chosen[:n_anchor], np.asarray(picked, dtype=np.int64)


def build_interaction_mesh(
    body: np.ndarray,
    candidates: TerrainCandidates,
    sigma: float,
    *,
    terrain_scale: float | str = "leg",
    contacts: ContactPatches | None = None,
    clearance: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    settings: InteractionMeshSettings | None = None,
    terrain_target: Callable[[np.ndarray], np.ndarray] | None = None,
) -> InteractionMeshData:
    """Per-frame interaction-mesh arrays of a clip (module docstring).

    ``body [T, 21, 3]``: the human's body vertices (:func:`human_body_vertices`), ``candidates``: the terrain points
    the mesh may use, both in the human's frame and scale. ``sigma``: the scale of the robot against the human (the
    leg-length ratio). ``terrain_scale``: ``"leg"`` (the terrain is scaled by ``sigma`` with the motion) or a number
    (``1.0``: the terrain keeps its true size and the source is carried there by :func:`warp_to_terrain_scale`).
    ``contacts``: the effectors' contacts (anchor vertices, weight attenuation, forced rebuilds). ``clearance``: the
    distance of each body vertex to the terrain, ``[T, 21]`` in the human's scale or a function of points
    ``[N, 3] -> [N]``; default the distance to the nearest candidate. ``terrain_target``: a map from the warped
    terrain vertices ``[N, 3]`` to the robot's terrain vertices, for a terrain that differs from the source's
    (obstacle variations); default they are the same.

    The robot's terrain is ``terrain_scale * v`` for every pinned candidate ``v``."""
    st = settings or InteractionMeshSettings()
    body = np.asarray(body, dtype=np.float64)
    t_n = len(body)
    if body.shape != (t_n, N_BODY, 3):
        raise ValueError(f"body must be [T, {N_BODY}, 3], got {body.shape}")
    sigma = float(sigma)
    tau = sigma if isinstance(terrain_scale, str) else float(terrain_scale)
    con = ContactPatches.none(t_n) if contacts is None else contacts
    if len(con.activation) != t_n:
        raise ValueError("contacts and body must have the same number of frames")

    def warp(p: np.ndarray) -> np.ndarray:
        return warp_to_terrain_scale(
            sigma * p, candidates.points, sigma, tau, pinned=candidates.pinned, power=st.warp_power
        )

    body_w, cand_w, anchor_w = warp(body), warp(candidates.points), warp(con.point)
    if clearance is None:
        cp = candidates.points
        dist = (
            np.stack([np.linalg.norm(b[:, None] - cp[None], axis=-1).min(axis=1) for b in body])
            if len(cp)
            else np.full((t_n, N_BODY), np.inf)
        )
    elif callable(clearance):
        dist = np.asarray(clearance(body.reshape(-1, 3))).reshape(t_n, N_BODY)
    else:
        dist = np.asarray(clearance, dtype=np.float64).reshape(t_n, N_BODY)
    near = np.exp(-np.maximum(dist, 0.0) / st.d0)
    if st.omega_sigma > 0 and t_n > 1:
        from scipy.ndimage import gaussian_filter1d

        near = gaussian_filter1d(near, st.omega_sigma, axis=0, mode="nearest")
    omega = np.asarray(st.omega_base)[None] * (1.0 + st.beta * near)
    for e, eff in enumerate(EFFECTORS):
        for name in EFFECTOR_VERTICES[eff]:
            omega[:, _V[name]] *= 1.0 - st.contact_attenuation * np.clip(con.activation[:, e], 0.0, 1.0)
    state = con.activation > 0.5
    soon = np.zeros((t_n, 4), dtype=np.int64)  # the frame whose anchor point an effector's vertex uses, -1: none
    nxt = np.full(4, -1)
    for t in range(t_n - 1, -1, -1):
        nxt = np.where(con.activation[t] > 0, t, nxt)
        soon[t] = np.where((nxt >= 0) & (nxt - t <= st.anchor_lookahead), nxt, -1)

    k = st.decay / sigma
    fade, stride = max(int(st.fade), 1), max(int(st.stride), 1)
    topologies: list[tuple[np.ndarray, list[np.ndarray]]] = []
    topo_of = np.zeros(t_n, dtype=np.int64)
    rebuild = np.zeros(t_n, dtype=bool)
    built, previous = -1, np.zeros(0, dtype=np.int64)
    n_t = int(st.terrain_vertices)
    terrain, mask = np.zeros((t_n, n_t, 3)), np.zeros((t_n, n_t), dtype=bool)
    a_out, c_out, k_out = np.zeros((t_n, N_BODY, N_BODY)), np.zeros((t_n, N_BODY, 3)), np.zeros(t_n)
    for t in range(t_n):
        if (
            built < 0
            or t - built >= stride
            or (state[t] != state[built]).any()
            or np.linalg.norm(body_w[t] - body_w[built], axis=-1).max() > st.rebuild_disp * sigma
        ):
            anchors = np.asarray([anchor_w[soon[t, e], e] for e in range(4) if soon[t, e] >= 0]).reshape(-1, 3)
            used, previous = _select_terrain(cand_w, candidates.priority, body_w[t], anchors, previous, st, sigma)
            verts = np.concatenate([used, cand_w[previous]])
            topologies.append((verts, _body_neighbors(np.concatenate([body_w[t], verts]), int(st.neighbors))))
            built, rebuild[t] = t, True
        topo_of[t] = len(topologies) - 1
        terrain[t, : len(topologies[-1][0])] = topologies[-1][0]
        mask[t, : len(topologies[-1][0])] = True
        ids, counts = np.unique(topo_of[np.maximum(np.arange(t - fade + 1, t + 1), 0)], return_counts=True)
        for g, c in zip(ids, counts, strict=True):
            verts, nb = topologies[g]
            a, cc, kk = _quadratic(
                body_w[t],
                verts,
                verts if terrain_target is None else np.asarray(terrain_target(verts)),
                nb,
                k,
                omega[t],
            )
            w = c / fade
            a_out[t] += w * a
            c_out[t] += w * cc
            k_out[t] += w * kk
    return InteractionMeshData(a_out, c_out, k_out, body_w, omega, terrain, mask, rebuild, topo_of, sigma, tau, st)


# --------------------------------------------------------------------------------------------- energy and GN
def interaction_mesh_energy(
    body: np.ndarray, a: np.ndarray, c: np.ndarray, const: np.ndarray | float = 0.0
) -> np.ndarray:
    """``tr(B^T A B) + 2 tr(B^T C) + const`` for ``body [..., 21, 3]``, ``a [..., 21, 21]``, ``c [..., 21, 3]``
    (numpy)."""
    body = np.asarray(body, dtype=np.float64)
    return np.sum(body * (np.asarray(a) @ body + 2.0 * np.asarray(c)), axis=(-2, -1)) + const


def interaction_mesh_gn(
    b_r: Any, j_b: Any, a_t: Any, c_t: Any, weight: Any = 1.0, const: Any = 0.0
) -> tuple[Any, Any, Any]:
    """Gauss-Newton terms of the interaction-mesh energy of one frame (JAX; traceable, fixed shapes).

    ``b_r [21, 3]``: the robot's body vertices at the current pose. ``j_b [21, 3, nv]``: their Jacobian (the position
    rows of ``point_jacobians`` of the 21 link points). ``a_t [21, 21]``, ``c_t [21, 3]``: the frame's arrays.
    Returns ``(H [nv, nv], g [nv], energy)`` with ``energy = weight * (tr(B^T A B) + 2 tr(B^T C) + const)``, ``g`` its
    gradient and ``H = 2 * weight * J^T (A (x) I_3) J`` its Gauss-Newton Hessian, so a step ``dq`` changes the energy
    by ``g . dq + dq . H dq / 2`` (exactly, when the vertices are linear in ``dq``). In a velocity QP ``min v . P v /
    2 + c . v`` add ``H`` to ``P`` and ``gain * g`` to ``c``."""
    import jax.numpy as jnp

    b_r, j_b, a_t, c_t = jnp.asarray(b_r), jnp.asarray(j_b), jnp.asarray(a_t), jnp.asarray(c_t)
    ab = a_t @ b_r
    g = 2.0 * weight * jnp.einsum("kan,ka->n", j_b, ab + c_t)
    h = 2.0 * weight * jnp.einsum("kan,kl,lam->nm", j_b, a_t, j_b)
    energy = weight * (jnp.sum(b_r * (ab + 2.0 * c_t)) + const)
    return h, g, energy


__all__ = [
    "ANCHOR",
    "BASE",
    "BODY_VERTEX_NAMES",
    "BONE_VERTEX_PAIRS",
    "EDGE",
    "EFFECTORS",
    "EFFECTOR_VERTICES",
    "FLOOR",
    "N_BODY",
    "OMEGA_BASE",
    "SUPPORT",
    "ContactPatches",
    "InteractionMeshData",
    "InteractionMeshSettings",
    "TerrainCandidates",
    "body_laplacian",
    "build_interaction_mesh",
    "human_body_vertices",
    "interaction_mesh_energy",
    "interaction_mesh_gn",
    "warp_to_terrain_scale",
]
