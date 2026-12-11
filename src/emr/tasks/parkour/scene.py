"""Stage 0 of the parkour solver: the scene of a clip.

From a human clip with its terrain (joint positions only: the data has no ankle, wrist or head rotation) and a robot:

* the terrain the robot runs (:func:`resolve_terrain_scale`: the clip's heightfield times the leg ratio, the mean
  chain ratio or a given scale; a flat floor for a clip without one), its planar patches
  (:func:`~emr.geometry.terrain.segment_terrain`) and the misfit of the human with its
  terrain (:func:`~emr.geometry.terrain.audit_human_terrain_misfit`);
* the contact episodes of the four effectors (:func:`detect_contacts`): proximity to the terrain and low speed with
  hysteresis, no contact in free fall, gaps filled, short episodes dropped;
* for every episode the patch it bears on (a vote over its frames: plane proximity, containment and the load
  direction of the limb), the contact point in the patch's own coordinates (the ankle's or the palm's projection on
  the patch plane, the median over the settled frames, so a human standing inside a slope is cleaned onto it) and
  the contact mode (``flat`` / ``toe`` / ``heel`` / ``edge`` for a foot, ``palm`` / ``hand_edge`` for a hand; from
  the shin's or forearm's direction against the patch normal and the robot's ankle range, never from a rotation of
  the data);
* the inputs of the interaction mesh (:class:`~.interaction_mesh.ContactPatches`, :class:`~.interaction_mesh.
  TerrainCandidates`).

All positions of a :class:`ParkourScene` are in the robot's terrain frame: the human's joints times the terrain
scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emr.geometry.terrain import (
    PLANAR_TOL_DEG,
    STEEP_DEG,
    WALL_NZ,
    Heightfield,
    TerrainSegmentation,
    audit_human_terrain_misfit,
    segment_terrain,
)
from emr.tasks.parkour.config import EFFECTOR_NAMES, ParkourConfig, SceneSpec
from emr.tasks.parkour.contacts import clean_labels, intervals, stance_ankle_height
from emr.tasks.parkour.frames import PARKOUR_LIMBS, limb_hinge_axes
from emr.tasks.parkour.interaction_mesh import (
    EDGE,
    ContactPatches,
    TerrainCandidates,
)

FOOT_MODES = ("flat", "toe", "heel", "edge")
HAND_MODES = ("palm", "hand_edge")
# the parent joint up the limb of each effector's human body, and its limb in PARKOUR_LIMBS
_PARENT = {"left_foot": "left_shin", "right_foot": "right_shin", "left_hand": "left_lower_arm",
           "right_hand": "right_lower_arm"}  # fmt: skip
_LIMB = {"left_foot": "left_leg", "right_foot": "right_leg", "left_hand": "left_arm", "right_hand": "right_arm"}
GRAVITY = 9.81


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def flat_terrain_for(positions: np.ndarray, margin: float = 3.0, dx: float = 0.25) -> Heightfield:
    """A flat floor at z = 0 covering positions ``[..., 3]`` with ``margin`` (m) around them."""
    xy = np.asarray(positions)[..., :2].reshape(-1, 2)
    lo, hi = xy.min(axis=0) - margin, xy.max(axis=0) + margin
    n = np.ceil((hi - lo) / dx).astype(int) + 1
    return Heightfield(np.zeros((int(n[0]), int(n[1]))), lo, dx)


def human_limb_lengths(motion: Any) -> dict[str, float]:
    """Median leg (hip-knee-ankle) and arm (shoulder-elbow-wrist) lengths of a PARC motion (m)."""
    p = motion.positions

    def chain(a: str, b: str, c: str) -> float:
        ia, ib, ic = motion.indices((a, b, c))
        return float(
            np.median(np.linalg.norm(p[:, ib] - p[:, ia], axis=-1) + np.linalg.norm(p[:, ic] - p[:, ib], axis=-1))
        )

    leg = 0.5 * (chain("left_thigh", "left_shin", "left_foot") + chain("right_thigh", "right_shin", "right_foot"))
    arm = 0.5 * (
        chain("left_upper_arm", "left_lower_arm", "left_hand")
        + chain("right_upper_arm", "right_lower_arm", "right_hand")
    )
    return {"leg": leg, "arm": arm}


def resolve_terrain_scale(terrain_scale: str | float, human: dict[str, float], robot: dict[str, float]) -> float:
    """The scale of the robot's terrain against the clip's: ``"leg"`` the leg-length ratio, ``"chain"`` the mean of
    the leg and arm ratios, a number itself."""
    if terrain_scale == "leg":
        return robot["leg"] / human["leg"]
    if terrain_scale == "chain":
        return 0.5 * (robot["leg"] / human["leg"] + robot["arm"] / human["arm"])
    return float(terrain_scale)


@dataclass
class ContactEpisode:
    """One contact of an effector with a terrain patch, frames ``[start, stop)``.

    ``effector``: index in :data:`~.config.EFFECTOR_NAMES`. ``patch_id``: the patch in the scene's segmentation.
    ``point``: the human's contact point on the patch plane (robot terrain frame; where the sole bears,
    :func:`foot_soles`, or the palm centre's projection, median over the settled frames). ``normal``: the patch
    normal. ``heading``: the unit direction in the patch plane the limb's plane points along (forward for a foot,
    away from the elbow for a hand): a prior for the yaw, not a measurement of the foot. ``lean_deg``: the shin's
    (forearm's) lean from the patch normal along the heading (positive forward). ``mode``: the contact mode.
    ``depth``: how far the human's contact point is inside the terrain there (m, the data's own misfit; 0 when it
    is not)."""

    effector: int
    start: int
    stop: int
    patch_id: int
    point: np.ndarray
    normal: np.ndarray
    heading: np.ndarray
    lean_deg: float = 0.0
    mode: str = "flat"
    depth: float = 0.0

    @property
    def name(self) -> str:
        return EFFECTOR_NAMES[self.effector]

    @property
    def kind(self) -> str:
        return "foot" if self.effector < 2 else "hand"


@dataclass
class ParkourScene:
    """The scene of a clip (module docstring)."""

    fps: float
    sigma: float
    terrain_scale: float
    terrain: Heightfield
    seg: TerrainSegmentation
    human: np.ndarray  # [T, J, 3] human joints in the robot's terrain frame
    joint_index: dict[str, int]
    ankle_height: float  # the human's, in its own scale
    labels: np.ndarray  # [T, 4] bool
    episodes: list[ContactEpisode]
    hinge: np.ndarray  # [T, 4, 3] limb hinge axes
    flight: np.ndarray  # [T] bool: no effector bears a contact
    misfit: dict[str, Any] = field(default_factory=dict)
    has_terrain: bool = True

    @property
    def num_frames(self) -> int:
        return len(self.human)

    def joint(self, name: str) -> np.ndarray:
        return self.human[:, self.joint_index[name]]

    def contact_patches(self, ramp: int) -> ContactPatches:
        """The contacts for the interaction mesh, in the human's frame and scale (activation ramped in over ``ramp``
        frames before each episode)."""
        t = self.num_frames
        out = ContactPatches.none(t)
        act, point, normal = out.activation, out.point, out.normal
        for ep in sorted(self.episodes, key=lambda e: e.start):
            e = ep.effector
            a = max(ep.start - ramp, 0)
            point[a : ep.stop, e] = ep.point / self.terrain_scale
            normal[a : ep.stop, e] = ep.normal
            act[ep.start : ep.stop, e] = 1.0
            k = np.arange(a, ep.start)
            x = (k - (ep.start - ramp) + 1) / (ramp + 1)
            act[k, e] = np.maximum(act[k, e], x * x * (3 - 2 * x))
        return ContactPatches(act, point, normal)

    def terrain_candidates(self, human_terrain: Heightfield) -> TerrainCandidates:
        """Terrain points the interaction mesh may use (human scale): the grid's edges, tops, wall feet and floor
        plus the segmentation's convex edges and corners."""
        base = TerrainCandidates.from_heightfield(human_terrain)
        extra = [self.seg.corners.reshape(-1, 3)]
        if len(self.seg.convex_edges):
            extra.append(self.seg.convex_edges[:: max(int(round(0.08 / 0.01)), 1)])
        ex = np.concatenate(extra) / self.terrain_scale if extra else np.zeros((0, 3))
        return TerrainCandidates(
            np.concatenate([ex, base.points]),
            np.concatenate([np.full(len(ex), EDGE, dtype=np.int64), base.priority]),
            np.concatenate([np.ones(len(ex), dtype=bool), base.pinned]),
        )


def smooth_clip(clip: Any, sigma_s: float) -> Any:
    """``clip`` with its joint positions low-pass filtered in time (a zero-phase Gaussian of ``sigma_s`` seconds, at
    the clip's own frame rate: before it is subsampled). The mocap's frame-to-frame noise otherwise reaches every
    target built from the positions (interaction mesh, bone directions, trunk frames) and, through a subsample
    without a filter, aliases into the solve's frame rate."""
    from dataclasses import replace

    from scipy.ndimage import gaussian_filter1d

    motion = clip.motion
    if sigma_s <= 0 or motion.num_frames < 3:
        return clip
    pos = gaussian_filter1d(
        np.asarray(motion.positions, dtype=np.float64), sigma_s * float(motion.fps), axis=0, mode="nearest"
    )
    return replace(clip, motion=replace(motion, positions=pos))


def _hysteresis(enter: np.ndarray, stay: np.ndarray) -> np.ndarray:
    out = np.zeros(len(enter), dtype=bool)
    on = False
    for t in range(len(enter)):
        on = bool(stay[t]) if on else bool(enter[t])
        out[t] = on
    return out


def _speed(p: np.ndarray, fps: float) -> np.ndarray:
    v = np.gradient(p, axis=0) * fps
    return np.linalg.norm(v, axis=-1)


def free_fall(pelvis: np.ndarray, fps: float, scale: float, share: float) -> np.ndarray:
    """``[T]`` whether the body is in free fall: the pelvis' vertical acceleration (smoothed over about 0.1 s, in
    the human's scale) is below ``-share * g``."""
    from scipy.ndimage import gaussian_filter1d

    z = gaussian_filter1d(pelvis[:, 2] / scale, sigma=max(0.035 * fps, 0.5), mode="nearest")
    acc = np.gradient(np.gradient(z)) * fps * fps
    fall = acc < -share * GRAVITY
    return fall & np.roll(fall, 1) & np.roll(fall, -1)  # three frames in a row


def foot_soles(
    ankle: np.ndarray, terrain: Heightfield, gap: float, band: float, window: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the human's sole bears under each ankle ``[N, 3]``: ``(sole [N, 3], clear [N], stand [N])``, in the
    robot's terrain frame (``gap``: the stance ankle height, measured along gravity on the floor; ``band``: the
    contact band, how far above the terrain a sole still counts as on it).

    The data has no foot rotation, so the sole is placed from the ankle. A foot *stands* on the surface straight
    under it when that surface is a support (tilted less than
    :data:`~emr.geometry.terrain.STEEP_DEG`) and the foot is on it: its sole reaches it
    (the ankle at most ``gap + band`` above it), or the terrain nearest to the ankle is that same surface (the
    normals agree within :data:`~emr.geometry.terrain.PLANAR_TOL_DEG`: a forefoot set on a
    slope ahead of a raised heel). An ankle inside the terrain stands on the surface over it when it is inside
    that surface (its depth below it is no more than its distance to the terrain over the cosine of the steep
    limit, as for a support; an ankle pushed into a box's side is not under the box top). A standing foot's sole
    bears on the surface on the vertical line through the ankle: where the stance height is measured, and where
    the robot keeps the human's leg (its root is lowered vertically). The orthogonal projection of the ankle is
    uphill of it by up to the ankle height times the slope's sine: in stance on the clips' slopes the ankle's
    vertical clearance is its stance height and its distance along the slope normal 20 % less. A foot that does
    not stand presses part of its sole on what is nearest (a rim it overhangs, a wall, the steep part of a curved
    ramp): its sole bears on the terrain point closest to the ankle, along that surface's normal. ``clear``: the
    sole's signed distance to the terrain (``gap`` below the ankle along gravity for a standing foot, along the
    normal otherwise; negative inside: the data's own misfit)."""
    a = np.asarray(ankle, dtype=np.float64).reshape(-1, 3)
    phi, grad = terrain.sdf(a, window=window)
    under = a.copy()
    under[:, 2] = terrain.height(a[:, :2])
    m = terrain.normal(a[:, :2])
    c = a[:, 2] - under[:, 2]
    tol = 0.02 * terrain.dx
    cos_steep = np.cos(np.radians(STEEP_DEG))
    reach = (c >= 0.0) & ((c <= gap + band) | (np.sum(grad * m, axis=-1) >= np.cos(np.radians(PLANAR_TOL_DEG))))
    inside = (c < 0.0) & (phi <= cos_steep * c + tol)
    stand = (m[:, 2] >= cos_steep) & (reach | inside)
    clear = np.where(stand, terrain.sdf(a - np.array([0.0, 0.0, gap]), window=window)[0], phi - gap)
    return np.where(stand[:, None], under, a - phi[:, None] * grad), clear, stand


def detect_contacts(
    human: np.ndarray,
    joint_index: dict[str, int],
    terrain: Heightfield,
    fps: float,
    scale: float,
    ankle_height: float,
    spec: SceneSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contact labels ``[T, 4]`` of the effectors, their contact points ``[T, 4, 3]`` (the ankle joint; the palm
    point past the wrist along the forearm) and the free-fall flags ``[T]``. Lengths of ``spec`` are in the human's
    scale; ``human`` is in the robot's terrain frame (times ``scale``). A foot's distance to the terrain is the
    ankle's less the ankle height: where its sole reaches, turned about the ankle (a forefoot on a slope ahead of
    the ankle, a foot on a rim past it); where the sole bears is placed afterwards (:func:`foot_soles`). A hand's
    is that of its palm sphere."""
    from emr.human.parc import PARC_HAND_RADIUS

    t = len(human)
    labels = np.zeros((t, 4), dtype=bool)
    points = np.zeros((t, 4, 3))
    flight = free_fall(human[:, joint_index["pelvis"]], fps, scale, spec.ballistic_g)
    for e, name in enumerate(EFFECTOR_NAMES):
        p = human[:, joint_index[name]]
        up = _unit(human[:, joint_index[_PARENT[name]]] - p)
        if e < 2:
            cp = p
            enter, leave, v_in, v_out = spec.enter, spec.leave, spec.speed, spec.speed_leave
            min_frames = spec.min_frames
            d = terrain.sdf(p, window=3)[0] - ankle_height * scale
        else:
            cp = p - up * PARC_HAND_RADIUS * scale
            enter, leave, v_in, v_out = spec.hand_enter, spec.hand_leave, spec.hand_speed, spec.hand_speed_leave
            min_frames = spec.hand_min_frames
            if not spec.hands:
                points[:, e] = cp
                continue
            d = terrain.sdf(cp, window=3)[0] - PARC_HAND_RADIUS * scale
        points[:, e] = cp
        v = _speed(cp, fps)
        on = _hysteresis((d < enter * scale) & (v < v_in * scale), (d < leave * scale) & (v < v_out * scale))
        if e < 2:  # a hand may bear on a box while the pelvis swings over it in near free fall
            on &= ~flight
        labels[:, e] = clean_labels(on[:, None], min_frames, spec.fill_gaps)[:, 0]
    return labels, points, flight


def split_slides(points: np.ndarray, limit: float, min_frames: int, offset: int = 0) -> list[tuple[int, int]]:
    """Cut a contact whose point ``[N, 3]`` travels into spans that each stay within ``limit`` of their own mean (a
    hand that slides along a box top, or is set down again, is several contacts and not one anchor). Spans shorter
    than ``min_frames`` are dropped: the effector is on its way there. Returns ``(start, stop)`` plus ``offset``."""
    out, a = [], 0
    n = len(points)
    while a < n:
        b = a + 1
        while (
            b < n
            and np.linalg.norm(points[b] - points[a : b + 1].mean(axis=0)) <= limit
            and (np.linalg.norm(points[a] - points[a : b + 1].mean(axis=0)) <= limit)
        ):
            b += 1
        if b - a >= min_frames:
            out.append((a + offset, b + offset))
        a = b
    return out


def _foot_patch(seg: TerrainSegmentation, sole: np.ndarray, up: np.ndarray, scale: float, spec: SceneSpec) -> int:
    """The patch a foot episode bears on (``sole [N, 3]``: :func:`foot_soles`, ``up``: ankle to knee). A foot is on
    what its soles are on: the patch under most of them, unless that is a wall (the soles then reach over its rim
    or press on its face); else the vote of the soles and the shin's load direction
    (:meth:`~emr.geometry.terrain.TerrainSegmentation.vote_patch`)."""
    ids = seg.patch_at_xy(sole[:, :2])
    top = int(np.bincount(ids).argmax())
    if (ids == top).mean() > 0.5 and seg.patches[top].kind != "wall":
        return top
    return seg.vote_patch(sole, up, reach=spec.vote_reach * scale, tol=spec.vote_tol * scale)[0]


def _dangles(sole: np.ndarray, pelvis: np.ndarray, terrain: Heightfield, thigh: float) -> bool:
    """Whether a foot hangs below a seated body (medians over the frames): the pelvis is within a thigh's length of
    the surface under it (the body sits or crouches on it) and the sole is below that surface."""
    seat = terrain.height(pelvis[:, :2])
    return bool(np.median(pelvis[:, 2] - seat) < thigh and np.median(sole[:, 2] - seat) < 0.0)


def _episode(
    e: int,
    a: int,
    b: int,
    cp: np.ndarray,
    up: np.ndarray,
    hinge: np.ndarray,
    seg: TerrainSegmentation,
    scale: float,
    gap: float,
    spec: SceneSpec,
    pelvis: np.ndarray | None = None,
    thigh: float = 0.0,
) -> ContactEpisode | None:
    """The episode of effector ``e`` over frames ``[a, b)``: its patch, point, heading and lean (None when no patch
    is in reach, or a foot only dangles at a wall). ``pelvis [T, 3]`` / ``thigh``: the human's pelvis path and
    thigh length (robot terrain frame), for a foot at a wall."""
    terrain = seg.heightfield
    trim = 2 if b - a > 5 else 0
    sl = slice(a + trim, b - trim)
    rel = slice(trim, (b - a) - trim)
    if e < 2:
        sole, clear, _ = foot_soles(cp[a:b], terrain, gap, spec.leave * scale)
        pid = _foot_patch(seg, sole, up[a:b], scale, spec)
    else:
        phi, grad = terrain.sdf(cp[a:b], window=3)
        sole = cp[a:b] - phi[:, None] * grad
        pid, _ = seg.vote_patch(sole, up[a:b], reach=spec.vote_reach * scale, tol=spec.vote_tol * scale)
    if pid < 0:
        return None
    patch = seg.patches[pid]
    n = np.asarray(patch.normal, dtype=np.float64)
    # the contact point on the patch plane: the median of the soles (a foot), of the palm centres (a hand)
    point = patch.project(np.median(patch.project(sole[rel] if e < 2 else cp[sl]), axis=0))
    if e < 2:
        # a wall, a face whose normal has less than WALL_NZ of the vertical (steeper than 72.5 deg; a gentler face of
        # a ramp is a slope patch), bears a foot only where the shin pushes into it, the sole stays on it and the
        # foot is not hanging below a body that sits on the wall's top (a leg dangling beside a wall or dragged up
        # it does not stand on it). On a slope it is the surface under the soles that counts: a band of a curved
        # ramp is steeper at its top than its fitted plane
        m = _unit(np.median(terrain.normal(sole[rel][:, :2]), axis=0))
        if patch.kind == "wall" or (patch.kind == "slope" and m[2] < WALL_NZ):
            n_w = n if patch.kind == "wall" else m
            push = float(np.mean(up[sl] @ n_w))
            travel = float(np.linalg.norm(sole[rel][-1] - sole[rel][0]))
            hangs = pelvis is not None and _dangles(sole[rel], pelvis[sl], terrain, thigh)
            if push < spec.wall_push or travel > spec.foot_slide * scale or hangs:
                return None
    # the limb's plane in the patch: a foot points along hinge x normal, a hand away from the elbow
    u = _unit(np.median(up[sl], axis=0))
    if e < 2:
        h = _unit(np.median(hinge[sl], axis=0))
        f = np.cross(h, n)
    else:
        f = -(u - (u @ n) * n)
    if np.linalg.norm(f) < 0.2:  # the limb stands on the normal: no heading from it
        f = np.cross(n, np.cross(np.array([1.0, 0.0, 0.0]), n))
        if np.linalg.norm(f) < 0.2:
            f = np.cross(n, np.cross(np.array([0.0, 1.0, 0.0]), n))
    f = _unit(f - (f @ n) * n)
    if e < 2:
        lean = float(np.degrees(np.arctan2(u @ f, max(u @ n, 1e-9))))
        depth = float(max(-np.median(clear[rel]), 0.0))
    else:
        lean = float(np.degrees(np.arccos(u @ n)))
        depth = float(max(gap - np.median((cp[sl] - point) @ n), 0.0))
    return ContactEpisode(e, a, b, int(pid), point, n, f, lean, "flat" if e < 2 else "palm", depth)


def contact_mode(ep: ContactEpisode, ankle_pitch: tuple[float, float], near_edge: bool, slack_deg: float = 40.0) -> str:
    """The contact mode of an episode. A foot is ``flat`` unless the shin leans further than the robot's ankle
    reaches (``ankle_pitch``: lower and upper limit, rad; a forward lean is a negative pitch) plus ``slack_deg``:
    ``toe`` forward, ``heel`` backward; ``edge`` when its footprint cannot lie in the patch. A hand is ``palm``,
    or ``hand_edge`` at the rim of its patch."""
    if ep.kind == "hand":
        return "hand_edge" if near_edge else "palm"
    lo, hi = np.degrees(ankle_pitch[0]), np.degrees(ankle_pitch[1])
    if ep.lean_deg > -lo + slack_deg:
        return "toe"
    if ep.lean_deg < -(hi + slack_deg):
        return "heel"
    return "edge" if near_edge else "flat"


def build_scene(clip: Any, config: ParkourConfig, robot_lengths: dict[str, float]) -> ParkourScene:
    """The scene of a clip at the config's frame rate (``clip``: a
    :class:`~emr.datasets.parc_ms.ParkourClip` already resampled). ``robot_lengths``: the
    robot's ``leg`` and ``arm`` chain lengths (m)."""
    from emr.human.parc import PARC_HAND_RADIUS

    spec, motion = config.scene, clip.motion
    lengths = human_limb_lengths(motion)
    sigma = robot_lengths["leg"] / lengths["leg"]
    scale = resolve_terrain_scale(config.terrain_scale, lengths, robot_lengths)
    human = np.asarray(motion.positions, dtype=np.float64) * scale
    if clip.terrain is not None:
        terrain = clip.terrain.scaled(scale)
    else:
        terrain = flat_terrain_for(human)
    seg = segment_terrain(terrain)
    h_a = (
        spec.ankle_height
        if spec.ankle_height is not None
        else stance_ankle_height(motion, clip.terrain, spec.ankle_height_default)
    )
    joint_index = {n: motion.index(n) for n in motion.joint_names}
    labels, points, flight = detect_contacts(human, joint_index, terrain, float(motion.fps), scale, h_a, spec)
    hinge = limb_hinge_axes(motion)[0]
    limb_col = {n: PARKOUR_LIMBS.index(_LIMB[n]) for n in EFFECTOR_NAMES}
    pelvis = human[:, joint_index["pelvis"]]
    thigh = float(
        np.median(
            np.linalg.norm(human[:, [joint_index["left_shin"], joint_index["right_shin"]]]
                           - human[:, [joint_index["left_thigh"], joint_index["right_thigh"]]], axis=-1)
        )
    )  # fmt: skip
    episodes: list[ContactEpisode] = []
    for e, name in enumerate(EFFECTOR_NAMES):
        up = _unit(human[:, joint_index[_PARENT[name]]] - human[:, joint_index[name]])
        gap = (h_a if e < 2 else PARC_HAND_RADIUS) * scale
        keep = np.zeros(len(human), dtype=bool)
        spans = intervals(labels[:, e])
        if e >= 2 and spec.hand_slide > 0:
            spans = [
                c
                for a, b in spans
                for c in split_slides(points[a:b, e], spec.hand_slide * scale, spec.hand_min_frames, a)
            ]
        for a, b in spans:
            ep = _episode(
                e, a, b, points[:, e], up, hinge[:, limb_col[name]], seg, scale, gap, spec, pelvis, thigh
            )  # fmt: skip
            if ep is None:
                continue
            if e >= 2 and not spec.hand_floor and seg.patches[ep.patch_id].kind == "floor":
                continue
            episodes.append(ep)
            keep[a:b] = True
        labels[:, e] = keep
    misfit = audit_human_terrain_misfit(motion, clip.terrain, float(h_a)) if clip.terrain is not None else {}
    return ParkourScene(
        fps=float(motion.fps),
        sigma=float(sigma),
        terrain_scale=float(scale),
        terrain=terrain,
        seg=seg,
        human=human,
        joint_index=joint_index,
        ankle_height=float(h_a),
        labels=labels,
        episodes=episodes,
        hinge=hinge,
        flight=~labels.any(axis=1),
        misfit=misfit,
        has_terrain=clip.terrain is not None,
    )


__all__ = [
    "FOOT_MODES",
    "HAND_MODES",
    "ContactEpisode",
    "ParkourScene",
    "build_scene",
    "contact_mode",
    "detect_contacts",
    "flat_terrain_for",
    "foot_soles",
    "free_fall",
    "human_limb_lengths",
    "resolve_terrain_scale",
    "smooth_clip",
]
