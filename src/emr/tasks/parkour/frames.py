"""Limb frames of PARC clips rebuilt from the bones.

The rotations of a PARC MS clip are not reliable on the limbs. The hhtools parkour mocap animates no ankle, wrist or
head joint (those bodies keep their parent's rotation), and its thigh / upper-arm frames are turned about the bone
by an angle that depends on the clip (about -90 deg on the legs of most clips, +90 deg on others, irregular on some;
:func:`~emr.human.parc.parc_limb_twist` measures it): a frame turned about its bone moves no
joint, so the positions are right while a robot tracking the rotations bends its knees about the wrong axis (a
G1 knee then stays straight while the human crouches).

:func:`bone_limb_frames` replaces the rotations of the twelve limb bodies with frames built from the joint positions:

* hinge axis of each knee / elbow: the normal of the plane of its two bones where the joint is bent by more than
  ``blend_deg`` (the side is fixed by the joint: knees bend the shin backward, elbows the forearm forward), smoothed
  over ``sigma_s`` in the parent's frame (pelvis for legs, torso for arms) and carried from the neighbouring bent
  frames into straight phases; far from any bent frame it falls back to a prior in the parent's frame (the pelvis'
  left axis for the knees, ``bone x forward`` for the elbows);
* upper and lower segment: the bone direction and that hinge axis, relative to the rest frame (identity at the
  T-pose), so the two differ by a pure hinge rotation a robot knee / elbow can follow;
* hand and foot: the forearm / shin frame (a neutral wrist / ankle: the data has no wrist or ankle rotation) turned
  flat onto the terrain under it as the palm / sole nears it (``flat_hands`` / ``flat_feet``; fully within
  ``flat_height`` (feet) / ``flat_height_hands``, not at all twice as high): a planted foot is flat, and a hand that
  vaults or catches a ledge puts its palm on it and keeps it level as it pushes off (a neutral wrist would point the
  fingers of a hand just above a box into it).

Legacy and new helpers. :func:`bone_limb_frames`, :func:`limb_hinge` and :func:`terrain_normals` are the frames of the
first parkour solver (``engine.py``) and are kept unchanged until that solver is replaced: the flattened foot / hand
frames snap (the blend follows the clearance over a 6 cm band, the terrain normal is a finite difference) and must
not be tracked by a new objective. The redesigned solver reads only what the data really holds:

* :func:`bone_directions`: the unit directions of twelve bones (:data:`PARKOUR_BONES`) from the joint positions
  alone, so a twist of any body frame about its bone changes nothing;
* :func:`limb_hinge_axes`: the knee / elbow hinge axes with a confidence, built from joint positions only (the
  pelvis and trunk frames come from the hips, the shoulders and the spine), for a weak swivel prior. It says nothing
  about the foot's yaw or tilt.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from emr.human.body import HumanMotion
from emr.human.parc import PARC_HAND_RADIUS, PARC_LIMBS

_PARENT = {"left_leg": "pelvis", "right_leg": "pelvis", "left_arm": "torso", "right_arm": "torso"}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _frame(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Rotations ``[..., 3, 3]`` with columns ``a``, ``n`` (orthogonalised against ``a``), ``a x n``."""
    a = _unit(a)
    n = _unit(n - np.sum(n * a, axis=-1, keepdims=True) * a)
    return np.stack([a, n, np.cross(a, n)], axis=-1)


# The twelve bones of :func:`bone_directions`: (name, proximal body, distal body) of the PARC humanoid
PARKOUR_BONES: tuple[tuple[str, str, str], ...] = (
    ("left_thigh", "left_thigh", "left_shin"),
    ("right_thigh", "right_thigh", "right_shin"),
    ("left_shin", "left_shin", "left_foot"),
    ("right_shin", "right_shin", "right_foot"),
    ("left_upper_arm", "left_upper_arm", "left_lower_arm"),
    ("right_upper_arm", "right_upper_arm", "right_lower_arm"),
    ("left_forearm", "left_lower_arm", "left_hand"),
    ("right_forearm", "right_lower_arm", "right_hand"),
    ("spine", "pelvis", "torso"),
    ("neck", "torso", "head"),
    ("left_clavicle", "torso", "left_upper_arm"),
    ("right_clavicle", "torso", "right_upper_arm"),
)
PARKOUR_BONE_NAMES: tuple[str, ...] = tuple(b[0] for b in PARKOUR_BONES)
# the limbs of :func:`limb_hinge_axes`, in its output order
PARKOUR_LIMBS: tuple[str, ...] = ("left_leg", "right_leg", "left_arm", "right_arm")


def bone_directions(motion: HumanMotion, bones: tuple[tuple[str, str, str], ...] = PARKOUR_BONES) -> np.ndarray:
    """``[T, B, 3]`` unit direction of each bone (proximal joint to distal joint, world frame; default the twelve
    :data:`PARKOUR_BONES`: thighs, shins, upper arms, forearms, spine, neck, clavicles).

    Only joint positions are read, so the result does not depend on the scale of the skeleton or on any body
    rotation: turning a limb frame about its bone (the twist of the hhtools clips) leaves it unchanged. A bone of
    zero length gives a zero vector."""
    p = motion.positions
    a, b = motion.indices([x[1] for x in bones]), motion.indices([x[2] for x in bones])
    d = p[:, b] - p[:, a]
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return np.where(n > 1e-9, d / np.maximum(n, 1e-9), 0.0)


def position_frames(motion: HumanMotion) -> tuple[np.ndarray, np.ndarray]:
    """Pelvis and trunk frames ``[T, 3, 3]`` (columns forward, left, up) from joint positions only: left from the
    hips (pelvis) / the shoulders (trunk), up from the spine (pelvis to torso) / the neck (torso to head)."""
    p = motion.positions

    def build(left_j: str, right_j: str, lo: str, hi: str) -> np.ndarray:
        il, ir, a, b = motion.indices((left_j, right_j, lo, hi))
        up = _unit(p[:, b] - p[:, a])
        left = p[:, il] - p[:, ir]
        left = _unit(left - np.sum(left * up, axis=-1, keepdims=True) * up)
        return np.stack([np.cross(left, up), left, up], axis=-1)

    return (
        build("left_thigh", "right_thigh", "pelvis", "torso"),
        build("left_upper_arm", "right_upper_arm", "torso", "head"),
    )


def limb_hinge_axes(
    motion: HumanMotion,
    blend_deg: float = 30.0,
    sigma_s: float = 0.15,
    prior_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Knee and elbow hinge axes ``[T, 4, 3]`` (world, unit; :data:`PARKOUR_LIMBS` order) and their confidence
    ``[T, 4]`` in ``[0, 1]``, from joint positions only.

    The axis of a limb is the normal of the plane of its two bones (thigh x shin, upper arm x forearm; the side is
    fixed by the joint: a knee bends the shin backward, an elbow the forearm forward). It is observed where the joint
    is bent; the confidence is ``clip(sin(bend) / sin(blend_deg), 0, 1) ** 2``. The observations are smoothed over
    ``sigma_s`` seconds in the frame of the pelvis (legs) or the trunk (arms), both built from positions
    (:func:`position_frames`), with a weak prior (``prior_weight``): the pelvis' left axis for the knees and
    ``bone x forward`` for the elbows, which takes over only where the limb stays straight.

    Use: a weak swivel prior on the robot's knee / elbow plane, weighted by the confidence. The axis carries no
    information about the foot or the hand (their yaw and tilt are not in the data) and must not be used for them."""
    from scipy.ndimage import gaussian_filter1d

    pelvis, trunk = position_frames(motion)
    p = motion.positions
    axes, conf = [], []
    for limb in PARKOUR_LIMBS:
        (a, b, w), _, hinge0 = PARC_LIMBS[limb]
        ia, ib, iw = motion.indices((a, b, w))
        rp = pelvis if limb.endswith("_leg") else trunk
        u, v = _unit(p[:, ib] - p[:, ia]), _unit(p[:, iw] - p[:, ib])
        plane = np.cross(u, v)
        wgt = np.clip(np.linalg.norm(plane, axis=-1) / np.sin(np.radians(blend_deg)), 0.0, 1.0) ** 2
        obs = np.einsum("tji,tj->ti", rp, _unit(plane))
        if limb.endswith("_leg"):
            prior = np.broadcast_to(np.asarray(hinge0, dtype=np.float64), obs.shape)
        else:
            u_loc = np.einsum("tji,tj->ti", rp, u)
            prior = np.cross(u_loc, np.array([1.0, 0.0, 0.0]))
            weak = np.linalg.norm(prior, axis=-1, keepdims=True) < 0.2
            prior = np.where(weak, np.asarray(hinge0, dtype=np.float64), _unit(prior))
        acc = wgt[:, None] * obs + prior_weight * prior
        if sigma_s > 0:
            acc = gaussian_filter1d(acc, sigma_s * motion.fps, axis=0, mode="nearest")
            wgt = gaussian_filter1d(wgt, sigma_s * motion.fps, axis=0, mode="nearest")
        axes.append(_unit(np.einsum("tij,tj->ti", rp, acc)))
        conf.append(np.clip(wgt, 0.0, 1.0))
    return np.stack(axes, axis=1), np.stack(conf, axis=1)


def limb_hinge(
    motion: HumanMotion,
    limb: str,
    blend_deg: float = 30.0,
    sigma_s: float = 0.15,
    prior_weight: float = 0.05,
) -> np.ndarray:
    """``[T, 3]`` world hinge axis of a limb's knee / elbow (unit; see the module docstring).

    Legacy (first solver): it smooths in the pelvis / torso frames of the data. :func:`limb_hinge_axes` is the
    position-only version for the redesigned solver."""
    from scipy.ndimage import gaussian_filter1d

    (a, b, w), _, hinge0 = PARC_LIMBS[limb]
    ia, ib, iw = motion.indices((a, b, w))
    ip = motion.index(_PARENT[limb])
    p, rp = motion.positions, motion.rotations[:, ip]
    u, v = _unit(p[:, ib] - p[:, ia]), _unit(p[:, iw] - p[:, ib])
    plane = np.cross(u, v)
    wgt = np.clip(np.linalg.norm(plane, axis=-1) / np.sin(np.radians(blend_deg)), 0.0, 1.0) ** 2
    obs = np.einsum("tji,tj->ti", rp, _unit(plane))  # in the parent's frame
    if limb.endswith("_leg"):
        prior = np.broadcast_to(np.asarray(hinge0), obs.shape)
    else:
        u_loc = np.einsum("tji,tj->ti", rp, u)
        prior = np.cross(u_loc, np.array([1.0, 0.0, 0.0]))
        weak = np.linalg.norm(prior, axis=-1, keepdims=True) < 0.2
        prior = np.where(weak, np.asarray(hinge0), _unit(prior))
    acc = wgt[:, None] * obs + prior_weight * prior
    if sigma_s > 0:
        acc = gaussian_filter1d(acc, sigma_s * motion.fps, axis=0, mode="nearest")
    return _unit(np.einsum("tij,tj->ti", rp, acc))


def terrain_normals(terrain: Any, xy: np.ndarray, step: float = 0.1, max_slope: float = 1.0) -> np.ndarray:
    """``[N, 3]`` unit terrain normals at ``xy [N, 2]`` from central differences over ``step`` (m); where the slope
    exceeds ``max_slope`` (a step edge rather than a surface to stand on) the normal is +z.

    Legacy (first solver): the finite difference blends two faces near an edge and the switch to +z is abrupt. A new
    objective takes normals from fitted terrain patches instead."""
    xy = np.asarray(xy, dtype=np.float64)
    e = np.array([[step, 0.0], [0.0, step]])
    gx = (terrain.height(xy + e[0]) - terrain.height(xy - e[0])) / (2 * step)
    gy = (terrain.height(xy + e[1]) - terrain.height(xy - e[1])) / (2 * step)
    n = _unit(np.stack([-gx, -gy, np.ones_like(gx)], axis=-1))
    steep = np.hypot(gx, gy) > max_slope
    n[steep] = (0.0, 0.0, 1.0)
    return n


def _flatten(
    neutral: np.ndarray,
    point: np.ndarray,
    clearance: np.ndarray,
    normal: np.ndarray,
    pointing: np.ndarray,
    flat_height: float,
) -> np.ndarray:
    """``neutral [T, 3, 3]`` turned flat onto the terrain as ``clearance [T]`` (of the sole / palm) drops to
    ``flat_height``: the body's rest ``pointing`` axis (toes, fingers) along the terrain, its rest +z along the terrain
    ``normal [T, 3]`` (sole and palm face down at the T-pose)."""
    from scipy.spatial.transform import Rotation

    # the toes / fingers of the flat pose: the projection of the rest pointing axis plus the rest +z (top of the
    # foot, back of the hand) of the neutral pose, which lies along the terrain whether the shin / forearm stands up
    # (a hand pushing down on a box points its neutral fingers into it) or leans
    fwd = np.einsum("tij,j->ti", neutral, np.asarray(pointing) + np.array([0.0, 0.0, 1.0]))
    fwd_t = fwd - np.sum(fwd * normal, axis=-1, keepdims=True) * normal
    ok = np.linalg.norm(fwd_t, axis=-1) > 0.3
    rest = _frame(np.asarray(pointing, dtype=np.float64)[None], np.array([[0.0, 0.0, 1.0]]))[0]
    flat = _frame(_unit(fwd_t), normal) @ rest.T
    alpha = np.where(ok, np.clip(2.0 - clearance / flat_height, 0.0, 1.0), 0.0)
    delta = Rotation.from_matrix(np.einsum("tji,tjk->tik", neutral, flat)).as_rotvec()
    return neutral @ Rotation.from_rotvec(delta * alpha[:, None]).as_matrix()


def bone_limb_frames(
    motion: HumanMotion,
    terrain: Any | None = None,
    ankle_height: float = 0.12,
    *,
    blend_deg: float = 30.0,
    sigma_s: float = 0.15,
    prior_weight: float = 0.05,
    flat_feet: bool = True,
    flat_hands: bool = True,
    flat_height: float = 0.06,
    flat_height_hands: float = 0.10,
) -> HumanMotion:
    """``motion`` with the rotations of the limb bodies rebuilt from the bones (module docstring). ``terrain`` (a
    :class:`~emr.geometry.terrain.Heightfield`; None: the plane ``z = motion.floor_z``) and
    the subject's stance ``ankle_height`` above the sole place the flat feet; the palm is
    :data:`~emr.human.parc.PARC_HAND_RADIUS` below the wrist.

    Legacy: kept unchanged for the first parkour solver (``engine.py``) and its tests. The ``flat_feet`` /
    ``flat_hands`` frames are retired for the redesigned solver (they snap, see the module docstring), which uses
    :func:`bone_directions` and :func:`limb_hinge_axes` and no foot or hand orientation from the data."""
    rot = np.array(motion.rotations, copy=True)
    p = motion.positions
    for limb, ((a, b, w), bone, hinge0) in PARC_LIMBS.items():
        ia, ib, iw = motion.indices((a, b, w))
        h = limb_hinge(motion, limb, blend_deg, sigma_s, prior_weight)
        rest = _frame(np.asarray(bone)[None], np.asarray(hinge0)[None])[0]
        upper = _frame(_unit(p[:, ib] - p[:, ia]), h) @ rest.T
        lower = _frame(_unit(p[:, iw] - p[:, ib]), h) @ rest.T
        rot[:, ia], rot[:, ib], rot[:, iw] = upper, lower, lower
        leg = limb.endswith("_leg")
        if not (flat_feet if leg else flat_hands):
            continue
        end = p[:, iw]
        if terrain is not None:
            phi = terrain.sdf(end)[0]
            normal = terrain_normals(terrain, end[:, :2])
        else:
            phi = end[:, 2] - motion.floor_z
            normal = np.broadcast_to(np.array([0.0, 0.0, 1.0]), end.shape).copy()
        clearance = phi - (ankle_height if leg else PARC_HAND_RADIUS)
        pointing = np.array([1.0, 0.0, 0.0]) if leg else np.asarray(bone, dtype=np.float64)
        rot[:, iw] = _flatten(lower, end, clearance, normal, pointing, flat_height if leg else flat_height_hands)
    return replace(motion, rotations=rot)


__all__ = [
    "PARKOUR_BONES",
    "PARKOUR_BONE_NAMES",
    "PARKOUR_LIMBS",
    "bone_directions",
    "bone_limb_frames",
    "limb_hinge",
    "limb_hinge_axes",
    "position_frames",
    "terrain_normals",
]
