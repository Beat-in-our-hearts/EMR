"""Human contacts with the terrain and the target lock that keeps them.

PARC MS clips carry ``body_contacts`` columns, but the parkour mocap release leaves them at zero, so the contacts
come from the geometry: an effector (:class:`~emr.tasks.parkour.config.EffectorSpec`) is in
contact while its contact geometry is within ``height_tol`` of the terrain (signed distance,
:meth:`~emr.geometry.terrain.Heightfield.sdf`) and slower than its ``speed``:

* a foot: the four bottom corners of the PARC foot box, ``ankle_height`` below the ankle in the foot frame (a corner
  close and slow is enough: heel strike and toe-off count). ``ankle_height`` is the subject's ankle height above the
  sole, measured per clip on flat-floor stance frames (:func:`stance_ankle_height`): the parkour mocap's ankle sits
  about 12 cm above the terrain in stance, not the 5 cm of PARC's foot box;
* a hand or another body: its contact point and radius (:data:`~emr.human.parc.
  PARC_CONTACT_OFFSETS`, :data:`~emr.human.parc.PARC_CONTACT_RADII`).

Labels are cleaned (gaps of up to ``fill_gaps`` frames filled, contacts shorter than ``min_frames`` dropped).
:func:`lock_contact_targets` then holds each contact's target position at the contact's mean position in 3D (the
locomotion stance lock, which holds the horizontal position on a flat floor, extended to terrain), faded in and out
with quintic smoothsteps so the target stays continuous in position and velocity.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emr.human.body import HumanMotion
from emr.human.parc import PARC_CONTACT_OFFSETS, PARC_CONTACT_RADII, PARC_FOOT_BOX


def point_speed(x: np.ndarray, fps: float) -> np.ndarray:
    """Central-difference speed ``[T, ...]`` (m/s) of points ``[T, ..., 3]`` (one-sided at the ends)."""
    x = np.asarray(x, dtype=np.float64)
    v = np.zeros(x.shape[:-1])
    if len(x) > 1:
        d = np.linalg.norm(np.diff(x, axis=0), axis=-1) * fps
        v[1:-1] = 0.5 * (d[1:] + d[:-1])
        v[0], v[-1] = d[0], d[-1]
    return v


def sole_corners(motion: HumanMotion, side: str, ankle_height: float) -> np.ndarray:
    """``[T, 4, 3]`` the bottom corners of a PARC foot box ``ankle_height`` below the ankle (heel / toe, both
    sides), in the world."""
    (cx, cy, _), (hx, hy, _) = PARC_FOOT_BOX
    local = np.array([[cx + sx * hx, cy + sy * hy, -ankle_height] for sx in (-1, 1) for sy in (-1, 1)])
    j = motion.index(f"{side}_foot")
    return motion.positions[:, j, None, :] + np.einsum("tab,kb->tka", motion.rotations[:, j], local)


def body_contact_point(motion: HumanMotion, body: str) -> np.ndarray:
    """``[T, 3]`` a PARC body's contact point (its geom center)."""
    j = motion.index(body)
    return motion.positions[:, j] + motion.rotations[:, j] @ np.asarray(PARC_CONTACT_OFFSETS[body])


def stance_ankle_height(
    motion: HumanMotion, terrain: Any, default: float = 0.12, speed: float = 0.3, percentile: float = 10.0
) -> float:
    """The subject's ankle height above its sole: the ``percentile`` of the ankle's height above the floor over the
    frames where a foot is slower than ``speed`` and the terrain within 15 cm around it is flat floor (``default``
    when no such frame exists, e.g. a clip spent on an obstacle)."""
    from emr.geometry.terrain import Heightfield

    hf = terrain if terrain is not None else Heightfield.flat()
    floor = hf.floor_level()
    vals = []
    ring = 0.15 * np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    for side in ("left", "right"):
        p = motion.positions[:, motion.index(f"{side}_foot")]
        slow = point_speed(p, motion.fps) < speed
        around = hf.height(p[:, None, :2] + np.concatenate([np.zeros((1, 2)), ring])[None])
        flat = np.abs(around - floor).max(axis=1) < 0.01
        vals.append(p[slow & flat, 2] - floor)
    v = np.concatenate(vals)
    return float(np.percentile(v, percentile)) if len(v) >= 10 else float(default)


def clean_labels(labels: np.ndarray, min_frames: int = 2, fill_gaps: int = 2) -> np.ndarray:
    """Boolean labels ``[T, ...]`` with gaps of at most ``fill_gaps`` frames inside contacts filled and contacts
    shorter than ``min_frames`` dropped (per column)."""
    out = np.asarray(labels, dtype=bool).copy()
    flat = out.reshape(len(out), -1)
    for c in range(flat.shape[1]):
        x = flat[:, c]
        idx = np.flatnonzero(x)
        if fill_gaps > 0 and len(idx) > 1:
            for a, b in zip(idx[:-1], idx[1:], strict=True):
                if 1 < b - a <= fill_gaps + 1:
                    x[a:b] = True
        if min_frames > 1:
            for a, b in intervals(x):
                if b - a < min_frames:
                    x[a:b] = False
    return out


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` runs of True in a boolean vector."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(d[::2].tolist(), d[1::2].tolist(), strict=True))


def effector_contacts(
    motion: HumanMotion, terrain: Any, effectors: Sequence[Any], spec: Any, ankle_height: float
) -> tuple[np.ndarray, np.ndarray]:
    """Contact labels ``[T, E]`` of the effectors (cleaned) and each effector's distance to the terrain ``[T, E]``
    (m; its closest contact point's signed distance minus the geom radius)."""
    from emr.geometry.terrain import Heightfield

    hf = terrain if terrain is not None else Heightfield.flat()
    lab = np.zeros((motion.num_frames, len(effectors)), dtype=bool)
    dist = np.zeros((motion.num_frames, len(effectors)))
    for e, eff in enumerate(effectors):
        if eff.kind == "foot":
            side = eff.human.split("_")[0]
            pts = sole_corners(motion, side, ankle_height)  # [T, 4, 3]
            phi = hf.sdf(pts, window=2)[0]
            spd = point_speed(pts, motion.fps)
            lab[:, e] = ((phi < spec.height_tol) & (spd < eff.speed)).any(axis=1)
            dist[:, e] = phi.min(axis=1)
        else:
            p = body_contact_point(motion, eff.human)
            phi = hf.sdf(p, window=2)[0] - PARC_CONTACT_RADII[eff.human]
            lab[:, e] = (phi < spec.height_tol) & (point_speed(p, motion.fps) < eff.speed)
            dist[:, e] = phi
    return clean_labels(lab, spec.min_frames, spec.fill_gaps), dist


def _smoothstep5(x: np.ndarray) -> np.ndarray:
    return x**3 * (10 - 15 * x + 6 * x**2)


def lock_contact_targets(
    positions: np.ndarray, contact: np.ndarray, lock_frames: int, settle: int, min_frames: int = 1
) -> np.ndarray:
    """``positions [T, 3]`` of one target held at the mean position of each contact of ``contact [T]``: the anchor's
    offset from the target is faded in over the ``lock_frames`` frames before a contact and out over those after it;
    over the first and last ``settle`` frames of a contact the target still follows its own motion since touch-down
    / up to lift-off, faded out / in (velocity runs smoothly to 0 and back). The locomotion stance lock
    (:meth:`~emr.tasks.locomotion.engine.LocomotionRetargeter.lock_stance_targets`) in 3D."""
    x = np.asarray(positions, dtype=np.float64)
    t_len, k, m = len(x), int(lock_frames), int(settle)
    off = np.zeros_like(x)
    r_k = _smoothstep5(np.arange(1, k + 1) / (k + 1))
    r_m = _smoothstep5(np.arange(1, m + 1) / (m + 1))
    for a, b in intervals(contact):
        if b - a < min_frames:
            continue
        anchor = x[a:b].mean(axis=0)
        s0, e = max(a - k, 0), min(b + k, t_len)
        n = min(m, b - a)
        off[s0:a] += r_k[k - (a - s0) :, None] * (anchor - x[a])
        off[b:e] += r_k[::-1][: e - b, None] * (anchor - x[b - 1])
        fin, fout = np.zeros(b - a), np.zeros(b - a)
        fin[:n], fout[b - a - n :] = 1.0 - r_m[:n], 1.0 - r_m[:n][::-1]
        off[a:b] += (anchor - x[a:b]) + fin[:, None] * (x[a:b] - x[a]) + fout[:, None] * (x[a:b] - x[b - 1])
    return x + off


__all__ = [
    "body_contact_point",
    "clean_labels",
    "effector_contacts",
    "intervals",
    "lock_contact_targets",
    "point_speed",
    "sole_corners",
    "stance_ankle_height",
]
