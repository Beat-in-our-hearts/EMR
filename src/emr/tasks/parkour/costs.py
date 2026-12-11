"""Objective and hard rows of the parkour SQP (stage 2; JAX, traceable, fixed shapes).

The levelled objective of a frame, ``0.5 |r(q)|^2 + E_mesh(q)`` (:func:`residuals`, weights of
:class:`~.config.WeightSpec`):

1. contact rows of the four effectors on their anchors (:func:`~.anchors.contact_targets`), each weighted by its
   smooth C2 contact envelope (V6: no weight jumps at touch-down or lift-off): the sole's / palm's contact points
   at their heights above the patch plane (``n . (p_k - y) = margin + corner_height_k``: flat, or the feasible sole of
   an ankle that cannot roll it flat), the face turned to its bearing normal (``sole_normal``), the anchor in the
   plane (``t_j . (p - y) = 0``; a foot's link origin, a hand's palm centre; with an optional barrier beyond a free
   radius, :mod:`.traj_opt`) and the heading (the anchor's in the approach, latched at touch-down);
2. the interaction mesh (:func:`~.interaction_mesh.interaction_mesh_gn`);
3. the pelvis' and torso's orientation (geodesic), the twelve bone directions and the root path;
4. neutral ankles and wrists in the air, a weak rest pose (with the trunk rows: weighted per frame, off in the
   projection of stage 3), the motion between frames (:func:`motion_step`: the step and its change from the last
   frame's, against those of a reference trajectory; a fixed pose in stage 2, the smoothed trajectory in the
   projection of stage 3) and, in the projection, the distance to the smoothed pose.

The hard rows, as values ``c_i(q) >= 0`` (:func:`hard_values`) and their linearisation (:func:`hard_rows`):

* terrain against the robot: the envelope points of every link closest to the terrain, at the frame and at the
  poses between it and the previous frame (exact signed distance to the heightfield mesh), and the inscribed
  spheres along the capsule axes;
* robot against the terrain: terrain edge and corner points out of every link's hull planes;
* capsule self-collision.

Joint limits and the per-frame joint velocity limits are a box on the step (:mod:`.solver`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from frax.utils.spatial_utils import point_jacobians

from emr.geometry.terrain import clearance_key, terrain_sdf
from emr.tasks.parkour.interaction_mesh import BONE_VERTEX_PAIRS, interaction_mesh_gn


class Statics(NamedTuple):
    """Fixed arrays of a robot for the rows (numpy; built by :func:`~.solver.build_statics`)."""

    kp_joint: np.ndarray  # [21]
    kp_off: np.ndarray  # [21, 3]
    eff_joint: np.ndarray  # [4]
    eff_corners: np.ndarray  # [4, 4, 3] of each effector's first face (the frames carry the face in use)
    eff_is_foot: np.ndarray  # [4]
    eff_posture: np.ndarray  # [nu, 4] share of each actuated joint in each effector's posture prior
    pelvis_joint: int
    torso_joint: int
    env_joint: np.ndarray  # [P]
    env_pts: np.ndarray  # [P, 3]
    env_idx: np.ndarray  # [L, Pmax] indices into the envelope (padded with 0)
    env_valid: np.ndarray  # [L, Pmax]
    env_keep: np.ndarray  # [R] flat indices into [L, kmax] of the rows kept at the frame
    sub_keep: np.ndarray  # [R2] flat indices into [L, kmax] of the rows kept at each in-between pose
    kmax: int
    hull_joint: np.ndarray  # [L]
    hull_n: np.ndarray  # [L, m, 3]
    hull_d: np.ndarray  # [L, m]
    cap_joint: np.ndarray  # [S]
    cap_pts: np.ndarray  # [S, 3]
    cap_r: np.ndarray  # [S]
    q_rest: np.ndarray  # [nu]
    acc_scale: np.ndarray  # [nu] per-joint scale of the motion rows' second difference
    nq_fb: int
    nv_fb: int


def so3_log(r: Any) -> Any:
    """Rotation vector ``[3]`` of a rotation matrix (smooth at the identity)."""
    w = jnp.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = 0.5 * jnp.sqrt(jnp.sum(w * w) + 1e-18)
    c = jnp.clip(0.5 * (r[0, 0] + r[1, 1] + r[2, 2] - 1.0), -1.0, 1.0)
    ang = jnp.arctan2(s, c)
    k = jnp.where(s > 1e-6, ang / (2.0 * jnp.maximum(s, 1e-6)), 0.5 + ang * ang / 12.0)
    return k * w


def quat_slerp(q0: Any, q1: Any, s: Any) -> Any:
    """Unit quaternion (wxyz) at share ``s`` of the short arc from ``q0`` to ``q1``."""
    d = jnp.sum(q0 * q1)
    q1 = jnp.where(d < 0, -q1, q1)
    d = jnp.clip(jnp.abs(d), 0.0, 1.0)
    th = jnp.arccos(d)
    sn = jnp.sin(th)
    lin = sn < 1e-6
    a = jnp.where(lin, 1.0 - s, jnp.sin((1.0 - s) * th) / jnp.maximum(sn, 1e-6))
    b = jnp.where(lin, s, jnp.sin(s * th) / jnp.maximum(sn, 1e-6))
    q = a * q0 + b * q1
    return q / jnp.linalg.norm(q)


def interpolate_q(q0: Any, q1: Any, s: Any) -> Any:
    """The configuration at share ``s`` between two frames: root position and joints linear, root rotation on the
    short arc (the evaluation's in-between poses)."""
    lin = lambda a, b: (1 - s) * a + s * b  # noqa: E731
    return jnp.concatenate([lin(q0[:3], q1[:3]), quat_slerp(q0[3:7], q1[3:7], s), lin(q0[7:], q1[7:])])


def quat_matrix(q: Any) -> Any:
    """Rotation matrix of a unit quaternion (wxyz)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


ROOT_SCALE = 5.0  # a metre of root translation counts as this many radians in the motion rows


def motion_step(q: Any, q_prev: Any, nq_fb: int) -> Any:
    """``[nv]`` the step from the pose ``q_prev`` to ``q`` in the tangent space: root translation (world, times
    :data:`ROOT_SCALE`), root rotation in ``q_prev``'s frame and joints (a frame's turn stays well below a half turn,
    flips included)."""
    rot = so3_log(quat_matrix(q_prev[3:7]).T @ quat_matrix(q[3:7]))
    return jnp.concatenate([ROOT_SCALE * (q[:3] - q_prev[:3]), rot, q[nq_fb:] - q_prev[nq_fb:]])


def world_points(tfs: Any, joints: Any, pts: Any) -> Any:
    t = tfs[joints]
    return t[:, :3, 3] + jnp.einsum("pab,pb->pa", t[:, :3, :3], pts)


def residuals(robot: Any, st: Statics, w: Any, margin: float, q: Any, fr: dict[str, Any], lat: Any) -> tuple[Any, Any]:
    """The weighted residual vector of the objective at ``q`` and the body vertices ``[21, 3]``. ``fr``: the frame's
    targets, ``lat``: the latched headings ``(dir [4, 3], on [4])``, ``w``: the weights (a dict of scalars)."""
    tfs = robot.joint_to_world_transforms(q)
    body = world_points(tfs, st.kp_joint, st.kp_off)
    out = []
    # 1. contact rows, each weighted by its smooth contact envelope (:func:`~.anchors.contact_targets`): a weight
    # that rises over the approach and falls over the release along C2 curves, so no row jumps between two frames
    te = tfs[st.eff_joint]
    rot, org = te[:, :3, :3], te[:, :3, 3]
    corners = org[:, None, :] + jnp.einsum("eab,ekb->eka", rot, fr["eff_corners"])
    center = org + jnp.einsum("eab,eb->ea", rot, fr["eff_center"])
    n, y, sc = fr["normal"], fr["point"], fr["scale"]
    env_n, env_t, env_f = fr["env_n"], fr["env_t"], fr["env_f"]
    foot = jnp.asarray(st.eff_is_foot)
    # the corners at their heights above the patch plane (the anchor's feasible sole, plus the approach height):
    # from the approach's weak weight to the contact's along the fourth power of the envelope
    w_c = jnp.where(foot, w["contact_normal"], w["hand_normal"])
    w_n = (w["approach"] * env_n + (w_c - w["approach"]) * env_n**4) * sc
    dn = jnp.einsum("eka,ea->ek", corners - y[:, None, :], n) - margin - fr["corner_height"]
    out.append((jnp.sqrt(w_n)[:, None] * fr["mask"] * dn).reshape(-1))
    # the face turned to its bearing normal (the anchor's sole normal: the patch's, or turned towards the leg where
    # the ankle cannot roll the sole flat): the angle between the effector's normal and the inward one, along its
    # rotation axis (the corner rows alone have a second minimum with the back of the hand on the patch); it rises
    # over the first half of the approach, so the effector comes down face first and does not turn on the patch
    a_w = jnp.einsum("eab,eb->ea", rot, fr["eff_normal"])
    n_s = fr["sole_normal"]
    cr = jnp.cross(a_w, -n_s)
    sn = jnp.sqrt(jnp.sum(cr * cr, -1) + 1e-12)
    ang = jnp.arctan2(sn, jnp.sum(a_w * -n_s, -1))
    w_f = jnp.where(foot, w["facing"], w.get("hand_facing", w["facing"])) * env_f * sc * fr["flat"]
    out.append(((jnp.sqrt(w_f) * ang / sn)[:, None] * cr).reshape(-1))
    # the anchor in the plane (a foot's link origin, a hand's face centre), and (optional) a one-sided barrier
    # beyond anchor_free (hand_anchor_free for a hand, when given) of it: inside that radius the anchor is a prior
    ref = center
    t1 = fr["heading"]
    t2 = jnp.cross(n, t1)
    d = ref - y
    dt = jnp.stack([jnp.sum(d * t1, -1), jnp.sum(d * t2, -1)], -1)
    w_t = jnp.where(foot, w["contact_tangent"], w["hand_tangent"]) * env_t * sc
    out.append((jnp.sqrt(w_t)[:, None] * dt).reshape(-1))
    if w.get("anchor_barrier", 0.0) > 0.0:
        free = jnp.where(foot, w["anchor_free"], w.get("hand_anchor_free", w["anchor_free"]))
        far = jnp.maximum(jnp.sqrt(jnp.sum(dt * dt, -1) + 1e-12) - free, 0.0)
        out.append(jnp.sqrt(w["anchor_barrier"] * env_t * sc) * far)
    # the heading: the anchor's over the approach, rising with the anchor's envelope; in the contact the heading the
    # effector touched down with (latched within yaw_latch of the anchor's), so the rows do not jump at touch-down
    lat_dir, lat_on = lat
    held = lat_on & fr["on"]
    tdir = jnp.where(held[:, None], lat_dir, t1)
    tlat = jnp.cross(n, tdir)
    f_w = jnp.einsum("eab,eb->ea", rot, fr["eff_forward"])
    # (env_y: as the tangent envelope, but 0 while the human's limb is upside down: a foot over the head in a flip
    # is not turned to the anchor's heading before it comes down)
    w_y = w["heading_prior"] * env_f + (w["contact_yaw"] - w["heading_prior"]) * fr["env_y"]
    w_y = jnp.maximum(w_y, 0.0) * jnp.where(foot, 1.0, 0.3) * sc
    out.append(
        # a contact the body hangs from (flat 0) keeps no heading
        (
            jnp.sqrt(w_y)[:, None]
            * fr["flat"][:, None]
            * jnp.stack([jnp.sum(f_w * tdir, -1) - 1.0, jnp.sum(f_w * tlat, -1)], -1)
        ).reshape(-1)
    )
    # a foot in the air: its sole's corners above the terrain on its way ahead (one-sided)
    low = jnp.maximum(fr["swing_floor"][:, None] - corners[:2, :, 2], 0.0)
    out.append((jnp.sqrt(w["swing_clear"] * fr["swing_w"])[:, None] * low).reshape(-1))
    # 3. trunk orientation, bone directions, root path
    tw = fr["trunk_w"]
    out.append(jnp.sqrt(w["pelvis_rot"] * tw) * so3_log(fr["pelvis_rot"].T @ tfs[st.pelvis_joint, :3, :3]))
    out.append(jnp.sqrt(w["torso_rot"] * tw) * so3_log(fr["torso_rot"].T @ tfs[st.torso_joint, :3, :3]))
    bone = body[BONE_VERTEX_PAIRS[:, 1]] - body[BONE_VERTEX_PAIRS[:, 0]]
    bone = bone / jnp.sqrt(jnp.sum(bone * bone, -1, keepdims=True) + 1e-12)
    out.append((jnp.sqrt(w["bone"] * fr["bone_w"])[:, None] * (bone - fr["bone_dir"])).reshape(-1))
    out.append(jnp.sqrt(fr["root_w"]) * (body[0] - fr["root"]))
    # 4. posture, rest pose, the motion between frames, distance to a given pose
    qa = q[st.nq_fb :]
    air = jnp.asarray(st.eff_posture) @ (1.0 - fr["act"])
    pw = fr["post_w"]
    out.append(jnp.sqrt(w["posture"] * air * pw) * (qa - st.q_rest))
    out.append(jnp.sqrt(w["posture_all"] * pw) * (qa - st.q_rest))
    # the motion between frames: the step from the last frame and its change from the last frame's step (an
    # acceleration: smooth fast motion costs nothing, a joint that goes back and forth does), each against the same
    # of a reference trajectory (q_tgt, q_tgt1, q_tgt2: the reference at this frame and the two before). Stage 2's
    # reference is one fixed pose, so the rows are the joint step (a damper) and the acceleration; in the projection
    # of stage 3 it is the smoothed trajectory, so only the projection's correction of it moves, and that is kept
    # smooth (no active-set chatter of the contact and terrain rows). The root counts with couple_root in the step
    # rows and with acc_root in the acceleration rows.
    v0 = motion_step(q, fr["q_prev"], st.nq_fb) - motion_step(fr["q_tgt"], fr["q_tgt1"], st.nq_fb)
    v1 = (  # (a frame given without the pose before the previous one: the last step is taken as the reference's)
        motion_step(fr["q_prev"], fr["q_prev2"], st.nq_fb) - motion_step(fr["q_tgt1"], fr["q_tgt2"], st.nq_fb)
        if "q_prev2" in fr
        else jnp.zeros_like(v0)
    )
    vel_s = jnp.concatenate([jnp.full(st.nv_fb, jnp.sqrt(fr["couple_root"])), jnp.ones_like(qa)])
    out.append(jnp.sqrt(w["velocity"] * fr["vel_w"]) * vel_s * v0)
    acc_s = jnp.concatenate([jnp.full(st.nv_fb, jnp.sqrt(fr["acc_root"])), jnp.sqrt(jnp.asarray(st.acc_scale))])
    out.append(jnp.sqrt(fr["acc_w"]) * acc_s * (v0 - v1))
    qt = fr["q_tgt"]
    rq = robot.joint_to_world_transforms(qt)[st.pelvis_joint, :3, :3]
    pr = jnp.sqrt(fr["prox_w"] * fr["prox_root"])  # (the root held more firmly than the joints: prox_root)
    out.append(pr * (q[:3] - qt[:3]))
    out.append(pr * 0.3 * so3_log(rq.T @ tfs[st.pelvis_joint, :3, :3]))
    out.append(jnp.sqrt(fr["prox_w"]) * 0.3 * (qa - qt[st.nq_fb :]))
    return jnp.concatenate(out), body


def objective(robot: Any, st: Statics, w: Any, margin: float, q: Any, fr: dict[str, Any], lat: Any) -> Any:
    r, body = residuals(robot, st, w, margin, q, fr, lat)
    mesh = w["mesh"] * (jnp.sum(body * (fr["A"] @ body + 2.0 * fr["C"])) + fr["K"])
    return 0.5 * jnp.sum(r * r) + mesh


def gauss_newton(
    robot: Any, st: Statics, w: Any, margin: float, q: Any, fr: dict[str, Any], lat: Any
) -> tuple[Any, Any]:
    """``(H [nv, nv], g [nv])`` of the objective at ``q`` in the step ``v`` (``q + v`` on the manifold)."""
    nv = robot.nv

    def at(v: Any) -> tuple[Any, Any]:
        return residuals(robot, st, w, margin, robot.integrate(q, v, 1.0), fr, lat)

    zero = jnp.zeros(nv)
    (r, body) = at(zero)
    j_r, j_b = jax.jacfwd(at)(zero)
    h_m, g_m, _ = interaction_mesh_gn(body, j_b, fr["A"], fr["C"], w["mesh"])
    return j_r.T @ j_r + h_m, j_r.T @ r + g_m


def closest_points(
    st: Statics, pw: Any, heights: Any, meta: Any, n_near: int, keep: np.ndarray
) -> tuple[Any, Any, Any, Any]:
    """The envelope points closest to the terrain per link: indices ``[R]`` (``keep``: the kept slots of ``[L,
    kmax]``), their signed distances, gradients and whether they are among the ``n_near`` points near the terrain.

    All points are ranked by a cheap bound (:func:`~emr.geometry.terrain.clearance_key`);
    the ``n_near`` lowest get the signed distance with a window of one cell (exact within a cell of the surface,
    larger beyond), and each link keeps its closest of those. Points farther than a cell read too far, which only
    weakens a row that does not bind; the merit is evaluated again at every trial pose."""
    key = clearance_key(jnp, pw, heights, meta, 1)
    _, near = jax.lax.top_k(-key, n_near)
    phi_n, grad_n = terrain_sdf(jnp, pw[near], heights, meta, 1)
    n_pts = pw.shape[0]
    phi = jnp.full(n_pts, jnp.inf).at[near].set(phi_n)
    slot = jnp.zeros(n_pts, dtype=near.dtype).at[near].set(jnp.arange(n_near, dtype=near.dtype))
    pad = jnp.where(jnp.asarray(st.env_valid), phi[st.env_idx], jnp.inf)
    _, k = jax.lax.top_k(-pad, st.kmax)
    sel = jnp.take_along_axis(jnp.asarray(st.env_idx), k, axis=1).reshape(-1)[keep]
    return sel, phi[sel], grad_n[slot[sel]], jnp.isfinite(phi[sel])


def hard_values(
    robot: Any,
    st: Statics,
    sc: Any,
    spec: Any,
    q: Any,
    fr: dict[str, Any],
    heights: Any,
    meta: Any,
) -> tuple[Any, dict[str, Any]]:
    """The hard rows' values at ``q`` (each ``>= 0`` when met) as one vector, and what their linearisation needs:
    ``tfs`` per pose, the selected points with their distances and gradients."""
    m = spec.margin
    shares = [1.0] + [k / (spec.substeps + 1.0) for k in range(1, spec.substeps + 1)]
    vals, cache = [], {"poses": []}
    for i, s in enumerate(shares):
        qs = q if i == 0 else interpolate_q(fr["q_prev"], q, s)
        tfs = robot.joint_to_world_transforms(qs)
        pw = world_points(tfs, st.env_joint, st.env_pts)
        sel, phi, grad, ok = closest_points(
            st,
            pw,
            heights,
            meta,
            spec.near_points if i == 0 else spec.sub_near_points,
            st.env_keep if i == 0 else st.sub_keep,
        )
        if i > 0:
            ok = ok & fr["sub_on"]  # a clip's first frame has no pose before it: no in-between rows
        vals.append(jnp.where(ok, phi - m, 1.0))
        grad = jnp.where(ok[:, None], grad, 0.0)
        cache["poses"].append({"tfs": tfs, "sel": sel, "pts": pw[sel], "grad": grad, "share": s, "q": qs})
    tfs = cache["poses"][0]["tfs"]
    # the corners of the soles: the closest envelope points of a sole that lies flat on a surface are all equally
    # close, so the rows above hold an arbitrary few of them, and a foot that tilts as it lifts off puts the
    # others into the surface (every step rejected: the frame freezes). Its corners keep the whole sole out.
    kw = world_points(tfs, jnp.repeat(jnp.asarray(st.eff_joint)[:2], 4), fr["eff_corners"][:2].reshape(-1, 3))
    phi_k, grad_k = terrain_sdf(jnp, kw, heights, meta, spec.sdf_window)
    vals.append(phi_k - m)
    cache["sole"] = {"pts": kw, "grad": grad_k}
    # inscribed spheres along the capsule axes
    if len(st.cap_joint):
        cw = world_points(tfs, st.cap_joint, st.cap_pts)
        phi_c, grad_c = terrain_sdf(jnp, cw, heights, meta, spec.sdf_window)
        vals.append(phi_c - st.cap_r - m)
        cache["cap"] = {"pts": cw, "grad": grad_c}
    # terrain edge points out of the links' hulls
    th = tfs[st.hull_joint]
    local = jnp.einsum("lba,leb->lea", th[:, :3, :3], fr["edge"][None, :, :] - th[:, None, :3, 3])  # [L, E, 3]
    sd = jnp.einsum("lea,lka->lek", local, st.hull_n) - st.hull_d[:, None, :]  # [L, E, m]
    plane = jnp.argmax(sd, axis=-1)
    s_max = jnp.where(fr["edge_valid"][None, :], jnp.max(sd, axis=-1), jnp.inf)
    neg, e_idx = jax.lax.top_k(-s_max, spec.edge_rows)  # [L, r]
    s_sel = -neg
    k_sel = jnp.take_along_axis(plane, e_idx, axis=1)
    vals.append(jnp.where(jnp.isfinite(s_sel), s_sel - spec.edge_margin, 1.0).reshape(-1))
    cache["edge"] = {"e": e_idx, "k": k_sel, "ok": jnp.isfinite(s_sel)}
    # capsule self-collision
    if sc is not None:
        h_all, pa, pb = sc.distances(tfs)
        keep = jax.lax.top_k(-h_all, min(spec.self_rows, int(h_all.shape[0])))[1]
        vals.append(h_all[keep])
        cache["self"] = {"keep": keep, "h": h_all, "pa": pa, "pb": pb}
    return jnp.concatenate(vals), cache


def hard_rows(robot: Any, st: Statics, sc: Any, spec: Any, fr: dict[str, Any], cache: dict[str, Any]) -> Any:
    """Jacobian ``[rows, nv]`` of :func:`hard_values` in the step ``v`` of the frame's pose (the rows of the
    in-between poses move with their share of the step)."""
    out = []
    jvw0 = None
    for i, pose in enumerate(cache["poses"]):
        tfs = pose["tfs"]
        jv, jw = robot._joint_jacobians(tfs)
        if i == 0:
            jvw0 = (jv, jw)
        j = jnp.asarray(st.env_joint)[pose["sel"]]
        jac = point_jacobians(jv[j], jw[j], pose["pts"] - tfs[j, :3, 3])
        out.append(pose["share"] * jnp.einsum("pa,pav->pv", pose["grad"], jac))
    tfs = cache["poses"][0]["tfs"]
    jv, jw = jvw0  # type: ignore[misc]
    j = jnp.repeat(jnp.asarray(st.eff_joint)[:2], 4)
    jac = point_jacobians(jv[j], jw[j], cache["sole"]["pts"] - tfs[j, :3, 3])
    out.append(jnp.einsum("pa,pav->pv", cache["sole"]["grad"], jac))
    if "cap" in cache:
        j = jnp.asarray(st.cap_joint)
        jac = point_jacobians(jv[j], jw[j], cache["cap"]["pts"] - tfs[j, :3, 3])
        out.append(jnp.einsum("pa,pav->pv", cache["cap"]["grad"], jac))
    ed = cache["edge"]
    lj = jnp.asarray(st.hull_joint)
    n_l = jnp.take_along_axis(jnp.asarray(st.hull_n), ed["k"][:, :, None], axis=1)  # [L, r, 3]
    n_w = jnp.einsum("lab,lrb->lra", tfs[lj, :3, :3], n_l)
    pts = fr["edge"][ed["e"]]  # [L, r, 3]
    jl = jnp.repeat(lj, ed["e"].shape[1])
    jac = point_jacobians(jv[jl], jw[jl], pts.reshape(-1, 3) - tfs[jl, :3, 3])
    rows = -jnp.einsum("pa,pav->pv", n_w.reshape(-1, 3), jac)
    out.append(jnp.where(ed["ok"].reshape(-1, 1), rows, 0.0))
    if "self" in cache:
        s = cache["self"]
        g, _ = sc._rows_for(tfs, jv, jw, s["keep"], s["h"][s["keep"]], s["pa"], s["pb"], 1.0)
        out.append(-g)
    return jnp.concatenate(out)


__all__ = [
    "Statics",
    "gauss_newton",
    "hard_rows",
    "hard_values",
    "interpolate_q",
    "motion_step",
    "objective",
    "quat_matrix",
    "quat_slerp",
    "residuals",
    "so3_log",
    "world_points",
]
