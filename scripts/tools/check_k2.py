"""Check K2 FK, joint order and every solved frame without running a controller."""
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

assets = Path("assets/robots/kepler_k2")
out = Path("outputs/k2")
u = mj.MjModel.from_xml_path(str(assets / "k2_28.urdf"))
m = mj.MjModel.from_xml_path(str(assets / "k2_28.xml"))
urdf = ET.parse(assets / "k2_28.urdf")
joints = urdf.findall("joint[@type='revolute']")
names = [j.get("name") for j in joints]
velocity = np.array([float(j.find("limit").get("velocity")) for j in joints])
assert u.nq == m.nu == len(names) == 28 and m.nq == 35 and m.nv == 34
assert names == [u.joint(i).name for i in range(28)] == [m.joint(i+1).name for i in range(28)]
np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 29))
np.testing.assert_allclose(m.jnt_range[1:], u.jnt_range, atol=1e-7)
np.testing.assert_allclose(m.jnt_axis[1:], u.jnt_axis, atol=1e-7)
mass = sum(float(e.get("value")) for e in urdf.findall("link/inertial/mass"))
np.testing.assert_allclose(m.body_mass.sum(), mass, atol=1e-5)
assert (m.body_inertia[1:] > 0).all()
a, b = mj.MjData(u), mj.MjData(m)
rng = np.random.default_rng(1216)
err_p = err_r = 0.
for i in range(101):
    if i:
        a.qpos[:] = b.qpos[7:] = rng.uniform(*u.jnt_range.T)
    mj.mj_forward(u, a)
    mj.mj_forward(m, b)
    if not i:
        assert b.ncon == 0
        soles = []
        for side in ("left", "right"):
            g = m.body(side + "_ankle_roll").geomadr[0]
            mesh = m.mesh(m.geom_dataid[g])
            start = mesh.vertadr[0]
            v = m.mesh_vert[start:start + mesh.vertnum[0]]
            soles.append(float((v @ b.geom_xmat[g].reshape(3,3).T + b.geom_xpos[g])[:,2].min()))
        assert max(map(abs, soles)) < 1e-5
    for name in names:
        err_p = max(err_p, np.linalg.norm(a.body(name).xpos - (b.body(name).xpos - b.qpos[:3])))
        r = a.body(name).xmat.reshape(3,3).T @ b.body(name).xmat.reshape(3,3)
        err_r = max(err_r, Rotation.from_matrix(r).magnitude())
assert err_p < 1e-5 and err_r < 1e-5
report = dict(mass_kg=mass, joints=names, fk_poses=101, max_position_error_m=err_p,
              max_rotation_error_rad=err_r, sole_min_z_m=soles, zero_pose_contacts=0, clips={})
for kind in ("soma", "smplx"):
    for path in sorted((out / kind).glob("*.npz")):
        res = LocomotionResult.load(path)
        assert res.joint_names == names and np.isfinite(res.q).all()
        np.testing.assert_allclose(np.linalg.norm(res.root_quat, axis=1), 1., atol=1e-6)
        lo, hi = u.jnt_range.T
        e = max(0., (lo-res.dof_pos).max(), (res.dof_pos-hi).max())
        rate = np.abs(np.diff(res.dof_pos, axis=0))*res.fps
        excess = float(max(0., (rate-velocity).max()))
        assert e < 1e-5
        pairs = Counter()
        depth = {}
        for q in res.q:
            b.qpos[:] = q
            mj.mj_forward(m, b)
            assert np.isfinite(b.xpos).all()
            seen = set()
            for c in b.contact:
                pair = " / ".join(m.body(m.geom_bodyid[g]).name for g in c.geom)
                seen.add(pair)
                depth[pair] = max(depth.get(pair, 0.), -float(c.dist)*1000)
            pairs.update(seen)
        report["clips"][str(path.relative_to(out))] = dict(
            frames=len(res.q), fps=res.fps, max_limit_error_rad=float(e),
            max_velocity_excess_rad_s=excess, speed_excess_frames_1e_4=int(((rate-velocity)>1e-4).any(1).sum()),
            range_rad=np.ptp(res.dof_pos,axis=0).tolist(), raw_contact_frames=dict(pairs),
            raw_contact_max_mm=depth)
assert len(report["clips"]) == 8
(out / "validation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print({k:v for k,v in report.items() if k not in ("clips","joints")})
for key, row in report["clips"].items():
    print(key, row["max_velocity_excess_rad_s"], row["speed_excess_frames_1e_4"], row["raw_contact_frames"])
