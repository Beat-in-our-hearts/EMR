"""Matched front view of the eight pelvis-relative input points and the K2 output."""
import os
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from extreme_motion_retargeting.human.soma import load_motion_npz
from extreme_motion_retargeting.human.smplx import SMPLX_TO_WORLD
from extreme_motion_retargeting.vis.video import write_mp4

out = Path("outputs/k2_teleop")
m = mj.MjModel.from_xml_path("assets/robots/kepler_k2/k2_28.xml")
d = mj.MjData(m)
v = m.vis.global_
v.offwidth, v.offheight, v.orthographic, v.fovy = 1280, 640, 1, 2.26
m.vis.headlight.ambient[:] = .43
m.vis.headlight.diffuse[:] = .52
opt = mj.MjvOption()
opt.geomgroup[:] = 0
opt.geomgroup[1] = 1
cam = mj.MjvCamera()
mj.mjv_defaultFreeCamera(m, cam)
cam.distance, cam.azimuth, cam.elevation = 4., 180, -8
cam.lookat[:] = [0,0,.87]
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
small = ImageFont.truetype("DejaVuSansMono.ttf", 19)


def frames():
    with mj.Renderer(m,640,1280) as renderer:
        scene = renderer.scene
        def geom(kind, pos, radius, rgba):
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g,kind,np.full(3,radius),pos,np.eye(3).ravel(),np.array(rgba,np.float32))
            scene.ngeom += 1
            return g

        for kind in ("soma", "smplx"):
            for clip in ("Waving_FW", "Aeroplane_FW"):
                data = np.load(out/f"upper_{kind}"/f"{clip}.npz")
                src = load_motion_npz(Path(f"data/datasets/locomotion/100style_{kind}_bench800/{clip}.npz"))
                idx = src.indices(data["input_names"])
                assert list(data["joint_names"]) == [m.joint(i).name for i in range(1,m.njnt)]
                for t, q in enumerate(data["q"]):
                    d.qpos[:] = q
                    d.qpos[1] += 1.12
                    mj.mj_forward(m,d)
                    renderer.update_scene(d,camera=cam,scene_option=opt)
                    p = src.positions[t,idx]
                    pts = (p-p[0]) @ (src.rotations[t,idx[0]] @ SMPLX_TO_WORLD.T) + [0,-1.12,q[2]]
                    for i,j in ((0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7)):
                        g = geom(mj.mjtGeom.mjGEOM_CAPSULE,pts[i],.022,[.12,.78,.88,1])
                        mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.022,pts[i],pts[j])
                    for point in pts:
                        geom(mj.mjtGeom.mjGEOM_SPHERE,point,.037,[1,.72,.32,1])
                    img = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(img)
                    draw.rectangle((0,0,1280,55),fill="#112335")
                    draw.text((28,12),f"{kind.upper()}   /   {clip}   /   8 poses", "#66dfec",font=font)
                    draw.text((670,12),"K2   /   Waist + arms   /   16 DoF", "#efefef",font=font)
                    draw.text((27,490),f"Frame {t+1:03d}     {t/src.fps:05.2f} s","#eee",font=small)
                    draw.text((27,530),"Wrist target error   L / R   (mm)","#96afc1",font=small)
                    l,r = data["wrist_mm"][t]
                    draw.text((27,562),f"{l:.1f} / {r:.1f}","#ffbd6e",font=font)
                    draw.rectangle((0,635,1280*(t+1)/len(data["q"]),640),fill="#59c6e0")
                    yield np.asarray(img)


if __name__ == "__main__":
    write_mp4(out/"upper.mp4",frames(),fps=30)
