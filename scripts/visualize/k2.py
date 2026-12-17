"""Compare the scaled source and the solved K2 in a common camera, at source FPS."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
from extreme_motion_retargeting.vis.robot import human_skeleton
from extreme_motion_retargeting.vis.video import write_mp4
from scripts.eval.locomotion import load_human

WIDTH, HEIGHT = 1280, 640
BASE = Path("outputs/k2")


def compare(path):
    res = LocomotionResult.load(path)
    src = load_human(res.meta, {}, None)
    cp = res.meta["clip_params"]
    sk = human_skeleton(src, cp["leg_scale"], cp["floor_dz"])
    m = mj.MjModel.from_xml_path("assets/robots/kepler_k2/k2_28.xml")
    assert res.joint_names == [m.joint(i).name for i in range(1, m.njnt)]
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.global_.orthographic = 1
    m.vis.global_.fovy = 2.46
    m.vis.headlight.ambient[:] = 0.41
    m.vis.headlight.diffuse[:] = 0.51
    m.vis.headlight.specular[:] = 0.16
    m.vis.rgba.haze[:] = [0.06, 0.09, 0.14, 1]
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, cam)
    cam.distance, cam.azimuth, cam.elevation = 3.83, 90, -11
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    small = ImageFont.truetype("DejaVuSansMono.ttf", 18)

    def frames():
        with mj.Renderer(m, HEIGHT, WIDTH) as renderer:
            scene = renderer.scene

            def geom(kind, size, pos, color):
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g, kind, np.array(size, float), np.array(pos, float),
                                np.eye(3).ravel(), np.array(color, np.float32))
                scene.ngeom += 1
                return g

            def line(a, b, r, color):
                g = geom(mj.mjtGeom.mjGEOM_CAPSULE, [r]*3, a, color)
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, r, a, b)

            for t, q in enumerate(res.q):
                d.qpos[:] = q
                d.qpos[0] += 1.16
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[0], q[1], 0.85]
                renderer.update_scene(d, camera=cam, scene_option=opt)
                geom(mj.mjtGeom.mjGEOM_BOX, [30, 30, .01], [0, 0, -.01], [.13,.18,.24,1])
                for i in range(-20, 21):
                    u = .5*i
                    grid = [.26,.32,.38,1]
                    line([u,-10,0],[u,10,0],.002,grid)
                    line([-10,u,0],[10,u,0],.002,grid)
                pts = sk["points"][t] - [1.16,0,0]
                for j, parent in enumerate(sk["parents"]):
                    if parent >= 0:
                        line(pts[j], pts[parent], .021, [.10,.72,.82,1])
                    geom(mj.mjtGeom.mjGEOM_SPHERE, [.032]*3, pts[j], [.99,.68,.32,1])
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle((0,0,WIDTH,48), fill="#101c2b")
                draw.text((28,10), path.parent.name.upper() + "   /   " + path.stem, "#60dfeb", font=title)
                draw.text((WIDTH//2+28,10), "KEPLER K2   /   28 DOF", "#edf1f8", font=title)
                draw.text((WIDTH-178,14), f"{t/res.fps:05.2f} s   {t+1:03d}", "#c1d2dc", font=small)
                draw.rectangle((0,HEIGHT-4,WIDTH*(t+1)/len(res.q),HEIGHT), fill="#50c9da")
                yield np.asarray(img)

    out = BASE / "videos" / f"{path.parent.name}_{path.stem}.mp4"
    out.parent.mkdir(exist_ok=True)
    write_mp4(out, frames(), fps=res.fps)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    for result in parser.parse_args().paths:
        compare(result)
