"""PICO HMD and two controllers -> causal K2 upper-body IK -> MuJoCo qpos display only."""
import argparse
import time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj
from extreme_motion_retargeting.tasks.teleop import FullBodyFrame, LocomotionTeleopRetargeter
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD as C

NAMES = "pelvis spine3 left_shoulder left_elbow left_wrist right_shoulder right_elbow right_wrist".split()
# XR uses right/up/back. K2 uses forward/left/up.
B = np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])


def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)


def valid(x):
    return (x.shape == (3,7) and np.isfinite(x).all() and
            np.all(np.abs(np.linalg.norm(x[:,3:],axis=1)-1) < .05) and
            np.linalg.norm(x[1,:3]-x[2,:3]) > .06)


class Trackers:
    """Calibrate looking forward, elbows by sides and forearms forward, palms inward."""
    def __init__(self, sample, scale=1.0):
        if not valid(sample) or not 0.3 <= scale <= 2:
            raise ValueError("Invalid calibration or scale")
        facing = B @ R.from_quat(sample[0,3:]).apply([0,0,-1])
        if np.linalg.norm(facing[:2]) < .5:
            raise ValueError("Look horizontally during calibration")
        self.basis = R.from_euler("z",-np.arctan2(facing[1],facing[0])).as_matrix() @ B
        self.start = sample.copy()
        self.scale = scale
        self.poles = [None,None]

    def frame(self, sample, ts):
        # Absolute displacements from calibration, no integration drift.
        delta = (sample[:,:3]-self.start[:,:3]) @ self.basis.T
        rotations = (R.from_quat(sample[:,3:])*R.from_quat(self.start[:,3:]).inv()).as_matrix()
        rel = self.basis @ rotations @ self.basis.T
        pos = [np.zeros(3),np.array([0,0,.32])]
        rot = [C,C]
        for i,side in enumerate((1,-1)):
            shoulder = np.array([-.02,side*.2165,.404])
            target = np.array([.246,side*.045,-.329]) + self.scale*delta[i+1]
            distance = np.clip(np.linalg.norm(target),.10,.566)
            direction = unit(target) if np.linalg.norm(target)>1e-6 else np.array([1.,0,0])
            wrist = shoulder + direction*distance
            # Two-link elbow reconstruction with an outward/downward bend prior.
            a,b = .329,.246
            along = (a*a-b*b+distance**2)/(2*distance)
            pole = np.array([-.45,.28*side,-1.])
            if self.poles[i] is not None:
                pole = .85*self.poles[i]+.15*pole
            pole -= direction*(direction@pole)
            if np.linalg.norm(pole)<1e-5:
                pole = np.cross(direction,[1.,0,0] if abs(direction[0])<.8 else [0,1.,0])
            self.poles[i] = unit(pole)
            elbow = shoulder + along*direction + np.sqrt(max(0,a*a-along**2))*self.poles[i]
            u,v = unit(elbow-shoulder),unit(wrist-elbow)
            hinge = unit(np.cross(u,v))
            def bone(vec, side=side, hinge=hinge):
                return np.column_stack((side*vec,-side*hinge,np.cross(hinge,vec)))
            pos.extend([shoulder,elbow,wrist])
            neutral = np.diag([side,side,1.])
            rot.extend([bone(u),bone(v),rel[i+1] @ neutral])
        return FullBodyFrame.from_arrays(NAMES,np.array(pos),np.array(rot),timestamp=ts)


def demo(t):
    x = np.array([[0,1.65,0,0,0,0,1],[-.25,1.1,-.30,0,0,0,1],[.25,1.1,-.30,0,0,0,1.]])
    x[1,1] += .16*(1-np.cos(2*t))
    x[2,0] += .10*np.sin(2*t)
    x[2,2] -= .08*(1-np.cos(t))
    x[1,3:] = R.from_euler('x',.55*np.sin(2*t)).as_quat()
    return x


def run(args):
    if not args.demo:
        import xrobotoolkit_sdk as xr
    model = mj.MjModel.from_xml_path("assets/robots/kepler_k2/k2_28.xml")
    data = mj.MjData(model)
    rt = LocomotionTeleopRetargeter("kepler_k2", mode="full", human_model="smplx",
                                   upper_body_only=True, fps=60, ee_pos_weight=500, chest_rot_weight=3000)
    assert tuple(model.joint(i).name for i in range(1,29)) == rt.config.robot_config.joint_names
    rt.warmup()
    viewer = nullcontext()
    if not args.headless:
        import mujoco.viewer as mv
        viewer = mv.launch_passive(model,data)
    if not args.demo:
        xr.init()
    adapter, last_stamp, last_time, pressed = None,None,None,False
    start = time.monotonic()
    count = 0
    samples = []
    status = None
    try:
        with viewer as win:
            if win:
                win.cam.lookat[:] = [0,0,.95]
                win.cam.distance,win.cam.azimuth,win.cam.elevation = 2.7,160,-10
                win.opt.geomgroup[0] = 0
            while not win or win.is_running():
                now = time.monotonic()
                if args.seconds and now-start >= args.seconds:
                    break
                if args.demo:
                    stamp = count
                    poses = demo(count/60)
                    button = count==0
                else:
                    stamp = xr.get_time_stamp_ns()
                    poses = np.asarray([xr.get_headset_pose(),xr.get_left_controller_pose(),
                                        xr.get_right_controller_pose()],dtype=float)
                    button = bool(xr.get_A_button())
                if last_time is not None and now-last_time > .3:
                    adapter = None
                if stamp != last_stamp and (args.demo or stamp>0) and valid(poses):
                    last_stamp,last_time = stamp,now
                    if button and not pressed:
                        try:
                            adapter = Trackers(poses,args.scale)
                            rt.reset()
                        except ValueError as exc:
                            adapter = None
                            print(exc,flush=True)
                    pressed = button
                    if adapter is not None:
                        frame = adapter.frame(poses,count/60 if args.demo else now-start)
                        step = rt.step(frame)
                        if not np.isfinite(step.q).all():
                            raise RuntimeError("Invalid IK output")
                        data.qpos[:] = step.q
                        mj.mj_forward(model,data)
                        if args.demo:
                            samples.append(step.q.copy())
                        count += 1
                new = ("TRACKING" if adapter else "Press A in neutral pose" if last_time and
                       now-last_time < .3 else "Waiting for fresh XR data")
                if status != new:
                    print(new,flush=True)
                    status = new
                if win:
                    win.sync()
                if args.demo and count >= 300 and not args.seconds:
                    break
                if not (args.demo and args.headless):
                    time.sleep(max(0,1/60-(time.monotonic()-now)))
    finally:
        if not args.demo:
            xr.close()
    print("Frames:",count)
    if samples:
        q = np.array(samples)
        assert np.all(q[:,7:19]==0) and np.ptp(q[:,21:28],axis=0).max()>.05 and np.ptp(q[:,28:],axis=0).max()>.05
        out = Path("outputs/k2_pico")
        out.mkdir(parents=True,exist_ok=True)
        np.savez(out/"demo.npz",q=q,fps=60,upper_pos=q[:,19:],mean_step_ms=rt.latency_stats().mean_ms)
    if not count:
        raise SystemExit("No calibrated frames received")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo",action="store_true")
    ap.add_argument("--headless",action="store_true")
    ap.add_argument("--seconds",type=float,default=0)
    ap.add_argument("--scale",type=float,default=1)
    run(ap.parse_args())
