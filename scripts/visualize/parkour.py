"""Render parkour results: the robot on its terrain, to MP4 and / or PNG stills.

Example::

    uv run python scripts/visualize/parkour.py --result parkour/unitree_g1/PKO001_low_01.npz \\
        --out parkour/videos/unitree_g1_PKO001_low_01.mp4 --human --stills 6

Paths are relative to the outputs root (``$EMR_OUTPUTS_DIR``, default ``outputs/``) unless absolute. ``--human``
draws the scaled human skeleton over the robot and red balls at the contact anchors (needs the clip, found
from the result's metadata under ``$EMR_PARKOUR_DIR`` or ``--data``). ``--stills N`` writes N evenly spaced frames
as PNG next to the video (``<out stem>_f<frame>.png``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True, help="result .npz (relative to the outputs root unless absolute)")
    ap.add_argument("--out", required=True, help="output .mp4 (relative to the outputs root unless absolute)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None, help="frames to render (default: all)")
    ap.add_argument("--stride", type=int, default=1, help="render every n-th frame (video fps divided by n)")
    ap.add_argument("--human", action="store_true", help="draw the scaled human skeleton and its contacts")
    ap.add_argument("--data", default=None, help="parkour clip root (default $EMR_PARKOUR_DIR or the data layout)")
    ap.add_argument("--stills", type=int, default=0, help="also write this many evenly spaced PNG stills")
    ap.add_argument("--no-video", action="store_true", help="write only the stills")
    ap.add_argument("--collision", action="store_true", help="draw the evaluation geometry, not the visual meshes")
    ap.add_argument("--view", type=float, nargs=3, default=None, help="camera direction (default: side of travel)")
    ap.add_argument("--distance", type=float, default=4.0, help="camera distance (m)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=400)
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    from emr import paths
    from emr.tasks.parkour.result import ParkourResult
    from emr.vis.parkour import parkour_frames, travel_view
    from emr.vis.robot import RobotRenderer, human_skeleton

    def out_path(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else paths.OUTPUTS_DIR / p

    torch.set_num_threads(1)
    res = ParkourResult.load(out_path(args.result))
    if res.terrain is None:
        raise SystemExit(f"{args.result}: no terrain in the result")
    stop = res.num_frames if args.frames is None else min(res.num_frames, args.start + args.frames)
    sl = slice(args.start, stop, args.stride)
    renderer = RobotRenderer(res.robot, args.width, args.height, view="collision" if args.collision else "visual")
    order = [res.joint_names.index(n) for n in renderer.model.joint_names]
    human, contact_pts = None, None
    if args.human:
        from emr.datasets.parc_ms import clip_from_meta
        from emr.human.parc import PARC_JOINT_NAMES

        clip = clip_from_meta(res.meta["human_meta"], args.data)
        if abs(clip.motion.fps - res.fps) > 1e-6:
            clip = clip.resample(res.fps)
        # the human on the robot's terrain: its joints times the terrain scale (the terrain scales about the origin)
        s = float(res.meta["terrain_scale"])
        sk = human_skeleton(clip.motion, s, 0.0, joints=list(PARC_JOINT_NAMES))
        human = {"points": sk["points"][sl], "parents": sk["parents"]}
        # red balls: the robot's contact anchors of the frame (on their terrain patches)
        per_frame: list[list[np.ndarray]] = [[] for _ in range(res.num_frames)]
        for an in res.meta.get("anchors", []):
            for t in range(int(an["start"]), min(int(an["stop"]), res.num_frames)):
                per_frame[t].append(np.asarray(an["point"], dtype=np.float64))
        contact_pts = [np.asarray(p).reshape(-1, 3) for p in per_frame][sl]
    idx = list(range(res.num_frames)[sl])
    view = np.asarray(args.view) if args.view is not None else travel_view(res.root_pos)
    label = f"{res.robot}  {Path(args.result).stem}"
    frames_kw = dict(
        human=human,
        contact_points=contact_pts,
        labels=[f"{label}  frame {i}" for i in idx],
        view_dir=view,
        distance=args.distance,
    )
    out = out_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.stills > 0:
        from PIL import Image

        picks = sorted({int(round(x)) for x in np.linspace(0, len(idx) - 1, args.stills)})
        it = parkour_frames(
            renderer,
            res.root_pos[sl][picks],
            res.root_quat[sl][picks],
            res.dof_pos[sl][:, order][picks],
            res.terrain,
            **{
                **frames_kw,
                "human": None if human is None else {"points": human["points"][picks], "parents": human["parents"]},
                "contact_points": None if contact_pts is None else [contact_pts[k] for k in picks],
                "labels": [frames_kw["labels"][k] for k in picks],
            },
        )
        for k, img in zip(picks, it, strict=True):
            p = out.with_name(f"{out.stem}_f{idx[k]:04d}.png")
            Image.fromarray(img).save(p)
            print(f"wrote {paths.show_path(p)}")
    if not args.no_video:
        from emr.vis.video import write_mp4

        path = write_mp4(
            out,
            parkour_frames(
                renderer, res.root_pos[sl], res.root_quat[sl], res.dof_pos[sl][:, order], res.terrain, **frames_kw
            ),
            fps=res.fps / args.stride,
        )
        print(f"wrote {paths.show_path(path)} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
