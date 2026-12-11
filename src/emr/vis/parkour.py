"""Videos and stills of parkour results: the robot on its terrain (needs the optional ``eval`` extra).

The terrain is drawn as its triangle mesh (flat shading, so walls and slopes read clearly; the floor in a checker
pattern, obstacles in a sand tone darkening with height) in a window that follows the robot. Optionally the scaled
human skeleton is drawn over the robot (same place, blue) and the human contact points of the frame (red balls:
where the human touches the terrain).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from emr.vis.render import Scene, draw_text, look_at
from emr.vis.robot import HUMAN_COLOR, RobotRenderer

CONTACT_COLOR = (0.9, 0.15, 0.15)


def terrain_window(terrain: Any, center: np.ndarray, half: float) -> tuple[int, int, int, int]:
    """Grid index window ``(i0, j0, ni, nj)`` of about ``2 half`` m around ``center`` (fixed size per terrain)."""
    nx, ny = terrain.shape
    n = int(np.ceil(2 * half / terrain.dx)) + 1
    ni, nj = min(n, nx), min(n, ny)
    c = (np.asarray(center[:2]) - terrain.min_point) / terrain.dx
    i0 = int(np.clip(round(c[0] - ni / 2), 0, nx - ni))
    j0 = int(np.clip(round(c[1] - nj / 2), 0, ny - nj))
    return i0, j0, ni, nj


def terrain_mesh(terrain: Any, win: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(vertices, faces, vertex colors)`` of a terrain window."""
    i0, j0, ni, nj = win
    h = terrain.hf[i0 : i0 + ni, j0 : j0 + nj]
    xs = terrain.min_point[0] + (i0 + np.arange(ni)) * terrain.dx
    ys = terrain.min_point[1] + (j0 + np.arange(nj)) * terrain.dx
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx, gy, h], axis=-1).reshape(-1, 3)
    ix, iy = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing="ij")
    v00, v01 = (ix * nj + iy).ravel(), (ix * nj + iy + 1).ravel()
    v10, v11 = ((ix + 1) * nj + iy).ravel(), ((ix + 1) * nj + iy + 1).ravel()
    faces = np.concatenate([np.stack([v00, v10, v11], -1), np.stack([v00, v11, v01], -1)])
    floor = float(np.median(terrain.hf[[0, -1]]))
    tile = 0.5
    checker = ((np.floor(gx / tile) + np.floor(gy / tile)) % 2 == 0).ravel()
    rise = np.clip((h.ravel() - floor) / 1.0, 0.0, 1.0)
    base = np.where(checker, 0.92, 0.82)[:, None] * np.ones(3)
    sand = np.array([0.86, 0.72, 0.52]) * (1.0 - 0.35 * rise[:, None])
    colors = np.where((h.ravel() > floor + 0.01)[:, None], sand, base)
    return verts, faces, colors


def travel_view(root_pos: np.ndarray, tilt: float = 0.3) -> np.ndarray:
    """A side view direction: perpendicular (in the ground plane) to the main direction of travel, tilted down."""
    xy = np.asarray(root_pos)[:, :2]
    xy = xy - xy.mean(axis=0)
    if len(xy) < 2 or np.abs(xy).max() < 1e-6:
        return np.array([0.0, 1.0, -tilt])
    main = np.linalg.svd(xy, full_matrices=False)[2][0]
    side = np.array([-main[1], main[0]])
    return np.array([side[0], side[1], -tilt])


def parkour_frames(
    renderer: RobotRenderer,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    terrain: Any,
    human: dict[str, np.ndarray] | None = None,
    contact_points: Sequence[np.ndarray] | None = None,
    labels: Sequence[str] | None = None,
    view_dir: Sequence[float] | None = None,
    distance: float = 4.0,
    half: float = 2.5,
    ssaa: int | None = None,
) -> Iterator[np.ndarray]:
    """``[H, W, 3]`` uint8 images of a trajectory on its terrain. ``human`` is ``{"points": [T, J, 3], "parents":
    [J]}`` (scaled to the robot, drawn in place); ``contact_points[t]`` ``[K, 3]`` the frame's human contact points."""
    view = np.asarray(view_dir if view_dir is not None else travel_view(root_pos), dtype=float)
    view /= np.linalg.norm(view)
    aa = renderer.ssaa if ssaa is None else int(ssaa)
    par = np.asarray(human["parents"]) if human is not None else None
    child = np.flatnonzero(par >= 0) if par is not None else None
    scene, last_win = None, None
    n_base = 2 + len(renderer._draw_geoms)
    for t in range(len(dof_pos)):
        renderer.model.set_qpos(root_pos[t], root_quat_wxyz[t], dof_pos[t])
        rp = np.asarray(root_pos[t])
        win = terrain_window(terrain, rp, half)
        verts_list = renderer._draw_vertices()
        if scene is None:
            scene = Scene(background=(1.0, 1.0, 1.0), device=renderer.device)
            tv, tf, tc = terrain_mesh(terrain, win)
            scene.add_mesh(tv, tf, vertex_colors=tc, smooth=False)
            # the floor beyond the heightfield, a little below it (static, large)
            lo, hi = terrain.min_point - 30.0, terrain.max_point + 30.0
            z = terrain.floor_level() - 0.003
            scene.add_mesh(
                np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]]),
                np.array([[0, 1, 2], [0, 2, 3]]),
                color=(0.86, 0.86, 0.86),
                smooth=False,
            )
            for (_, _, f), v, c in zip(renderer._draw_geoms, verts_list, renderer.colors, strict=True):
                scene.add_mesh(v, f, color=c, smooth=False)
            last_win = win
        else:
            scene.truncate(n_base)
            if win != last_win:
                tv, _, tc = terrain_mesh(terrain, win)
                scene.update_vertices(0, tv, vertex_colors=tc)
                last_win = win
            for k, v in enumerate(verts_list, start=2):
                scene.update_vertices(k, v)
        if human is not None and par is not None and child is not None:
            pts = human["points"][t]
            scene.add_segments(pts[par[child]], pts[child], radius=0.008, color=HUMAN_COLOR)
        if contact_points is not None and len(contact_points[t]):
            scene.add_spheres(np.asarray(contact_points[t]), 0.025, color=CONTACT_COLOR, subdivisions=1)
        target = np.array([rp[0], rp[1], rp[2] * 0.6 + 0.15])
        img = scene.render(
            look_at(target - distance * view, target, (0.0, 0.0, 1.0), 40.0, 0.05),
            renderer.width,
            renderer.height,
            ssaa=aa,
        )
        yield draw_text(img, labels[t]) if labels is not None else img


__all__ = ["parkour_frames", "terrain_mesh", "terrain_window", "travel_view"]
