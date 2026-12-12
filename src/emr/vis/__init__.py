"""Offscreen visualization: a torch z-buffer mesh rasterizer and MP4/GIF writers."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "Camera": "emr.vis.render",
    "Scene": "emr.vis.render",
    "bounding_sphere": "emr.vis.render",
    "compose_panels": "emr.vis.render",
    "draw_text": "emr.vis.render",
    "frame_points": "emr.vis.render",
    "look_at": "emr.vis.render",
    "pad_to_even": "emr.vis.video",
    "write_gif": "emr.vis.video",
    "write_mp4": "emr.vis.video",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.vis' has no attribute {name!r}")


__all__ = list(_LAZY)
