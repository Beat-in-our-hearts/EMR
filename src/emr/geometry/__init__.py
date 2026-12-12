"""Geometry utilities: rotations (torch), mesh queries, convex-hull SDF, capsule distances."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "ConvexHullSDF": "emr.geometry.convex_sdf",
    "point_mesh_distance": "emr.geometry.mesh",
    "point_mesh_distance_torch": "emr.geometry.mesh",
    "points_inside_mesh": "emr.geometry.mesh",
    "sample_surface": "emr.geometry.mesh",
    "sample_surface_spacing": "emr.geometry.mesh",
    "solid_union": "emr.geometry.mesh",
    "watertight_bodies": "emr.geometry.mesh",
    "winding_number_torch": "emr.geometry.mesh",
    "axis_angle_chart_difference": "emr.geometry.rotations",
    "axis_angle_nearest": "emr.geometry.rotations",
    "axis_angle_to_matrix": "emr.geometry.rotations",
    "invert_transform": "emr.geometry.rotations",
    "make_transform": "emr.geometry.rotations",
    "matrix_to_axis_angle": "emr.geometry.rotations",
    "palm_frame_from_keypoints": "emr.geometry.rotations",
    "rotation_difference_axis_angle": "emr.geometry.rotations",
    "so3_exp": "emr.geometry.rotations",
    "so3_log": "emr.geometry.rotations",
    "transform_points": "emr.geometry.rotations",
    "point_segment_distance": "emr.geometry.segments",
    "segment_segment_distance": "emr.geometry.segments",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.geometry' has no attribute {name!r}")


__all__ = list(_LAZY)
