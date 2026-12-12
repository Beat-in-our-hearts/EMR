"""Robot hand models: URDF forward kinematics, configs and derived pad geometry."""

from __future__ import annotations

import importlib
from typing import Any

from emr.robots.config import FINGERS, SEGMENTS, FingerConfig, GeometryParams, RobotConfig

_LAZY = {
    "Capsule": "emr.robots.hand_model",
    "RobotHand": "emr.robots.hand_model",
    "HandGeometry": "emr.robots.pad_geometry",
    "derive_hand_geometry": "emr.robots.pad_geometry",
    "KinematicTree": "emr.robots.urdf_fk",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.robots' has no attribute {name!r}")


__all__ = [
    "FINGERS",
    "SEGMENTS",
    "Capsule",
    "FingerConfig",
    "GeometryParams",
    "HandGeometry",
    "KinematicTree",
    "RobotConfig",
    "RobotHand",
    "derive_hand_geometry",
]
