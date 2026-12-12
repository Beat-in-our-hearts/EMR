"""Loaders of public demonstration datasets (GRAB, ...)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "GRAB_DIR_ENV": "emr.datasets.grab",
    "GRAB_SOURCE_FPS": "emr.datasets.grab",
    "GrabEpisode": "emr.datasets.grab",
    "list_sequences": "emr.datasets.grab",
    "load_grab_body": "emr.datasets.grab",
    "load_grab_sequence": "emr.datasets.grab",
    "read_grab_body": "emr.datasets.grab",
    "read_manifest": "emr.datasets.grab",
    "resolve_grab_root": "emr.datasets.grab",
    "select_clips": "emr.datasets.grab",
    "sequence_stats": "emr.datasets.grab",
    "write_manifest": "emr.datasets.grab",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.datasets' has no attribute {name!r}")


__all__ = list(_LAZY)
