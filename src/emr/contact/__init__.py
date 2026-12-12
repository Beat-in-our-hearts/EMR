"""Unified hand-contact representation: contact force targets per region (Sec. 3.1, App. A)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "DEFAULT_SMOOTH_WINDOW": "emr.contact.anchors",
    "ContactAnchors": "emr.contact.anchors",
    "extract_anchors": "emr.contact.anchors",
    "region_activity": "emr.contact.anchors",
    "region_charts": "emr.contact.anchors",
    "region_faces": "emr.contact.anchors",
    "snap_to_region": "emr.contact.anchors",
    "BalanceConfig": "emr.contact.force_balance",
    "balance_forces": "emr.contact.force_balance",
    "force_weighted_centroid": "emr.contact.force_balance",
    "net_wrench": "emr.contact.force_balance",
    "nonnegative_lsq": "emr.contact.force_balance",
    "pressure_forces": "emr.contact.force_balance",
    "ContactPipelineConfig": "emr.contact.pipeline",
    "anchors_from_source": "emr.contact.pipeline",
    "PostprocessConfig": "emr.contact.postprocess",
    "apply_pre_roll": "emr.contact.postprocess",
    "postprocess_activity": "emr.contact.postprocess",
    "postprocess_anchors": "emr.contact.postprocess",
    "remove_blinks": "emr.contact.postprocess",
    "synchronize_onsets": "emr.contact.postprocess",
    "DEFAULT_PROXIMITY_THRESHOLD": "emr.contact.sources",
    "GRAB_PROXIMITY_THRESHOLD": "emr.contact.sources",
    "ContactSource": "emr.contact.sources",
    "PrecomputedContact": "emr.contact.sources",
    "ProximityContact": "emr.contact.sources",
    "SourceKind": "emr.contact.sources",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.contact' has no attribute {name!r}")


__all__ = list(_LAZY)
