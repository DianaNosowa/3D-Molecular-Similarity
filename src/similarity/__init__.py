"""User-facing public API for the similarity package."""

from __future__ import annotations

__version__ = "0.0.1"

from similarity.configs import AlignmentConfig, ConformerConfig, XTBConfig
from similarity.metric import SMS
from similarity.pipeline import compare, compare_probe_set, compare_probe_set_summary, compare_summary
from similarity.surface import SurfaceArrays

__all__ = [
    "AlignmentConfig",
    "ConformerConfig",
    "SMS",
    "SurfaceArrays",
    "XTBConfig",
    "compare",
    "compare_probe_set",
    "compare_probe_set_summary",
    "compare_summary",
]
