"""VisualOcean V5.0 — Unified Next-Gen Architecture Package.

Imports frozen core & V4 modules read-only from the repository root.
Zero edits to any of the 5 SHA-256 frozen Phase-1/2 files.
"""

from __future__ import annotations

from .contracts import (
    ALPHA10_CHARS_DIR,
    ALPHA10_CODE_DIR,
    ALPHA10_ROOT,
    ALPHA11_CHARS_V5_DIR,
    ALPHA11_OUTPUTS_DIR,
    ALPHA11_ROOT,
    NVME_CACHE_DIR,
    V5_NUM_SOURCE_MEDIA,
    V5_REALITY_FRAMES,
    V5_SOURCE_MEDIA,
    V5_SOURCE_MEDIUM_TO_IDX,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)

__all__ = [
    "ALPHA10_ROOT",
    "ALPHA10_CODE_DIR",
    "ALPHA10_CHARS_DIR",
    "ALPHA11_ROOT",
    "ALPHA11_CHARS_V5_DIR",
    "ALPHA11_OUTPUTS_DIR",
    "NVME_CACHE_DIR",
    "V5_REALITY_FRAMES",
    "V5_SOURCE_MEDIA",
    "V5_SOURCE_MEDIUM_TO_IDX",
    "V5_NUM_SOURCE_MEDIA",
    "bootstrap_alpha10_paths",
    "assert_frozen_core_intact",
]
