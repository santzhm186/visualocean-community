"""VisualOcean V5.0 — Shared Contracts, Paths, Epistemic Channels & Frozen-Core Guard.

Design Invariants:
1. Read-only linkage to the 5 frozen Phase-1/2 files (ZERO edits; SHA-256 verified).
2. Extends V4's 5-channel `reality_frame_tags` with channel 5 = `dream_emergent` (strictly
   categorized under `world_within_world`, NEVER `first_person_world`, NEVER allowed into L3).
3. Enforces sealed black-box output sanitization (zero internal helix telemetry, zero style adjectives).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Paths (Portable Repository-Relative + Environment Variable Overrides)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
ALPHA11_ROOT = REPO_ROOT
ALPHA11_V5_DIR = ALPHA11_ROOT / "v5"
ALPHA11_TESTS_DIR = ALPHA11_ROOT / "tests"
ALPHA11_CHARS_V5_DIR = Path(os.environ.get("VISUALOCEAN_CHARS_V5_DIR") or (ALPHA11_ROOT / "characters_v5"))
ALPHA11_OUTPUTS_DIR = Path(os.environ.get("VISUALOCEAN_OUTPUTS_DIR") or (ALPHA11_ROOT / "outputs"))

ALPHA10_ROOT = Path(os.environ.get("VISUALOCEAN_ALPHA10_ROOT") or REPO_ROOT)
ALPHA10_CODE_DIR = (ALPHA10_ROOT / "code") if (ALPHA10_ROOT / "code").exists() else REPO_ROOT
ALPHA10_PHASE2_DIR = ALPHA10_CODE_DIR / "phase2"
ALPHA10_PHASE4_DIR = ALPHA10_CODE_DIR / "phase4"
ALPHA10_V4_TRAIN_DIR = ALPHA10_CODE_DIR / "v4_train"
ALPHA10_V4_PIPELINE_DIR = ALPHA10_CODE_DIR / "v4_pipeline"
ALPHA10_CHARS_DIR = ALPHA10_ROOT / "characters"
ALPHA10_THREE_JS = ALPHA10_PHASE4_DIR / "vendor" / "three.min.js"

NVME_ROOT = Path(os.environ.get("VISUALOCEAN_CACHE_ROOT") or (REPO_ROOT / "cache"))
NVME_CACHE_DIR = NVME_ROOT / "_v4_7eye_cache"
DEFAULT_SQLITE_DB = ALPHA10_V4_PIPELINE_DIR / "v4_assets.sqlite"
DEFAULT_MANIFEST_JSONL = ALPHA10_V4_PIPELINE_DIR / "episode_manifest.jsonl"
DEFAULT_V4_STATS_CACHE = ALPHA11_OUTPUTS_DIR / "v4_phys_stats_cache.json"
DEFAULT_V5_LAYERED_STATS_CACHE = ALPHA11_OUTPUTS_DIR / "v5_layered_stats_cache.json"

# ---------------------------------------------------------------------------
# V5.0 6-Channel Epistemic Source Monitoring (Backward-Compatible with V4 5-ch)
# ---------------------------------------------------------------------------
V5_REALITY_FRAMES: tuple[str, ...] = ("first_person_world", "world_within_world")

V5_SOURCE_MEDIA: tuple[str, ...] = (
    "lived_reality",       # 0: first_person_world
    "print_art_magazine",  # 1: world_within_world
    "film_tv",             # 2: world_within_world
    "game_virtual",        # 3: world_within_world
    "literary_imagined",   # 4: world_within_world
    "dream_emergent",      # 5: world_within_world (B->A L1 sleep emergence, NEVER L3)
)
V5_SOURCE_MEDIUM_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(V5_SOURCE_MEDIA)}
V5_NUM_SOURCE_MEDIA: int = len(V5_SOURCE_MEDIA)
DREAM_EMERGENT_IDX: int = V5_SOURCE_MEDIUM_TO_IDX["dream_emergent"]

V5_MEDIUM_TO_REALITY_FRAME: dict[str, str] = {
    "lived_reality": "first_person_world",
    "print_art_magazine": "world_within_world",
    "film_tv": "world_within_world",
    "game_virtual": "world_within_world",
    "literary_imagined": "world_within_world",
    "dream_emergent": "world_within_world",
}

V5_EYE_NAMES: tuple[str, ...] = (
    "subject",
    "comp",
    "color",
    "material",
    "semantic_eye",
    "space",
    "entropy",
)
V5_ACTUATOR_EYES: tuple[str, ...] = ("comp", "color", "material", "space", "entropy")
V5_SEMANTIC_ACTUATOR_EYES: tuple[str, ...] = (
    "comp",
    "color",
    "material",
    "space",
    "entropy",
    "semantic_eye",
)
V5_EYE_DIMS: dict[str, int] = {
    "subject": 1920,
    "comp": 128,
    "color": 128,
    "material": 128,
    "semantic_eye": 768,
    "space": 64,
    "entropy": 96,
}

# 4-layer outer skin canonical layer keys
LAYER_NAMES: tuple[str, ...] = ("subject", "foreground", "midground", "background")


def inline_three_source(path: Path = ALPHA10_THREE_JS) -> str:
    """Carry the vendor notice into self-contained HTML exports."""
    source = path.read_text(encoding="utf-8")
    if path.resolve() == ALPHA10_THREE_JS.resolve():
        license_text = path.with_name("three.LICENSE.txt").read_text(encoding="utf-8")
        return f"/*!\n{license_text}*/\n{source}"
    return source


def bootstrap_alpha10_paths() -> None:
    """Add read-only Alpha 1.0 code roots onto sys.path cleanly without bytecode writes."""
    sys.dont_write_bytecode = True
    for p in (
        ALPHA11_ROOT,
        ALPHA10_CODE_DIR,
        ALPHA10_PHASE2_DIR,
        ALPHA10_PHASE4_DIR,
        ALPHA10_V4_TRAIN_DIR,
    ):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def assert_frozen_core_intact() -> dict[str, Any]:
    """Fail-closed SHA-256 verification of all 5 frozen Phase-1/2 files in Alpha 1.0."""
    bootstrap_alpha10_paths()
    from v4_ocean_engine import verify_frozen_hashes

    res = verify_frozen_hashes()
    if not res.get("ok"):
        raise RuntimeError(f"FROZEN CORE INTEGRITY VIOLATION: {res}")
    return res


def island_reality_frame_dist_v5(
    obs_ids: list[str],
    lookup: dict[str, int],
    *,
    num_channels: int = V5_NUM_SOURCE_MEDIA,
) -> np.ndarray:
    """Compute empirical 6-channel (or 5-channel) source-medium distribution for an island.

    Any `obs_id` starting with `dream::` is unconditionally tagged `dream_emergent` (idx 5)
    under `world_within_world`, guaranteeing strict source-monitoring isolation.
    """
    vec = np.zeros(num_channels, dtype=np.float32)
    for oid in obs_ids:
        s = str(oid)
        if s.startswith("dream::"):
            idx = DREAM_EMERGENT_IDX if num_channels > DREAM_EMERGENT_IDX else 4
            vec[idx] += 1.0
            continue
        idx = lookup.get(s)
        if idx is None and "#" in s:
            idx = lookup.get(s.split("#", 1)[0])
        if idx is not None and 0 <= idx < num_channels:
            vec[idx] += 1.0
    tot = float(vec.sum())
    if tot > 0.0:
        vec /= tot
    else:
        vec[0] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Shared Data Contracts across Items 1, 4, 5, 7
# ---------------------------------------------------------------------------
@dataclass
class LayerPhysicalStats:
    """Pure objective physical statistics for one image layer (hue & luminance strictly decoupled)."""

    pixel_share: float = 0.0
    chromatic_palette: list[str] = field(default_factory=list)
    warm_cool_index: float = 0.0
    mean_chroma: float = 0.0
    mean_luminance: float = 50.0
    p10_luminance: float = 20.0
    p50_luminance: float = 50.0
    p90_luminance: float = 80.0
    dark_share: float = 0.0
    bright_share: float = 0.0
    edge_sharpness: float = 0.0
    fine_grain_rms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayeredOuterSkinPacket:
    """Complete 4-layer objective physical skin measurement (zero style words)."""

    has_subject: bool
    subject_confidence: float
    subject_area_share: float
    subject_bbox_norm: tuple[float, float, float, float] | None  # (x0, y0, x1, y1) in [0, 1]
    figure_ground_luma_contrast: float
    unobstructed_rate: float
    occlusion_alert: bool
    layers: dict[str, dict[str, Any]]  # keys: subject, foreground, midground, background

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModuleContract:
    """Unified domain-general ABI for Item 5 programmatic multi-scale assembly."""

    id: str
    domain: str  # "canvas" | "svg" | "three" | "pixel"
    role: str  # "subject" | "environment" | "materials_fx" | "ui_hud"
    units: str  # "normalized" | "pixel" | "world" | "tile"
    bounds: list[float]  # [x, y, w, h, depth]
    origin: list[float]  # [x, y, z]
    pivot: list[float]  # [x, y, z]
    mount: str  # "scene" | "camera" | "stage" | parent-id
    layer: int = 0
    clock: str = "shared"
    code: str = ""
    params_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
