"""VisualOcean V6.0 — Shared Contracts, Paths, 3D Coordinate & Entity Schemas.

Design Invariants:
  1. Zero edits to Alpha 1.0 frozen core (5/5 SHA-256 verified) and Alpha 1.1 V5 baselines.
  2. Write-Once, Drop Pixels: character bundles carry ZERO raw images and ZERO SQLite refs.
  3. Diffusion-distilled weights (Marigold Normals & IID Appearance) run STRICTLY as neutral
     parse-time physical sensors — NEVER inside character memory or B-chain weights.
  4. Multimodal 3D Spatial Density Field: every `(anchor, target)` spatial relation is stored
     as a multi-peak distribution (spatial islands), NEVER collapsed into a single average.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any

from v5.contracts import (
    ALPHA10_CODE_DIR,
    ALPHA10_ROOT,
    ALPHA11_OUTPUTS_DIR,
    ALPHA11_ROOT,
    DEFAULT_MANIFEST_JSONL,
    DEFAULT_SQLITE_DB,
    DREAM_EMERGENT_IDX,
    NVME_CACHE_DIR,
    NVME_ROOT,
    V5_EYE_DIMS,
    V5_EYE_NAMES,
    V5_NUM_SOURCE_MEDIA,
    V5_SEMANTIC_ACTUATOR_EYES,
    V5_SOURCE_MEDIA,
    V5_SOURCE_MEDIUM_TO_IDX,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)

V6_VERSION = "v6.0_3d_spatial_ocean"

ALPHA11_V6_DIR = ALPHA11_ROOT / "v6"
_data_root = (
    Path.home() / ".visualocean"
    if ALPHA11_ROOT.name in {"site-packages", "dist-packages"}
    else ALPHA11_ROOT
)
ALPHA11_CHARS_V6_DIR = Path(
    os.environ.get("VISUALOCEAN_CHARS_V6_DIR") or (_data_root / "characters_v6")
).expanduser()
ALPHA11_OUTPUTS_V6_DIR = ALPHA11_OUTPUTS_DIR / "v6_build"

V6_CACHE_DIR = NVME_ROOT / "_v6_3d_entity_cache"
V6_HF_CACHE_DIR = NVME_ROOT / "_v6_hf_models"

# Default V6 parse-time physical & dual-channel sensor repos (all ungated)
V6_SIGLIP2_REPO = "google/siglip2-base-patch16-224"
V6_DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"
V6_SAM2_REPO = "facebook/sam2.1-hiera-small"
V6_PANOPTIC_REPO = "facebook/mask2former-swin-large-ade-panoptic"
V6_NORMALS_REPO = "prs-eth/marigold-normals-v1-1"
V6_IID_APPEARANCE_REPO = "prs-eth/marigold-iid-appearance-v1-1"

# Optional commit-SHA revision pins for external Hugging Face downloads (override via VISUALOCEAN_HF_REVISION_<KEY>).
HF_MODEL_REVISIONS: dict[str, str | None] = {
    V6_SIGLIP2_REPO: None,
    V6_DEPTH_REPO: None,
    V6_SAM2_REPO: None,
    V6_PANOPTIC_REPO: None,
    V6_NORMALS_REPO: None,
    V6_IID_APPEARANCE_REPO: None,
}
_HF_REV_ENV_KEYS: dict[str, str] = {
    V6_SIGLIP2_REPO: "VISUALOCEAN_HF_REVISION_SIGLIP2",
    V6_DEPTH_REPO: "VISUALOCEAN_HF_REVISION_DEPTH",
    V6_SAM2_REPO: "VISUALOCEAN_HF_REVISION_SAM2",
    V6_PANOPTIC_REPO: "VISUALOCEAN_HF_REVISION_MASK2FORMER",
    V6_NORMALS_REPO: "VISUALOCEAN_HF_REVISION_MARIGOLD_NORMALS",
    V6_IID_APPEARANCE_REPO: "VISUALOCEAN_HF_REVISION_MARIGOLD_IID",
}


def get_hf_revision(repo_id: str) -> str | None:
    """Return a pinned Hugging Face revision SHA for `repo_id` when configured."""
    env_key = _HF_REV_ENV_KEYS.get(repo_id)
    if env_key:
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return HF_MODEL_REVISIONS.get(repo_id)

# Entity confidence tiers & ingestion weights
TIER_H = "tier_h"          # Channel A (SAM2) ∩ Channel B (Panoptic) overlap (IoU >= 0.55)
TIER_PART = "tier_part"    # Channel A sub-mask contained inside Tier-H parent (IoM >= 0.80)
TIER_L_GEO = "tier_l_geo"  # Channel A only (OOV / stylized / reflection / puddle / noren)
TIER_L_SEM = "tier_l_sem"  # Channel B only (weak / distant boundary)

TIER_CONFIDENCE_WEIGHT: dict[str, float] = {
    TIER_H: 1.00,
    TIER_PART: 0.75,
    TIER_L_SEM: 0.45,
    TIER_L_GEO: 0.35,
}

# Entity prototype sub-vector dimensions (compact fp16 in bundle)
ENTITY_SEM_DIM = 768       # SigLIP2 local masked/context-padded semantic embedding
ENTITY_SHAPE_DIM = 384     # DINOv2 ViT-S/14 mask-pooled shape embedding
ENTITY_OPTICAL_DIM = 24    # Decoupled CIELAB + PBR (albedo/roughness/metallic/emissive/normal/geom)
CAMERA_FRAME_DIM = 12      # [fov_x_rad, horizon_y, pitch_rad, roll_rad, z_conf, sub_x, sub_y, sub_z, sub_w, sub_h, sub_d, has_sub]


@dataclass
class Camera3DCalibration:
    """Per-image camera intrinsics & gravity-aligned world coordinate calibration."""

    width: int
    height: int
    focal_px: float
    focal_35mm_est: float
    fov_x_deg: float
    horizon_y_norm: float       # 0=top, 1=bottom
    pitch_deg: float            # positive = looking up, negative = looking down
    roll_deg: float
    calibration_source: str     # "exif+vp_normal" | "vp+normal" | "normal_ground" | "depth_prior"
    z_confidence: float         # [0.25, 1.0]
    ground_normal_cam: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    depth_affine_a: float = 1.0
    depth_affine_b: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Entity5DRecord:
    """Single recognized entity in an image with 5D attributes (Semantic, Color, Shape, Material, 3D Space)."""

    entity_id: int
    tier: str                           # tier_h | tier_part | tier_l_geo | tier_l_sem
    confidence: float                   # [0.0, 1.0]
    is_subject: bool = False
    is_stuff: bool = False
    parent_entity_id: int | None = None
    panoptic_label_id: int | None = None
    panoptic_label: str | None = None   # Objective physical noun from Channel B (None for Tier-L geo)

    # 2D image-plane support
    area_share: float = 0.0
    bbox_norm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])  # [x0, y0, x1, y1]
    centroid_2d: list[float] = field(default_factory=lambda: [0.5, 0.5])

    # 3D Gravity-Aligned World Coordinates (in normalized camera eye-height units H_cam = 1.0)
    pos_3d_abs: list[float] = field(default_factory=lambda: [0.0, 0.0, 3.0])      # [X, Y, Z]
    size_3d: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])         # [W, H, D]
    contact_state: str = "elevated"     # "on_ground" | "elevated" | "far_bg"

    # Relative 3D coordinates (Subject-relative backbone + Local Parent supplement)
    rel_to_subject: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # [dX/S, dY/S, dZ/S]
    scale_to_subject: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    rel_to_parent: list[float] | None = None
    scale_to_parent: list[float] | None = None

    # Color (strictly hue/luminance decoupled CIELAB)
    chromatic_palette: list[str] = field(default_factory=list)
    luma_p10_p50_p90: list[float] = field(default_factory=lambda: [20.0, 50.0, 80.0])
    mean_chroma: float = 0.0
    warm_cool_index: float = 0.0

    # Shape (2D contour + 3D proportions)
    aspect_2d: float = 1.0
    solidity: float = 1.0
    orientation_deg: float = 0.0

    # Material (Marigold-IID PBR + Marigold Normal + Derived Optical Physics)
    albedo_rgb: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])      # [0, 1]^3
    roughness: float = 0.5              # [0, 1] (0=mirror/wet, 1=matte)
    metallic: float = 0.0               # [0, 1]
    emissive: float = 0.0               # [0, 1]
    translucent: float = 0.0            # [0, 1]
    normal_mean_world: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    edge_sharpness: float = 0.0
    fine_grain_rms: float = 0.0

    def to_meta_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_v6_dirs() -> None:
    """Create V6 directories cleanly without touching Alpha 1.0 or V5 directories."""
    for p in (ALPHA11_V6_DIR, ALPHA11_CHARS_V6_DIR, ALPHA11_OUTPUTS_V6_DIR, V6_CACHE_DIR, V6_HF_CACHE_DIR):
        p.mkdir(parents=True, exist_ok=True)
