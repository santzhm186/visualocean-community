"""VisualOcean V6.0 — Pillar 1: Dual-Channel 3D Perceptual Decomposer & Physical Sensors.

Front-end perceptual pre-processor placed BEFORE the VisualOcean sensory eyes:
  1. Channel B (`facebook/mask2former-swin-large-ade-panoptic`): 150-class Things+Stuff panoptic segmentation.
  2. Channel A (`facebook/sam2.1-hiera-small`): residual + sparse-grid class-agnostic mask proposals.
  3. 3-Tier Cross-Validation Fusion:
       - Tier-H    (IoU >= 0.50): high confidence (w=1.0), crisp SAM2 boundary + Channel B wholeness.
       - Tier-Part (IoM >= 0.78): sub-parts contained in parent object, auto-linked via parent_entity_id.
       - Tier-L    (A-only/B-only): low initial confidence (w=0.35-0.45); OOV recurring objects self-promote.
  4. Diffusion-Distilled 1-Step Physical Sensors (parse-time ONLY, zero style contamination):
       - `prs-eth/marigold-normals-v1-1`: surface normals -> locks ground/wall planes & object orientation.
       - `prs-eth/marigold-iid-appearance-v1-1`: PBR Albedo, Roughness, Metallicity -> 1:1 Three.js material.
  5. Existing VisualOcean Eyes (reused on GPU):
       - `Depth-Anything-V2-Small` (`SpaceEye`): affinely calibrated against ground-plane perspective into 3D Z.
       - `DINOv2 ViT-S/14` (`SubjectEye`): saliency + mask-pooled 384d per-object shape vectors.
       - `SigLIP2` (`SemanticEye`): batched context-padded 768d per-object semantic vectors.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from v5.contracts import bootstrap_alpha10_paths
from v5.layered_skin import _box3x3, _rgb_u8_to_lab, _sobel_mag, _unpad_saliency_grid

from .camera_geometry import calibrate_camera_and_3d_fields
from .contracts_v6 import (
    CAMERA_FRAME_DIM,
    ENTITY_OPTICAL_DIM,
    ENTITY_SEM_DIM,
    ENTITY_SHAPE_DIM,
    TIER_CONFIDENCE_WEIGHT,
    TIER_H,
    TIER_L_GEO,
    TIER_L_SEM,
    TIER_PART,
    V6_DEPTH_REPO,
    V6_IID_APPEARANCE_REPO,
    V6_NORMALS_REPO,
    V6_PANOPTIC_REPO,
    V6_SAM2_REPO,
    V6_SIGLIP2_REPO,
    get_hf_revision,
)
from .security import open_image_rgb_safe

bootstrap_alpha10_paths()

# ADE20K physical ground-plane & stuff class keywords (strictly objective physical nouns)
_GROUND_KEYWORDS: tuple[str, ...] = (
    "floor", "road", "sidewalk", "earth", "grass", "path", "runway", "sand",
    "dirt", "field", "rug", "carpet", "ground", "land", "pavement",
)
_STUFF_KEYWORDS: tuple[str, ...] = (
    "wall", "sky", "floor", "tree", "ceiling", "road", "grass", "sidewalk",
    "earth", "mountain", "water", "sea", "field", "rock", "river", "hill",
    "sand", "snow", "path", "runway", "lake", "waterfall", "land", "dirt",
    "building", "house", "skyscraper", "bridge", "fence", "railing", "stairs",
)
_SKY_KEYWORDS: tuple[str, ...] = ("sky", "ceiling")


def _label_matches(label: str | None, keywords: tuple[str, ...]) -> bool:
    if not label:
        return False
    low = label.lower()
    return any(k in low for k in keywords)


def _resize_mask_bool(mask: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    if mask.shape == (h, w):
        return mask.astype(bool)
    pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    return np.asarray(pil.resize((w, h), Image.Resampling.NEAREST)) > 127


def _letterbox_square(im: Image.Image, side: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Pad RGB image to square (side, side) preserving exact aspect ratio; returns (padded_im, (x0, y0, x1, y1))."""
    ow, oh = im.size
    scale = min(side / max(1, ow), side / max(1, oh))
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (side, side), (124, 116, 104))
    x0 = (side - nw) // 2
    y0 = (side - nh) // 2
    canvas.paste(resized, (x0, y0))
    return canvas, (x0, y0, x0 + nw, y0 + nh)


def _crop_unpad_hw(arr: np.ndarray, box_px: tuple[int, int, int, int], pad_side: int) -> np.ndarray:
    """Unpad a square (H, W, ...) map back to the active image box."""
    h, w = arr.shape[:2]
    x0 = max(0, int(round(box_px[0] / pad_side * w)))
    y0 = max(0, int(round(box_px[1] / pad_side * h)))
    x1 = min(w, max(x0 + 1, int(round(box_px[2] / pad_side * w))))
    y1 = min(h, max(y0 + 1, int(round(box_px[3] / pad_side * h))))
    return arr[y0:y1, x0:x1]


def _resize_rgb_f32(arr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    if arr.shape[:2] == (h, w):
        return arr.astype(np.float32)
    u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB" if arr.ndim == 3 else "L")
    res = np.asarray(pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return res


def _mask_iou_matrix(masks_a: np.ndarray, masks_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU between boolean masks A (Na, H, W) and B (Nb, H, W)."""
    if masks_a.shape[0] == 0 or masks_b.shape[0] == 0:
        return np.zeros((masks_a.shape[0], masks_b.shape[0]), dtype=np.float32)
    fa = masks_a.reshape(masks_a.shape[0], -1).astype(np.float32)
    fb = masks_b.reshape(masks_b.shape[0], -1).astype(np.float32)
    inter = fa @ fb.T
    area_a = fa.sum(axis=1, keepdims=True)
    area_b = fb.sum(axis=1, keepdims=True).T
    union = np.maximum(area_a + area_b - inter, 1.0)
    return (inter / union).astype(np.float32)


def _nms_masks(masks: np.ndarray, scores: np.ndarray, iou_thr: float = 0.78) -> tuple[np.ndarray, np.ndarray]:
    """Greedy IoU NMS for binary masks (N, H, W)."""
    if masks.shape[0] <= 1:
        return masks, scores
    order = np.argsort(-scores)
    flat = masks[order].reshape(masks.shape[0], -1).astype(np.float32)
    areas = flat.sum(axis=1)
    keep: list[int] = []
    for idx in range(len(order)):
        if areas[idx] < 4:
            continue
        if keep:
            prev = flat[keep]
            inter = prev @ flat[idx]
            union = np.maximum(areas[keep] + areas[idx] - inter, 1.0)
            if float((inter / union).max()) >= iou_thr:
                continue
        keep.append(idx)
    sel = order[keep]
    return masks[sel], scores[sel]


def _extract_entity_color_and_pbr(
    mask: np.ndarray,
    rgb_u8: np.ndarray,
    y_luma: np.ndarray,
    a_star: np.ndarray,
    b_star: np.ndarray,
    chroma: np.ndarray,
    grad_mag: np.ndarray,
    highpass: np.ndarray,
    albedo_rgb: np.ndarray,
    roughness_map: np.ndarray,
    metallic_map: np.ndarray,
    nrm_world: np.ndarray,
    world_xyz: np.ndarray,
    disp_map: np.ndarray,
) -> dict[str, Any]:
    """Compute decoupled CIELAB color + Marigold PBR material + shape + 3D bounds for one mask."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    n_px = int(ys.size)
    area_share = float(n_px) / float(h * w)

    # 2D bbox, centroid, contour compactness & orientation
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    bbox_norm = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
    centroid_2d = [round(float(xs.mean()) / w, 4), round(float(ys.mean()) / h, 4)]
    aspect_2d = round(float(bw) / float(bh), 3)
    solidity = round(float(np.clip(n_px / float(bw * bh), 0.0, 1.0)), 3)

    # Principal 2D axis orientation via covariance of mask coordinates
    if n_px >= 6:
        dx = xs.astype(np.float32) - float(xs.mean())
        dy = ys.astype(np.float32) - float(ys.mean())
        cov_xx = float(np.mean(dx * dx))
        cov_yy = float(np.mean(dy * dy))
        cov_xy = float(np.mean(dx * dy))
        orient_deg = round(float(0.5 * math.degrees(math.atan2(2.0 * cov_xy, cov_xx - cov_yy))), 1)
    else:
        orient_deg = 0.0

    # 3D gravity-aligned world position & bounding volume (robust trimmed percentiles resist boundary bleed!)
    pts = world_xyz[mask]  # (N, 3)
    p10_xyz = np.percentile(pts, 10, axis=0)
    p50_xyz = np.percentile(pts, 50, axis=0)
    p90_xyz = np.percentile(pts, 90, axis=0)
    pos_3d = [round(float(v), 3) for v in p50_xyz]
    size_3d = [
        round(float(max(0.05, p90_xyz[0] - p10_xyz[0])), 3),
        round(float(max(0.05, p90_xyz[1] - p10_xyz[1])), 3),
        round(float(max(0.05, p90_xyz[2] - p10_xyz[2])), 3),
    ]
    # Contact state: ground-touching if bottom Y <= 0.25 H_cam, far background if Z > 16 H_cam
    y_bot = float(p10_xyz[1])
    z_med = float(p50_xyz[2])
    if z_med > 16.0:
        contact_state = "far_bg"
    elif y_bot <= 0.28:
        contact_state = "on_ground"
    else:
        contact_state = "elevated"

    # Color (decoupled CIELAB)
    y_m = y_luma[mask]
    a_m = a_star[mask]
    b_m = b_star[mask]
    c_m = chroma[mask]
    rgb_m = rgb_u8[mask]
    p10_l, p50_l, p90_l = [round(float(v), 1) for v in np.percentile(y_m, [10, 50, 90])]
    mean_c = round(float(c_m.mean()), 2)
    wc = round(float(np.mean((b_m + 0.5 * a_m) / 45.0)), 3)
    edge_s = round(float(grad_mag[mask].mean()), 4)
    grain = round(float(np.std(highpass[mask])), 4)

    # Chromatic palette (top 3 hue bins)
    chrom_sel = (c_m >= 6.0) & (y_m >= 8.0) & (y_m <= 96.0)
    palette: list[str] = []
    if int(chrom_sel.sum()) >= 4:
        sel_rgb = rgb_m[chrom_sel]
        weights = 0.45 + 0.55 * np.minimum(c_m[chrom_sel] / 24.0, 1.0)
        q = np.clip((sel_rgb // 24) * 24 + 12, 0, 255)
        packed = (q[:, 0].astype(np.int32) << 16) | (q[:, 1].astype(np.int32) << 8) | q[:, 2].astype(np.int32)
        uniq, inv = np.unique(packed, return_inverse=True)
        w_bins = np.bincount(inv, weights=weights)
        for idx in np.argsort(-w_bins)[:3]:
            code = int(uniq[idx])
            palette.append(f"#{(code >> 16) & 255:02x}{(code >> 8) & 255:02x}{code & 255:02x}")
    else:
        med_rgb = np.median(rgb_m, axis=0).astype(int)
        palette.append(f"#{med_rgb[0]:02x}{med_rgb[1]:02x}{med_rgb[2]:02x}")

    # Material (Marigold-IID PBR: Albedo, Roughness, Metallicity + World Normal + Derived Emissive/Translucency)
    alb_m = albedo_rgb[mask]  # (N, 3) in [0, 1]
    alb_mean = [round(float(v), 3) for v in alb_m.mean(axis=0)]
    alb_luma = 0.2126 * alb_m[:, 0] + 0.7152 * alb_m[:, 1] + 0.0722 * alb_m[:, 2]
    rough_val = round(float(np.clip(np.median(roughness_map[mask]), 0.0, 1.0)), 3)
    metal_val = round(float(np.clip(np.median(metallic_map[mask]), 0.0, 1.0)), 3)

    # Emissive physics: pixels significantly brighter than scene median & exceeding diffuse albedo ceiling
    global_luma_med = float(np.median(y_luma))
    obs_luma_u = y_m / 100.0
    excess_over_albedo = float(np.percentile(np.maximum(0.0, obs_luma_u - 0.80 * alb_luma), 85))
    surround_contrast = max(0.0, (p90_l - global_luma_med) / 60.0)
    high_luma_frac = float((y_m >= 72.0).mean())
    emissive_val = round(
        float(np.clip(0.45 * excess_over_albedo * 2.2 + 0.35 * surround_contrast * high_luma_frac * 2.0 + 0.20 * max(0.0, (p90_l - 75.0) / 25.0), 0.0, 1.0)),
        3,
    )

    # Translucency / glass cue: low roughness + elevated interior depth variance relative to size
    d_m = disp_map[mask]
    d_iqr = float(np.percentile(d_m, 85) - np.percentile(d_m, 15))
    trans_val = round(float(np.clip((1.0 - rough_val) * 0.55 * min(1.0, d_iqr / 0.18), 0.0, 1.0)), 3)

    # World normal mean inside mask
    nw_m = nrm_world[mask].mean(axis=0)
    nw_norm = float(np.linalg.norm(nw_m))
    if nw_norm > 1e-6:
        nw_m = nw_m / nw_norm
    normal_world_mean = [round(float(v), 3) for v in nw_m]

    # Compact 24-dim normalized optical/material/geometry summary vector for Entity Ocean clustering
    opt_vec = np.array(
        [
            alb_mean[0], alb_mean[1], alb_mean[2],
            p10_l / 100.0, p50_l / 100.0, p90_l / 100.0,
            min(1.0, mean_c / 60.0),
            float(np.clip(wc, -1.0, 1.0)) * 0.5 + 0.5,
            rough_val, metal_val, emissive_val, trans_val,
            normal_world_mean[0] * 0.5 + 0.5,
            normal_world_mean[1] * 0.5 + 0.5,
            normal_world_mean[2] * 0.5 + 0.5,
            min(1.0, edge_s * 5.0),
            min(1.0, grain * 12.0),
            min(1.0, math.log1p(aspect_2d) / 2.5),
            solidity,
            min(1.0, math.sqrt(area_share)),
            min(1.0, math.log1p(size_3d[0]) / 2.5),
            min(1.0, math.log1p(size_3d[1]) / 2.5),
            min(1.0, math.log1p(size_3d[2]) / 2.5),
            1.0 if contact_state == "on_ground" else (0.5 if contact_state == "elevated" else 0.0),
        ],
        dtype=np.float32,
    )

    return {
        "area_share": round(area_share, 4),
        "bbox_norm": bbox_norm,
        "centroid_2d": centroid_2d,
        "pos_3d_abs": pos_3d,
        "size_3d": size_3d,
        "contact_state": contact_state,
        "chromatic_palette": palette,
        "luma_p10_p50_p90": [p10_l, p50_l, p90_l],
        "mean_chroma": mean_c,
        "warm_cool_index": wc,
        "aspect_2d": aspect_2d,
        "solidity": solidity,
        "orientation_deg": orient_deg,
        "albedo_rgb": alb_mean,
        "roughness": rough_val,
        "metallic": metal_val,
        "emissive": emissive_val,
        "translucent": trans_val,
        "normal_mean_world": normal_world_mean,
        "edge_sharpness": edge_s,
        "fine_grain_rms": grain,
        "optical_vec": opt_vec,
    }


class V6Perceptual3DEngine:
    """GPU-accelerated V6 Front-End: 3D Coordinate System + Dual-Channel Entities + Marigold Normal/PBR."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        marigold_res: int = 384,
        work_size: tuple[int, int] = (160, 120),
        max_entities: int = 36,
        sparse_grid_side: int = 10,
        load_marigold: bool = True,
        load_sam2: bool = True,
        load_panoptic: bool = True,
        load_eyes: bool = True,
    ) -> None:
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.marigold_res = int(marigold_res)
        self.work_size = work_size
        self.max_entities = int(max_entities)
        self.sparse_grid_side = int(sparse_grid_side)
        self._offline = any(
            os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )

        self.panoptic_proc = None
        self.panoptic_model = None
        self.panoptic_id2label: dict[int, str] = {}

        self.sam2_proc = None
        self.sam2_model = None

        self.normals_pipe = None
        self.iid_pipe = None

        self.depth_proc = None
        self.depth_model = None
        self.dinov2_model = None
        self.siglip_proc = None
        self.siglip_model = None
        self.siglip_mean: np.ndarray | None = None

        if load_panoptic:
            self._load_panoptic()
        if load_sam2:
            self._load_sam2()
        if load_marigold:
            self._load_marigold()
        if load_eyes:
            self._load_eyes()

    def _hf_kwargs(self, repo_id: str, *, with_dtype: bool = False, prefer_dtype_arg: bool = True) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "local_files_only": self._offline,
            "trust_remote_code": False,
        }
        rev = get_hf_revision(repo_id)
        if rev is not None:
            kw["revision"] = rev
        if with_dtype:
            kw["dtype" if prefer_dtype_arg else "torch_dtype"] = self.dtype
        return kw

    @staticmethod
    def _prefer_modern_dtype_arg(pkg_name: str) -> bool:
        try:
            mod = __import__(pkg_name)
            parts = tuple(int(x) for x in str(getattr(mod, "__version__", "0.0")).split(".")[:2] if x.isdigit())
            if pkg_name == "transformers":
                return parts >= (4, 56)
            if pkg_name == "diffusers":
                return parts >= (0, 36)
        except Exception:
            pass
        return False

    def _load_panoptic(self) -> None:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        use_dtype = self._prefer_modern_dtype_arg("transformers")
        self.panoptic_proc = AutoImageProcessor.from_pretrained(
            V6_PANOPTIC_REPO, **self._hf_kwargs(V6_PANOPTIC_REPO)
        )
        self.panoptic_model = (
            Mask2FormerForUniversalSegmentation.from_pretrained(
                V6_PANOPTIC_REPO, **self._hf_kwargs(V6_PANOPTIC_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
            )
            .to(self.device)
            .eval()
        )
        self.panoptic_id2label = {int(k): str(v) for k, v in self.panoptic_model.config.id2label.items()}

    def _load_sam2(self) -> None:
        from transformers import Sam2Model, Sam2Processor

        use_dtype = self._prefer_modern_dtype_arg("transformers")
        self.sam2_proc = Sam2Processor.from_pretrained(V6_SAM2_REPO, **self._hf_kwargs(V6_SAM2_REPO))
        self.sam2_model = (
            Sam2Model.from_pretrained(
                V6_SAM2_REPO, **self._hf_kwargs(V6_SAM2_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
            )
            .to(self.device)
            .eval()
        )

    def _load_marigold(self) -> None:
        from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline

        use_dtype = self._prefer_modern_dtype_arg("diffusers")
        n_kw = self._hf_kwargs(V6_NORMALS_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
        i_kw = self._hf_kwargs(V6_IID_APPEARANCE_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
        if self.dtype == torch.float16:
            n_kw["variant"] = "fp16"
            i_kw["variant"] = "fp16"

        self.normals_pipe = MarigoldNormalsPipeline.from_pretrained(
            V6_NORMALS_REPO,
            **n_kw,
        ).to(self.device)
        self.normals_pipe.set_progress_bar_config(disable=True)

        self.iid_pipe = MarigoldIntrinsicsPipeline.from_pretrained(
            V6_IID_APPEARANCE_REPO,
            **i_kw,
        ).to(self.device)
        self.iid_pipe.set_progress_bar_config(disable=True)

        # Precompute empty_text_embedding once and free both CLIP text_encoders (~1.36 GB VRAM saved, zero slowdown!)
        with torch.inference_mode():
            for pipe in (self.normals_pipe, self.iid_pipe):
                if getattr(pipe, "empty_text_embedding", None) is None and getattr(pipe, "text_encoder", None) is not None:
                    tids = pipe.tokenizer(
                        "",
                        padding="do_not_pad",
                        max_length=pipe.tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    ).input_ids.to(self.device)
                    pipe.empty_text_embedding = pipe.text_encoder(tids)[0].detach()
                pipe.text_encoder = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _load_eyes(self) -> None:
        import timm
        from transformers import AutoImageProcessor, AutoModel, AutoModelForDepthEstimation, AutoProcessor

        use_dtype = self._prefer_modern_dtype_arg("transformers")
        self.depth_proc = AutoImageProcessor.from_pretrained(
            V6_DEPTH_REPO, **self._hf_kwargs(V6_DEPTH_REPO)
        )
        self.depth_model = (
            AutoModelForDepthEstimation.from_pretrained(
                V6_DEPTH_REPO, **self._hf_kwargs(V6_DEPTH_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
            )
            .to(self.device)
            .eval()
        )

        self.dinov2_model = (
            timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
            .to(self.device, dtype=self.dtype)
            .eval()
        )

        self.siglip_proc = AutoProcessor.from_pretrained(
            V6_SIGLIP2_REPO, **self._hf_kwargs(V6_SIGLIP2_REPO)
        )
        self.siglip_model = (
            AutoModel.from_pretrained(
                V6_SIGLIP2_REPO, **self._hf_kwargs(V6_SIGLIP2_REPO, with_dtype=True, prefer_dtype_arg=use_dtype)
            )
            .to(self.device)
            .eval()
        )
        # Load frozen SigLIP2 centering mean so entity semantics align 100% with V5/V6 global semantic_eye!
        _repo_root = Path(__file__).resolve().parent.parent
        for cand in (
            _repo_root / "phase4" / "corpora" / "frozen_semantic_eye_means_p2.npz",
            _repo_root / "code" / "phase4" / "corpora" / "frozen_semantic_eye_means_p2.npz",
        ):
            if cand.exists():
                npz = np.load(cand)
                for key in ("mu_img", "semantic_mean", "image_mean", "mean", "vis_mean"):
                    if key in npz:
                        self.siglip_mean = np.asarray(npz[key], dtype=np.float32)
                        break
                break

    def unload(self) -> None:
        """Release GPU VRAM cleanly (important before running local Strata LLM)."""
        for attr in ("panoptic_model", "sam2_model", "normals_pipe", "iid_pipe", "depth_model", "dinov2_model", "siglip_model"):
            setattr(self, attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Batched GPU Sensor Primitives
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _run_panoptic_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        w_out, h_out = self.work_size
        inputs = self.panoptic_proc(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        outputs = self.panoptic_model(**inputs)
        results = self.panoptic_proc.post_process_panoptic_segmentation(
            outputs,
            threshold=0.45,
            mask_threshold=0.45,
            overlap_mask_area_threshold=0.4,
            target_sizes=[(h_out, w_out)] * len(images),
        )
        parsed = []
        for res in results:
            seg = res["segmentation"].cpu().numpy().astype(np.int32)
            infos = []
            for info in res["segments_info"]:
                sid = int(info["id"])
                lid = int(info["label_id"])
                lbl = self.panoptic_id2label.get(lid, f"cls_{lid}")
                m = seg == sid
                area = float(m.mean())
                if area < 0.0020:
                    continue
                infos.append(
                    {
                        "seg_id": sid,
                        "label_id": lid,
                        "label": lbl,
                        "score": float(info.get("score", 0.7)),
                        "mask": m,
                        "area_share": area,
                        "is_ground": _label_matches(lbl, _GROUND_KEYWORDS),
                        "is_stuff": _label_matches(lbl, _STUFF_KEYWORDS),
                        "is_sky": _label_matches(lbl, _SKY_KEYWORDS),
                    }
                )
            parsed.append({"seg_map": seg, "segments": infos})
        return parsed

    @torch.inference_mode()
    def _run_depth_batch(self, images: list[Image.Image]) -> list[np.ndarray]:
        w_out, h_out = self.work_size
        pad_side = 518
        padded_imgs, boxes = zip(*(_letterbox_square(im, pad_side) for im in images))
        inputs = self.depth_proc(images=list(padded_imgs), return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        pred = self.depth_model(**inputs).predicted_depth.float().cpu().numpy()  # (B, H', W')
        out = []
        for i in range(pred.shape[0]):
            unp = _crop_unpad_hw(pred[i], boxes[i], pad_side)
            lo, hi = float(np.percentile(unp, 1)), float(np.percentile(unp, 99))
            d_u8 = np.clip((unp - lo) / max(hi - lo, 1e-5) * 255.0, 0.0, 255.0).astype(np.uint8)
            d_norm = np.asarray(Image.fromarray(d_u8, mode="L").resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            out.append(d_norm)
        return out

    @torch.inference_mode()
    def _run_marigold_batch(self, images: list[Image.Image]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Run 1-step Marigold Normals & 1-step Marigold IID Appearance (Albedo + Roughness + Metallic)."""
        w_out, h_out = self.work_size
        bs = len(images)
        pad_side = self.marigold_res
        padded_imgs, boxes = zip(*(_letterbox_square(im, pad_side) for im in images))
        p_list = list(padded_imgs)

        n_out = self.normals_pipe(
            p_list,
            num_inference_steps=1,
            ensemble_size=1,
            processing_resolution=pad_side,
            match_input_resolution=False,
            batch_size=bs,
            output_type="np",
        ).prediction  # (B, H, W, 3) in [-1, 1]

        iid_out = self.iid_pipe(
            p_list,
            num_inference_steps=1,
            ensemble_size=1,
            processing_resolution=pad_side,
            match_input_resolution=False,
            batch_size=bs,
            output_type="np",
        ).prediction  # diffusers returns (bs * 2, H, W, 3) -> reshape to (bs, 2, H, W, 3)

        if iid_out.ndim == 4 and iid_out.shape[0] == bs * 2:
            iid_arr = iid_out.reshape(bs, 2, iid_out.shape[1], iid_out.shape[2], 3)
        elif iid_out.ndim == 5:
            iid_arr = iid_out
        else:
            iid_arr = iid_out.reshape(bs, -1, iid_out.shape[-3], iid_out.shape[-2], 3)

        normals_list, albedo_list, rough_list, metal_list = [], [], [], []
        for i in range(bs):
            n_i = _crop_unpad_hw(np.asarray(n_out[i], dtype=np.float32), boxes[i], pad_side)
            n_u8 = np.clip((n_i * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
            n_res = np.asarray(Image.fromarray(n_u8, mode="RGB").resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1.0
            n_res /= np.maximum(np.linalg.norm(n_res, axis=-1, keepdims=True), 1e-6)
            normals_list.append(n_res.astype(np.float32))

            alb_unp = _crop_unpad_hw(np.clip(iid_arr[i, 0], 0.0, 1.0), boxes[i], pad_side)
            mat_unp = _crop_unpad_hw(np.clip(iid_arr[i, 1], 0.0, 1.0), boxes[i], pad_side)
            alb = _resize_rgb_f32(alb_unp, (w_out, h_out))
            mat = _resize_rgb_f32(mat_unp, (w_out, h_out))
            albedo_list.append(alb)
            rough_list.append(mat[..., 0].astype(np.float32))
            metal_list.append(mat[..., 1].astype(np.float32))
        return normals_list, albedo_list, rough_list, metal_list

    @torch.inference_mode()
    def _run_dinov2_batch(self, images: list[Image.Image]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Extract DINOv2 ViT-S/14 patch feature grids (H_w, W_w, 384) & CLS saliency maps (H_w, W_w)."""
        w_out, h_out = self.work_size
        tensors = []
        orig_sizes = []
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        for im in images:
            orig_sizes.append(im.size)
            padded = ImageOps.pad(im, (518, 518), color=(124, 116, 104))
            px = torch.from_numpy(np.array(padded)).permute(2, 0, 1).contiguous().float().div_(255.0)
            tensors.append((px - mean) / std)
        batch_t = torch.stack(tensors, dim=0).to(self.device, dtype=self.dtype)
        feats = self.dinov2_model.forward_features(batch_t).float()  # (B, 1+1369, 384)
        cls_toks = feats[:, 0, :]
        patch_toks = feats[:, 1:, :]
        side = int(math.isqrt(patch_toks.shape[1]))

        out = []
        for i, (ow, oh) in enumerate(orig_sizes):
            cls_n = cls_toks[i] / (cls_toks[i].norm() + 1e-8)
            pt = patch_toks[i]
            pt_n = pt / (pt.norm(dim=-1, keepdim=True) + 1e-8)
            raw_cos = torch.clamp(pt_n @ cls_n, min=0.0).cpu().numpy().reshape(side, side)
            unpad_sal = _unpad_saliency_grid(raw_cos, ow, oh, target_size=518)
            lo, hi = float(unpad_sal.min()), float(unpad_sal.max())
            norm_sal = np.clip((unpad_sal - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
            sal_hw = np.asarray(
                Image.fromarray((norm_sal * 255).astype(np.uint8), mode="L").resize((w_out, h_out), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0

            # Unpad patch feature grid similarly
            pt_grid = pt_n.view(side, side, -1).permute(2, 0, 1)  # (384, side, side)
            scale = min(518.0 / max(1, ow), 518.0 / max(1, oh))
            nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
            px0 = max(0, int(math.floor(((518.0 - nw) * 0.5) / 518.0 * side)))
            px1 = min(side, int(math.ceil(((518.0 + nw) * 0.5) / 518.0 * side)))
            py0 = max(0, int(math.floor(((518.0 - nh) * 0.5) / 518.0 * side)))
            py1 = min(side, int(math.ceil(((518.0 + nh) * 0.5) / 518.0 * side)))
            if px1 > px0 and py1 > py0:
                pt_crop = pt_grid[:, py0:py1, px0:px1]
            else:
                pt_crop = pt_grid
            # Resize patch grid to (h_out//2, w_out//2) for super-fast mask pooling
            pt_small = F.interpolate(pt_crop.unsqueeze(0), size=(h_out, w_out), mode="bilinear", align_corners=False)[0]
            pt_hwc = pt_small.permute(1, 2, 0).cpu().numpy().astype(np.float32)  # (H, W, 384)
            out.append((pt_hwc, sal_hw))
        return out

    @torch.inference_mode()
    def _run_sam2_residual(self, im: Image.Image, panoptic_segs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Channel A: Residual + Sparse-Grid SAM2.1-Small mask proposals (fast ~120-200ms/img)."""
        w_out, h_out = self.work_size
        ow, oh = im.size

        # 1. Encode image ONCE (SAM2 processor resizes directly to 1024x1024)
        enc_in = self.sam2_proc(images=im, return_tensors="pt")
        px = enc_in["pixel_values"].to(self.device, dtype=self.dtype)
        sam_h, sam_w = int(px.shape[-2]), int(px.shape[-1])
        img_embs = self.sam2_model.get_image_embeddings(px)

        all_masks: list[np.ndarray] = []
        all_scores: list[float] = []

        # 2a. Box prompts from Channel B segments (scaled directly to SAM2 input grid — zero redundant CPU resize!)
        boxes = []
        for seg in panoptic_segs[:28]:
            ys, xs = np.nonzero(seg["mask"])
            if ys.size < 4:
                continue
            bx0 = float(xs.min()) / w_out * sam_w
            by0 = float(ys.min()) / h_out * sam_h
            bx1 = float(xs.max() + 1) / w_out * sam_w
            by1 = float(ys.max() + 1) / h_out * sam_h
            if bx1 > bx0 + 2 and by1 > by0 + 2:
                boxes.append([bx0, by0, bx1, by1])

        if boxes:
            box_t = torch.tensor([boxes], dtype=self.dtype, device=self.device)  # (1, Nb, 4)
            out_b = self.sam2_model(
                image_embeddings=img_embs,
                input_boxes=box_t,
                multimask_output=False,
            )
            low_m = out_b.pred_masks[0, :, 0]  # (Nb, Hm, Wm)
            ious = out_b.iou_scores[0, :, 0].float().cpu().numpy()
            m_up = F.interpolate(low_m.unsqueeze(1).float(), size=(h_out, w_out), mode="bilinear", align_corners=False).squeeze(1)
            m_bin = (m_up > 0.0).cpu().numpy()
            for j in range(m_bin.shape[0]):
                area = float(m_bin[j].mean())
                if 0.0020 <= area <= 0.85 and float(ious[j]) >= 0.55:
                    all_masks.append(m_bin[j])
                    all_scores.append(float(ious[j]))

        # 2b. Sparse grid point prompts in ONE GPU tensor pass (zero redundant CPU resize!)
        g = self.sparse_grid_side
        gx = np.linspace(0.06, 0.94, g) * sam_w
        gy = np.linspace(0.06, 0.94, g) * sam_h
        pts = [[[float(x), float(y)]] for y in gy for x in gx]  # (g*g, 1, 2)
        lbls = [[1] for _ in pts]

        for start in range(0, len(pts), 64):
            chunk_pts = pts[start : start + 64]
            chunk_lbls = lbls[start : start + 64]
            pts_t = torch.tensor([chunk_pts], dtype=self.dtype, device=self.device)
            lbl_t = torch.tensor([chunk_lbls], dtype=torch.long, device=self.device)
            out_p = self.sam2_model(
                image_embeddings=img_embs,
                input_points=pts_t,
                input_labels=lbl_t,
                multimask_output=True,
            )
            # pred_masks: (1, Np, 3, Hm, Wm), iou_scores: (1, Np, 3)
            pm = out_p.pred_masks[0]  # (Np, 3, Hm, Wm)
            sc = out_p.iou_scores[0].float().cpu().numpy()  # (Np, 3)
            np_c, n_m, hm, wm = pm.shape
            m_up = F.interpolate(pm.reshape(np_c * n_m, 1, hm, wm).float(), size=(h_out, w_out), mode="bilinear", align_corners=False)
            m_bin = (m_up.reshape(np_c, n_m, h_out, w_out) > 0.0).cpu().numpy()
            for pi in range(np_c):
                # Keep best whole-object mask and best tighter part mask if high IoU
                order_k = np.argsort(-sc[pi])
                for k in order_k[:2]:
                    sv = float(sc[pi, k])
                    if sv < 0.72:
                        continue
                    mb = m_bin[pi, k]
                    area = float(mb.mean())
                    if 0.0022 <= area <= 0.65:
                        all_masks.append(mb)
                        all_scores.append(sv)

        if not all_masks:
            return np.zeros((0, h_out, w_out), dtype=bool), np.zeros((0,), dtype=np.float32)

        m_arr = np.stack(all_masks, axis=0)
        s_arr = np.asarray(all_scores, dtype=np.float32)
        return _nms_masks(m_arr, s_arr, iou_thr=0.78)

    @torch.inference_mode()
    def _encode_entity_siglip_batch(self, im: Image.Image, masks: list[np.ndarray]) -> np.ndarray:
        """Batched SigLIP2 768d encoding of context-padded softly-masked entity crops."""
        if not masks:
            return np.zeros((0, ENTITY_SEM_DIM), dtype=np.float32)
        w_out, h_out = self.work_size
        rgb_full = np.asarray(im, dtype=np.uint8)
        fh, fw, _ = rgb_full.shape

        crops: list[Image.Image] = []
        for m in masks:
            ys, xs = np.nonzero(m)
            if ys.size < 2:
                crops.append(im.resize((224, 224), Image.Resampling.BILINEAR))
                continue
            x0, x1 = xs.min() / w_out, (xs.max() + 1) / w_out
            y0, y1 = ys.min() / h_out, (ys.max() + 1) / h_out
            bw, bh = max(0.02, x1 - x0), max(0.02, y1 - y0)
            # 18% context padding so small objects retain spatial context
            px0 = max(0, int(round((x0 - 0.18 * bw) * fw)))
            py0 = max(0, int(round((y0 - 0.18 * bh) * fh)))
            px1 = min(fw, int(round((x1 + 0.18 * bw) * fw)))
            py1 = min(fh, int(round((y1 + 0.18 * bh) * fh)))
            if px1 <= px0 + 2 or py1 <= py0 + 2:
                crops.append(im.resize((224, 224), Image.Resampling.BILINEAR))
                continue
            crop_arr = rgb_full[py0:py1, px0:px1].copy()
            # Gently dim background outside mask (keep 38% context visibility, avoids harsh black edges)
            m_full = _resize_mask_bool(m, (fw, fh))[py0:py1, px0:px1]
            bg = ~m_full
            if bg.any():
                crop_arr[bg] = (crop_arr[bg].astype(np.float32) * 0.38 + 42.0).astype(np.uint8)
            crops.append(Image.fromarray(crop_arr, mode="RGB"))

        vecs_all = []
        for start in range(0, len(crops), 48):
            chunk = crops[start : start + 48]
            inputs = self.siglip_proc(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
            feats = self.siglip_model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "pooler_output", getattr(feats, "image_embeds", feats[0]))
            feats = feats.float()
            feats = F.normalize(feats, p=2, dim=-1)
            arr = feats.cpu().numpy().astype(np.float32)
            if self.siglip_mean is not None and self.siglip_mean.shape[-1] == arr.shape[-1]:
                arr = arr - self.siglip_mean[None, :]
                arr /= np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
            vecs_all.append(arr)
        return np.concatenate(vecs_all, axis=0)

    # ------------------------------------------------------------------
    # Dual-Channel Fusion & Full 3D Scene Packet Assembly
    # ------------------------------------------------------------------
    def _fuse_dual_channel_entities(
        self,
        panoptic_segs: list[dict[str, Any]],
        sam_masks: np.ndarray,
        sam_scores: np.ndarray,
        sal_map: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Fuse Channel A (SAM2) & Channel B (Mask2Former) into Tier-H / Tier-Part / Tier-L entities."""
        b_masks = (
            np.stack([s["mask"] for s in panoptic_segs], axis=0)
            if panoptic_segs
            else np.zeros((0, self.work_size[1], self.work_size[0]), dtype=bool)
        )
        iou_mat = _mask_iou_matrix(sam_masks, b_masks)  # (Na, Nb)
        matched_sam: set[int] = set()
        entities: list[dict[str, Any]] = []
        b_idx_to_eid: dict[int, int] = {}

        # 1. Match Channel B segments against Channel A (SAM2) -> Tier-H vs Tier-L_SEM
        for j, seg in enumerate(panoptic_segs):
            best_i = int(np.argmax(iou_mat[:, j])) if sam_masks.shape[0] > 0 else -1
            best_iou = float(iou_mat[best_i, j]) if best_i >= 0 else 0.0
            eid = len(entities)
            b_idx_to_eid[j] = eid
            if best_i >= 0 and best_iou >= 0.48:
                matched_sam.add(best_i)
                # Use crisp SAM2 mask for things; keep panoptic mask for broad stuff if SAM2 missed chunks
                chosen_mask = sam_masks[best_i] if (not seg["is_stuff"] or best_iou >= 0.65) else seg["mask"]
                conf = float(np.clip(0.75 + 0.25 * best_iou, 0.75, 1.0))
                entities.append(
                    {
                        "entity_id": eid,
                        "tier": TIER_H,
                        "confidence": round(conf, 3),
                        "mask": chosen_mask,
                        "is_stuff": bool(seg["is_stuff"]),
                        "is_sky": bool(seg["is_sky"]),
                        "is_ground": bool(seg["is_ground"]),
                        "parent_entity_id": None,
                        "panoptic_label_id": int(seg["label_id"]),
                        "panoptic_label": str(seg["label"]),
                        "sal_mean": float(sal_map[chosen_mask].mean()) if chosen_mask.any() else 0.0,
                    }
                )
            else:
                conf = float(np.clip(TIER_CONFIDENCE_WEIGHT[TIER_L_SEM] * seg["score"], 0.20, 0.55))
                entities.append(
                    {
                        "entity_id": eid,
                        "tier": TIER_L_SEM,
                        "confidence": round(conf, 3),
                        "mask": seg["mask"],
                        "is_stuff": bool(seg["is_stuff"]),
                        "is_sky": bool(seg["is_sky"]),
                        "is_ground": bool(seg["is_ground"]),
                        "parent_entity_id": None,
                        "panoptic_label_id": int(seg["label_id"]),
                        "panoptic_label": str(seg["label"]),
                        "sal_mean": float(sal_map[seg["mask"]].mean()) if seg["mask"].any() else 0.0,
                    }
                )

        # 2. Unmatched SAM2 masks -> Tier-Part (contained inside a Channel B parent) vs Tier-L_GEO (novel OOV!)
        if sam_masks.shape[0] > 0:
            sam_flat = sam_masks.reshape(sam_masks.shape[0], -1).astype(np.float32)
            sam_areas = np.maximum(sam_flat.sum(axis=1), 1.0)
            b_flat = b_masks.reshape(b_masks.shape[0], -1).astype(np.float32) if b_masks.shape[0] > 0 else None
            b_areas = b_flat.sum(axis=1) if b_flat is not None else None

            for i in range(sam_masks.shape[0]):
                if i in matched_sam:
                    continue
                m = sam_masks[i]
                area = float(m.mean())
                if area < 0.0025 or area > 0.60:
                    continue
                sal_m = float(sal_map[m].mean())
                parent_eid: int | None = None
                tier = TIER_L_GEO
                conf = float(np.clip(TIER_CONFIDENCE_WEIGHT[TIER_L_GEO] * float(sam_scores[i]), 0.22, 0.45))

                if b_flat is not None and b_flat.shape[0] > 0:
                    inter = b_flat @ sam_flat[i]
                    iom = inter / sam_areas[i]  # Fraction of SAM2 mask inside each Channel B mask
                    # Look for smallest containing parent (most specific structural parent!)
                    cand_parents = [
                        j for j in range(len(panoptic_segs))
                        if float(iom[j]) >= 0.78
                        and float(sam_areas[i]) <= 0.68 * float(b_areas[j])
                        and not panoptic_segs[j]["is_sky"]
                    ]
                    if cand_parents:
                        best_p = min(cand_parents, key=lambda j: float(b_areas[j]))
                        parent_eid = b_idx_to_eid[best_p]
                        tier = TIER_PART
                        conf = float(np.clip(TIER_CONFIDENCE_WEIGHT[TIER_PART] * float(sam_scores[i]), 0.50, 0.82))

                entities.append(
                    {
                        "entity_id": len(entities),
                        "tier": tier,
                        "confidence": round(conf, 3),
                        "mask": m,
                        "is_stuff": False,
                        "is_sky": False,
                        "is_ground": False,
                        "parent_entity_id": parent_eid,
                        "panoptic_label_id": None,
                        "panoptic_label": None,
                        "sal_mean": sal_m,
                    }
                )

        # 3. Rank & cap to `max_entities` while preserving parent references cleanly
        if len(entities) > self.max_entities:
            def _prio(e: dict[str, Any]) -> float:
                tw = {TIER_H: 3.0, TIER_PART: 2.0, TIER_L_SEM: 1.4, TIER_L_GEO: 1.2}[e["tier"]]
                return tw + 1.5 * e["sal_mean"] + 0.8 * math.sqrt(float(e["mask"].mean()))

            ranked = sorted(entities, key=_prio, reverse=True)
            kept = ranked[: self.max_entities]
            kept_ids = {e["entity_id"] for e in kept}
            # Ensure referenced parents are kept
            for e in list(kept):
                pid = e["parent_entity_id"]
                if pid is not None and pid not in kept_ids:
                    e["parent_entity_id"] = None
            # Re-index cleanly 0..K-1
            old_to_new = {e["entity_id"]: idx for idx, e in enumerate(kept)}
            for idx, e in enumerate(kept):
                e["entity_id"] = idx
                if e["parent_entity_id"] is not None:
                    e["parent_entity_id"] = old_to_new.get(e["parent_entity_id"])
            entities = kept

        return entities

    def parse_batch(self, image_paths: list[Path | str]) -> list[dict[str, Any]]:
        """Parse a batch of images into complete V6 Single-Image 3D Scene Packets."""
        w_out, h_out = self.work_size
        pil_imgs: list[Image.Image] = []
        raw_imgs: list[Image.Image] = []
        for p in image_paths:
            pil_rgb = open_image_rgb_safe(p, exif_transpose=True)
            with Image.open(p) as im0:
                raw_imgs.append(im0.copy())
            pil_imgs.append(pil_rgb)

        # Run batched GPU models
        panoptic_batch = self._run_panoptic_batch(pil_imgs)
        depth_batch = self._run_depth_batch(pil_imgs)
        normals_batch, albedo_batch, rough_batch, metal_batch = self._run_marigold_batch(pil_imgs)
        dino_batch = self._run_dinov2_batch(pil_imgs)

        packets: list[dict[str, Any]] = []
        for idx, (im, im_raw) in enumerate(zip(pil_imgs, raw_imgs)):
            pan = panoptic_batch[idx]
            disp = depth_batch[idx]
            nrm_cam = normals_batch[idx]
            alb = albedo_batch[idx]
            rough = rough_batch[idx]
            metal = metal_batch[idx]
            dino_grid, sal_map = dino_batch[idx]

            # Build combined panoptic ground mask for 3D camera calibration
            g_mask = np.zeros((h_out, w_out), dtype=bool)
            for seg in pan["segments"]:
                if seg["is_ground"]:
                    g_mask |= seg["mask"]

            cal, world_xyz, nrm_world = calibrate_camera_and_3d_fields(
                im_raw,
                disp,
                normal_cam=nrm_cam,
                panoptic_ground_mask=g_mask if g_mask.any() else None,
                work_size=self.work_size,
            )

            # Channel A: SAM2 residual + sparse grid
            sam_masks, sam_scores = self._run_sam2_residual(im, pan["segments"])

            # Dual-channel fusion
            fused = self._fuse_dual_channel_entities(pan["segments"], sam_masks, sam_scores, sal_map)

            # Precompute Lab / luma / edge / grain maps once on work grid
            rgb_u8 = np.asarray(im.resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.uint8)
            rgb_f = rgb_u8.astype(np.float64) / 255.0
            y_luma = (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]) * 100.0
            _, a_star, b_star = _rgb_u8_to_lab(rgb_u8)
            chroma = np.hypot(a_star, b_star)
            y_unit = y_luma / 100.0
            grad_mag = _sobel_mag(y_unit)
            highpass = y_unit - _box3x3(y_unit)

            # Batched SigLIP2 semantic embeddings for all fused entities
            sem_vecs = self._encode_entity_siglip_batch(im, [e["mask"] for e in fused])

            # Extract 5D attributes & DINOv2 mask-pooled shape vectors per entity
            ent_records: list[dict[str, Any]] = []
            shape_vecs: list[np.ndarray] = []
            opt_vecs: list[np.ndarray] = []

            for k, e in enumerate(fused):
                m = e["mask"]
                attrs = _extract_entity_color_and_pbr(
                    m, rgb_u8, y_luma, a_star, b_star, chroma, grad_mag, highpass,
                    alb, rough, metal, nrm_world, world_xyz, disp,
                )
                opt_vecs.append(attrs.pop("optical_vec"))

                # DINOv2 mask-pooled 384d shape vector
                sv = dino_grid[m].mean(axis=0) if m.any() else np.zeros(ENTITY_SHAPE_DIM, dtype=np.float32)
                sn = float(np.linalg.norm(sv))
                if sn > 1e-8:
                    sv = sv / sn
                shape_vecs.append(sv.astype(np.float32))

                rec = {
                    "entity_id": e["entity_id"],
                    "tier": e["tier"],
                    "confidence": e["confidence"],
                    "is_subject": False,
                    "is_stuff": e["is_stuff"],
                    "is_sky": e["is_sky"],
                    "is_ground": e["is_ground"],
                    "parent_entity_id": e["parent_entity_id"],
                    "panoptic_label_id": e["panoptic_label_id"],
                    "panoptic_label": e["panoptic_label"],
                    "sal_mean": round(float(e["sal_mean"]), 4),
                    **attrs,
                }
                ent_records.append(rec)

            # Select Primary Subject (non-sky, non-ground preferred; fallback to virtual visual center)
            sub_idx: int | None = None
            best_sub_score = -1.0
            for k, rec in enumerate(ent_records):
                if rec["is_sky"] or rec["is_ground"]:
                    continue
                if rec["tier"] == TIER_PART:
                    continue
                cx, cy = rec["centroid_2d"]
                c_dist = math.hypot(cx - 0.5, cy - 0.5)
                c_w = max(0.0, 1.0 - c_dist * 1.4)
                area = rec["area_share"]
                area_w = 1.0 if 0.03 <= area <= 0.45 else max(0.2, 1.0 - abs(area - 0.22) * 1.8)
                thing_w = 1.0 if not rec["is_stuff"] else 0.55
                sc = 0.48 * rec["sal_mean"] + 0.22 * c_w + 0.15 * area_w + 0.15 * thing_w
                if sc > best_sub_score:
                    best_sub_score = sc
                    sub_idx = k

            if sub_idx is not None:
                ent_records[sub_idx]["is_subject"] = True
                sub_pos = np.asarray(ent_records[sub_idx]["pos_3d_abs"], dtype=np.float32)
                sub_size = np.asarray(ent_records[sub_idx]["size_3d"], dtype=np.float32)
                has_sub = True
            else:
                # Virtual anchor at scene midground visual center
                sub_pos = np.median(world_xyz.reshape(-1, 3), axis=0).astype(np.float32)
                sub_size = np.array([1.0, 1.0, 1.0], dtype=np.float32)
                has_sub = False

            sub_scale = float(max(0.35, max(float(sub_size[0]), float(sub_size[1]))))

            # Assign Subject-Relative 3D coordinates + Local Structural Parent Attachment
            for k, rec in enumerate(ent_records):
                p_k = np.asarray(rec["pos_3d_abs"], dtype=np.float32)
                s_k = np.asarray(rec["size_3d"], dtype=np.float32)
                rel_s = (p_k - sub_pos) / sub_scale
                scl_s = s_k / np.maximum(sub_size, 0.15)
                rec["rel_to_subject"] = [round(float(v), 3) for v in rel_s]
                rec["scale_to_subject"] = [round(float(np.clip(v, 0.05, 20.0)), 3) for v in scl_s]

                # If non-ground elevated object has no containing parent, find nearest physically adjacent parent!
                pid = rec["parent_entity_id"]
                if pid is None and rec["contact_state"] == "elevated" and not rec["is_sky"] and not rec["is_subject"]:
                    best_pid = None
                    best_d = 1e9
                    for j, cand in enumerate(ent_records):
                        if j == k or cand["is_sky"] or cand["tier"] == TIER_PART:
                            continue
                        p_j = np.asarray(cand["pos_3d_abs"], dtype=np.float32)
                        s_j = np.asarray(cand["size_3d"], dtype=np.float32)
                        # Prefer larger or grounded parent close in 3D space
                        reach = max(0.8, 1.5 * float(max(s_k.max(), s_j.max())))
                        d3 = float(np.linalg.norm(p_k - p_j))
                        if d3 < reach and d3 < best_d and cand["area_share"] >= 0.7 * rec["area_share"]:
                            best_d = d3
                            best_pid = j
                    pid = best_pid
                    rec["parent_entity_id"] = pid

                if pid is not None and 0 <= pid < len(ent_records):
                    p_par = np.asarray(ent_records[pid]["pos_3d_abs"], dtype=np.float32)
                    s_par = np.asarray(ent_records[pid]["size_3d"], dtype=np.float32)
                    par_scale = float(max(0.30, max(float(s_par[0]), float(s_par[1]))))
                    rec["rel_to_parent"] = [round(float(v), 3) for v in ((p_k - p_par) / par_scale)]
                    rec["scale_to_parent"] = [round(float(np.clip(v, 0.05, 15.0)), 3) for v in (s_k / np.maximum(s_par, 0.15))]
                else:
                    rec["rel_to_parent"] = None
                    rec["scale_to_parent"] = None

            # Global scene-level optical summary (island-embedded replacement for SQLite stats!)
            scene_luma = [round(float(v), 1) for v in np.percentile(y_luma, [10, 50, 90])]
            scene_luma_ext = [round(float(v), 1) for v in np.percentile(y_luma, [2, 99])]
            scene_summary = {
                "mean_luminance": round(float(y_luma.mean()), 1),
                "luma_p10_p50_p90": scene_luma,
                "luma_p02_p99": scene_luma_ext,
                "mean_chroma": round(float(chroma.mean()), 2),
                "warm_cool_index": round(float(np.mean((b_star + 0.5 * a_star) / 45.0)), 3),
                "roughness_mean": round(float(rough.mean()), 3),
                "metallic_mean": round(float(metal.mean()), 3),
                "emissive_share": round(float(sum(r["area_share"] for r in ent_records if r["emissive"] >= 0.45)), 4),
                "edge_sharpness": round(float(grad_mag.mean()), 4),
                "fine_grain_rms": round(float(np.std(highpass)), 4),
            }

            # Compact 12D camera+subject framing vector for Level 1 Scene Ocean
            cam_vec = np.array(
                [
                    math.radians(cal.fov_x_deg),
                    cal.horizon_y_norm,
                    math.radians(cal.pitch_deg),
                    math.radians(cal.roll_deg),
                    cal.z_confidence,
                    float(sub_pos[0]), float(sub_pos[1]), float(sub_pos[2]),
                    float(sub_size[0]), float(sub_size[1]), float(sub_size[2]),
                    1.0 if has_sub else 0.0,
                ],
                dtype=np.float32,
            )

            packets.append(
                {
                    "camera": cal.to_dict(),
                    "camera_vec": cam_vec,
                    "scene_summary": scene_summary,
                    "has_subject": has_sub,
                    "subject_entity_id": sub_idx,
                    "subject_pos_3d": [round(float(v), 3) for v in sub_pos],
                    "subject_size_3d": [round(float(v), 3) for v in sub_size],
                    "entities": ent_records,
                    "entity_sem_fp16": sem_vecs.astype(np.float16) if len(ent_records) else np.zeros((0, ENTITY_SEM_DIM), dtype=np.float16),
                    "entity_shape_fp16": np.stack(shape_vecs, axis=0).astype(np.float16) if shape_vecs else np.zeros((0, ENTITY_SHAPE_DIM), dtype=np.float16),
                    "entity_optical_fp16": np.stack(opt_vecs, axis=0).astype(np.float16) if opt_vecs else np.zeros((0, ENTITY_OPTICAL_DIM), dtype=np.float16),
                }
            )
        return packets
