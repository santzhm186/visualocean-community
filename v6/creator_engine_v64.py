"""VisualOcean V6.4 — 6-Step Creator Engine with Resumable Buffer Pool & Strictly Audited Freeze.

Architecture (`docs/V6.4_CREATOR_ENGINE_ARCHITECTURE.md`):
  1. Strict 6-step Creator Order with REAL causal dependencies between steps:
       01_theme -> 02_scope (spontaneous medium + explicit confidence fallback weights)
       -> 03_composition (geometry-only 3D camera [ZERO color/HDR] + P9 2D bands)
       -> 04_objects (uses 03 camera projection + exact kind=0/2 spatial units, NO kind=1)
       -> 05_forms_details (subject eye + SAM2.1 silhouette + P6 kind=1 parts + PBR + entropy)
       -> 06a_lighting (consumes 05 greybox form profile + 02 P7 fallback weights; BEFORE color)
       -> 06b_color (consumes 06a lighting -> analytical apparent lit Lab + OKLCH tokens; LAST)
  2. Dual product modes sharing ONE isomorphic frozen impression schema:
       - `standard`: single forward pass (0 critique rounds) -> `quality_status="not_critiqued"`.
       - `pro`: cumulative local revisions driven by `ScopeCritiqueEngine` + mandatory read-only
         final critique (`critique_final.json`) bound to final step hashes ->
         `quality_status="passed"` or `"accepted_with_unresolved"`.
  3. First-Principles Red Lines:
       - ZERO edits to Alpha 1.0 frozen core (5/5 SHA-256 verified).
       - ZERO frontend keyword pool-cutting & ZERO weak-label blacklist interception.
       - Policy-consistent lossless index (`index_policy="full"` default).
       - Graceful full-fidelity adaptation for V6.2, V6.3, and V6.4 bundles.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Callable

import numpy as np

from v5.contracts import assert_frozen_core_intact

from .bchain_v6 import V6UnifiedMemoryTransformer
from .blueprint_v6 import V6SealedEngine, build_hdr_scene_profile, detect_physical_hdr_cues
from .buffer_pool import ThinkingBufferPool, verify_frozen_session
from .bundle_io import SAFE_BCHAIN_TENSORS
from .contracts_v6 import ALPHA11_CHARS_V6_DIR
from .creator_critique import ScopeCritiqueEngine, resolve_background_lit_labs
from .design_tokens import derive_semantic_tokens
from .ocean_v6 import VisualOceanV6
from .security import sanitize_label, sanitize_palette
from .spatial_field import project_scene_ctx
from .v64_ocean_loader import (
    SpontaneousMediumField,
    V64SceneExtensions,
    V64SevenEyeIndex,
    apply_lighting_to_albedo_lab,
    delta_e_lab,
    hex_to_lab,
    lab_to_hex,
    rgb01_to_hex,
    unit_f32,
)

# Pure software/CLI/version/UI-control boilerplate stripping (zero visual taxonomy or pool routing!)
_PATH_OR_FLAG_RE = re.compile(
    r'("?[A-Za-z]:\\[^"）)\n]+"?|--[a-zA-Z0-9_-]+(?:\s+\S+)?|\bproject\.godot\b|\bv?\d+\.\d+(?:\.\d+)?\b)',
    re.IGNORECASE,
)
# ASCII boundaries allow engine names next to Han text, but not inside Latin words.
_CODE_BOILERPLATE_RE = re.compile(
    r"(?:\b(?:using|in|with)\s+|使用\s*)?\b(?:Godot|GDScript|Three\.js|Unity|Unreal(?:\s+Engine)?)"
    r"(?:\s+v?\d+)?\b|\b(?:WASD|Esc|project\.godot)\b|\b[\w.-]+\.exe\b",
    re.IGNORECASE | re.ASCII,
)
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
_SUB_SPLIT_RE = re.compile(r"[、，,：:（）()]+")
_CONJUNCTION_SPLIT_RE = re.compile(r"(?<=\S)(?:以及|和|与|或)(?=\S)|\s+(?:以及|和|与|或)\s+")
_STANDALONE_NON_VISUAL = frozenset({
    "fps", "3d", "2d", "hud", "ui",
    "菜单系统", "主菜单", "暂停菜单", "退出", "开始游戏", "操作说明", "重新开始",
    "返回主菜单", "通关胜利", "战败结束条件", "单关波次", "目标推进", "射击反馈",
    "受击反馈", "自动换弹", "冷却恢复机制", "完整 3d 关卡", "当前目录",
    # Ambiguous terms are boilerplate only as entire labels, never substrings of compounds.
    "按键", "编译", "报错", "目录", "路径", "退出游戏", "波次", "得分", "结算", "验证",
    "不依赖", "下载素材", "生命值", "护甲值", "冷却", "换弹", "备弹",
    "切换武器", "战败结束", "生命属性", "反馈", "移动行为", "要求",
    "明确区分", "实时显示", "单页", "网页版", "关卡场地", "3d 关卡", "3d关卡", "核心场景", "元素",
    # English software/control/UI-logic boilerplate equivalents (zero visual taxonomy)
    "controls", "restart", "resume", "quit", "reload", "cooldown",
    "with", "using", "including", "containing",
})
_ENGINEERING_PHRASE_RE = re.compile(
    r"(?:"
    r"\b(?:wasd(?:\s+movement)?|mouse\s+(?:look|aim|control|input|cursor|sensitivity)|"
    r"keyboard\s+(?:control|input|shortcut)s?|space\s+jump|keybinds?|scoreboard|"
    r"(?:main|pause|start|options?)\s+menu|game\s+over|"
    r"win\s+(?:and|&|/)\s+lose\s+conditions?|(?:win|lose|victory|defeat)\s+conditions?|"
    r"(?:wave(?:/objective)?|objective)\s+progression|auto[\s-]+reload|"
    r"cooldown\s+(?:timer|recovery|mechanic)|(?:hit|shooting|damage)\s+feedback|"
    r"complete\s+3d\s+level|headless\s+(?:mode|check|verify)|"
    r"command[\s-]+line|executable\s+file|ui\s+controls?|hud\s+overlay|control\s+scheme|"
    r"gameplay\s+(?:loop|mechanic|requirement)s?)\b"
    r")",
    re.IGNORECASE,
)
# Peel instruction wrappers before splitting conjunctions within them.
_ZH_INSTRUCTION_RE = re.compile(
    r"^(?:(?:在当前目录|创建|构建|功能与玩法要求|交付校验要求|游戏工程)\s*)+|"
    r"(?:游戏工程|移动与交战)$|"
    r"(?<!\S)(?:版本(?:\s*\d+)?|内置节点|程序化网格|命令行|可执行文件|脚本|"
    r"鼠标视角|鼠标控制|键盘控制|空格跳跃)(?!\S)"
)
_PREFIX_STRIP_RE = re.compile(
    r"^(?:包含|含有|在包含|在|带|带有|如|具备|拥有|单个|两种|所有|一个|一座|一片|一辆|一艘|一只|"
    r"with(?:\s+(?:a|an|the))?\s+|containing\s+|including\s+|a\s+|an\s+|the\s+|two\s+|single\s+)+",
    re.IGNORECASE,
)
_SUFFIX_STRIP_RE = re.compile(r"(?:的\s*3D\s*关卡场地中?|的|中|里)$")


def strip_cli_paths(text: str) -> str:
    """Remove literal file paths, CLI flags, and version numbers so SigLIP2 encodes the creative intent."""
    return re.sub(r"\s+", " ", _PATH_OR_FLAG_RE.sub(" ", text or "")).strip()


def extract_neutral_visual_cues(raw_prompt: str, *, max_cues: int = 8) -> list[str]:
    """Extract clean neutral visual phrases from raw Chinese/English prompts without translation or taxonomy."""
    text = strip_cli_paths(raw_prompt)
    if not text:
        return []

    cues: list[str] = []
    seen: set[str] = set()

    def _consider(candidate: str) -> None:
        if len(cues) >= max_cues:
            return
        p = re.sub(r"\s+", " ", candidate).strip(" -·•\"'“”")
        p = _PREFIX_STRIP_RE.sub("", p).strip()
        p = _SUFFIX_STRIP_RE.sub("", p).strip()
        # A single Han glyph can name a complete subject. Bound encoder
        # input like explicit subject hints without discarding longer cues.
        if not p or (len(p) == 1 and not re.match(r"[\u3400-\u9fff]", p)):
            return
        p = p[:40].rstrip()
        low = p.lower()
        if low in _STANDALONE_NON_VISUAL or low in seen:
            return
        seen.add(low)
        cues.append(p)

    for clause in _CLAUSE_SPLIT_RE.split(text):
        clause = clause.strip()
        if not clause:
            continue
        for part in _SUB_SPLIT_RE.split(clause):
            part = re.sub(r"^\d+[.)]\s*", "", part.strip())
            part = _ENGINEERING_PHRASE_RE.sub(" ", part)
            part = _CODE_BOILERPLATE_RE.sub(" ", part).strip()
            part = _ZH_INSTRUCTION_RE.sub(" ", part).strip()
            if not part:
                continue
            # Split compound lists like "包含地面、墙体掩体与高低结构的 3D 关卡" cleanly into concrete phrases
            subparts = _CONJUNCTION_SPLIT_RE.split(part)
            for sp in subparts:
                _consider(sp)
                if len(cues) >= max_cues:
                    return cues
    return cues


def project_3d_to_camera_2d(
    pos_3d: list[float],
    size_3d: list[float],
    cam_3d: dict[str, Any],
) -> dict[str, Any]:
    """Project a camera-relative 3D entity box through Step `03_composition`'s pinhole camera into [0,1] 2D coords.

    Space-eye `pos_3d` uses camera-relative gravity-aligned coordinates (+X right, +Y up relative to
    the horizon plane, +Z forward); `horizon_y_norm` already encodes camera pitch so `dy == 0` maps
    strictly onto the horizon line `v == horizon_y_norm`.
    """
    fov_deg = float(np.clip(cam_3d.get("fov_x_deg", 56.0), 25.0, 120.0))
    hy = float(np.clip(cam_3d.get("horizon_y_norm", 0.45), 0.05, 0.95))

    dx = float(pos_3d[0])
    dy = float(pos_3d[1])
    z_cam = max(0.35, float(pos_3d[2]))

    fx = 0.5 / max(1e-4, math.tan(math.radians(fov_deg * 0.5)))
    fy = fx * (16.0 / 9.0)

    u = 0.5 + (dx / z_cam) * fx
    v = hy - (dy / z_cam) * fy
    w_proj = min(1.0, (max(0.1, float(size_3d[0])) / z_cam) * fx)
    h_proj = min(1.0, (max(0.1, float(size_3d[1])) / z_cam) * fy)

    in_frustum = (-0.15 <= u <= 1.15) and (-0.15 <= v <= 1.15) and (z_cam > 0.35)
    return {
        "z_cam": round(z_cam, 3),
        "projected_2d_center": [round(u, 3), round(v, 3)],
        "projected_2d_bbox": [
            round(u - 0.5 * w_proj, 3),
            round(v - 0.5 * h_proj, 3),
            round(u + 0.5 * w_proj, 3),
            round(v + 0.5 * h_proj, 3),
        ],
        "in_camera_frustum": bool(in_frustum),
    }


def decode_spatial_peak_position(
    anchor_pos: list[float],
    anchor_size: list[float],
    peak: dict[str, Any],
) -> list[float]:
    """Decode target 3D world position strictly according to the peak's explicit `coord_frame`.

      - `world_absolute_delta` (`kind=2`): `anchor_pos + delta_xyz` (no scaling)
      - `subject_normalized` (`kind=0`) / `bchain_subject_normalized`:
        `anchor_pos + delta_xyz * max(0.35, max(anchor_size[0], anchor_size[1]))`
    """
    d_xyz = peak.get("delta_xyz") or peak.get("rel_xyz") or [0.0, 0.0, 0.0]
    cframe = str(peak.get("coord_frame") or "")
    if not cframe:
        rk = peak.get("rel_kind")
        if rk == 2:
            cframe = "world_absolute_delta"
        else:
            cframe = "subject_normalized"

    if cframe == "world_absolute_delta":
        scale = 1.0
    else:
        # Exact V6 `blueprint_v6.py:519` subject-normalized convention
        scale = max(0.35, max(float(anchor_size[0]), float(anchor_size[1])))

    return [
        round(float(anchor_pos[0]) + float(d_xyz[0]) * scale, 3),
        round(float(np.clip(float(anchor_pos[1]) + float(d_xyz[1]) * scale, -3.0, 6.0)), 3),
        round(max(0.4, float(anchor_pos[2]) + float(d_xyz[2]) * scale), 3),
    ]


class VisualOceanV64CreatorEngine:
    """Orchestrates the 6-step Creator Pipeline, Resumable Buffer Pool, Pro Critique Loop, and Freeze."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        encode_text_fn: Callable[[str], np.ndarray] | None = None,
        v6_engine: V6SealedEngine | None = None,
        device: str = "cpu",
        index_policy: str = "full",
        cache_root: Path | str | None = None,
        use_disk_cache: bool = False,
    ) -> None:
        assert_frozen_core_intact()
        self.bundle_dir = Path(bundle_dir).expanduser().resolve()
        self.character = self.bundle_dir.name
        self.device = device
        self.index_policy = index_policy

        t_init = perf_counter()
        if v6_engine is not None:
            self.v6_engine = v6_engine
        else:
            # Core V6 sealed engine (Level-1 scene ocean + B-Chain Transformer, strictly pickle-free)
            ocean = VisualOceanV6.load_portable_bundle(self.bundle_dir, allow_legacy_pickle=False)
            model = V6UnifiedMemoryTransformer.load_v6_checkpoint(
                self.bundle_dir / SAFE_BCHAIN_TENSORS, device=device
            )
            self.v6_engine = V6SealedEngine(ocean, model, device=device)

        # P7/P9 scene extensions (supports BOTH V6.4 `v63_scene_extensions.*` and V6.3 `v63_extensions.*`)
        self.scene_ext = V64SceneExtensions.load(self.bundle_dir)

        # Native V6.4 seven-eye entity index (policy-consistent lossless default)
        t_7e = perf_counter()
        self.seven_eye = V64SevenEyeIndex.load(
            self.bundle_dir,
            index_policy=index_policy,
            cache_root=cache_root,
            use_disk_cache=use_disk_cache,
        )
        self.timing_init = {
            "seven_eye_load_sec": round(perf_counter() - t_7e, 2),
            "total_engine_init_sec": round(perf_counter() - t_init, 2),
        }

        # Spontaneous medium field computed strictly from bundle's own Level-1 frame_counts[:4]
        self.medium_field = SpontaneousMediumField(self.v6_engine.ocean)

        self._encode_text_fn = encode_text_fn
        self._lazy_eyes = None
        self._text_cache: dict[str, np.ndarray] = {}

    def encode_text(self, text: str) -> np.ndarray:
        key = str(text).strip()
        if key not in self._text_cache:
            if self._encode_text_fn is not None:
                vec = self._encode_text_fn(key)
            else:
                if self._lazy_eyes is None:
                    from v5.visualocean_mcp import _Lazy7EyeSuite
                    self._lazy_eyes = _Lazy7EyeSuite(device=self.device)
                vec = self._lazy_eyes.encode_text(key)
            self._text_cache[key] = unit_f32(np.asarray(vec, dtype=np.float32))
        return self._text_cache[key]

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------
    def run_session(
        self,
        *,
        raw_prompt: str,
        session_dir: Path | str,
        mode: str = "pro",
        hdr_mode: str = "auto",
        subject_hints: list[str] | None = None,
        max_entities: int = 8,
        max_critique_rounds: int = 2,
        resume: bool = False,
    ) -> dict[str, Any]:
        """Execute strict 6-step creator pipeline, optional Pro critique loop + final audit, and freeze."""
        mode_norm = str(mode or "pro").strip().lower()
        if mode_norm not in ("standard", "pro"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'standard' or 'pro'")
        hdr_norm = str(hdr_mode or "auto").strip().lower()
        if hdr_norm not in ("auto", "on", "off"):
            hdr_norm = "auto"

        t0 = perf_counter()
        pool = ThinkingBufferPool(session_dir, allow_existing_unfrozen=resume)

        clean_prompt = strip_cli_paths(raw_prompt)
        theme_vec = self.encode_text(clean_prompt[:280])

        # ---- Forward pass (skips already committed steps cleanly when resuming an unfrozen pool) ----
        if pool.latest_revision_number("01_theme") == 0:
            step1 = self._run_step_01_theme(raw_prompt, theme_vec, subject_hints=subject_hints)
            # Apply the requested budget before freezing the scope, geometry, forms and colors.
            step1["extracted_cues"] = (step1.get("extracted_cues") or [])[:max(0, int(max_entities))]
            pool.write_step("01_theme", step1, reason="initial")

        if pool.latest_revision_number("02_scope") == 0:
            step2 = self._run_step_02_scope(raw_prompt, theme_vec, pool)
            pool.write_step("02_scope", step2, reason="initial")

        if pool.latest_revision_number("03_composition") == 0:
            step3 = self._run_step_03_composition(theme_vec, pool)
            pool.write_step("03_composition", step3, reason="initial")

        if pool.latest_revision_number("04_objects") == 0:
            step4 = self._run_step_04_objects(pool)
            pool.write_step("04_objects", step4, reason="initial")

        if pool.latest_revision_number("05_forms_details") == 0:
            step5 = self._run_step_05_forms_details(pool)
            pool.write_step("05_forms_details", step5, reason="initial")

        if pool.latest_revision_number("06a_lighting") == 0:
            self._active_hdr_mode = hdr_norm
            try:
                step6a = self._run_step_06a_lighting(raw_prompt, theme_vec, pool)
            finally:
                self._active_hdr_mode = "auto"
            pool.write_step("06a_lighting", step6a, reason="initial")

        if pool.latest_revision_number("06b_color") == 0:
            step6b = self._run_step_06b_color(pool)
            pool.write_step("06b_color", step6b, reason="initial")

        # ---- Pro Mode: Cumulative Local Critique Revisions + Mandatory Read-Only Final Audit ----
        if mode_norm == "pro":
            critic = ScopeCritiqueEngine()
            # Persistent cumulative revision state across rounds (prevents Round-2 reverting Round-1!)
            cum_peak_overrides: dict[str, int] = {}
            cum_entropy_overrides: dict[str, int] = {}
            cum_color_hex_overrides: dict[str, str] = {}

            for r_idx in range(1, max(0, int(max_critique_rounds)) + 1):
                crit = critic.evaluate(pool)
                pool.write_critique(r_idx, crit)
                if crit["all_clear"] or not crit["has_fixable_issues"]:
                    break
                changed = self._apply_local_revisions(
                    pool=pool,
                    critique=crit,
                    critique_round=r_idx,
                    raw_prompt=raw_prompt,
                    theme_vec=theme_vec,
                    hdr_mode=hdr_norm,
                    cum_peak_overrides=cum_peak_overrides,
                    cum_entropy_overrides=cum_entropy_overrides,
                    cum_color_hex_overrides=cum_color_hex_overrides,
                )
                if not changed:
                    break

            # Mandatory read-only final audit bound strictly to the exact final step hashes
            final_crit = critic.evaluate(pool)
            pool.write_final_critique(final_crit)

        # ---- Atomic Freeze & Strict Verification ----
        seven_eye = getattr(self, "seven_eye", None)
        scene_ext = getattr(self, "scene_ext", None)
        frozen_paths = pool.freeze(
            character=self.character,
            mode=mode_norm,
            raw_prompt=raw_prompt,
            extra_meta={
                "index_policy": getattr(self, "index_policy", getattr(seven_eye, "index_policy", "full")),
                "source_fingerprint": getattr(seven_eye, "source_fingerprint", ""),
                "has_v64_seven_eye": bool(getattr(seven_eye, "available", False)),
                "from_disk_cache": bool(
                    getattr(seven_eye, "from_disk_cache", getattr(seven_eye, "from_compact_cache", False))
                ),
                "cache_warnings": list(getattr(seven_eye, "cache_warnings", ())),
                "has_scene_extensions": bool(getattr(scene_ext, "available", False)),
                "scene_extensions_format": getattr(scene_ext, "source_format", "none"),
                "timing_init": dict(getattr(self, "timing_init", {})),
                "session_elapsed_sec": round(perf_counter() - t0, 2),
            },
        )
        verify = verify_frozen_session(pool.session_dir)
        return {
            "session_dir": str(pool.session_dir),
            "mode": mode_norm,
            "character": self.character,
            "quality_status": verify.get("quality_status"),
            "frozen_paths": {k: str(v) for k, v in frozen_paths.items()},
            "verify": verify,
            "elapsed_sec": round(perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------
    # Geometry-Only Camera Query (ZERO color eye, ZERO palette, ZERO HDR!)
    # ------------------------------------------------------------------
    def _query_camera_geometry_only(
        self,
        theme_vec: np.ndarray,
        p9_effective_weights: dict[str, float],
        ranked_islands: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate 3D camera intrinsics strictly from semantic + space geometry islands (ZERO color/HDR)."""
        oc = self.v6_engine.ocean
        weighted: list[tuple[dict[str, Any], float]] = []

        # 1. Semantic islands weighted directly by Step 02 confidence fallback weights
        if p9_effective_weights:
            for lid_s, w_val in p9_effective_weights.items():
                st = oc.island_stats.get(("semantic_eye", int(lid_s)))
                if st is not None and float(w_val) > 0.0:
                    weighted.append((st.to_dict(), float(w_val) * 0.72))
        if not weighted:
            for isl in ranked_islands[:3]:
                st = oc.island_stats.get(("semantic_eye", int(isl["lid"])))
                if st is not None:
                    weighted.append((st.to_dict(), max(0.05, float(isl["combined_score"]) + 0.3) * 0.72))

        # 2. Space eye geometry prior (never touches `color` eye!)
        sp_mat, sp_lids = self.v6_engine._l1_centers.get("space", (np.zeros((0, 1), dtype=np.float32), []))
        if sp_mat.shape[0] > 0:
            # Weight top-3 highest-mass space islands as physical framing geometry prior
            sp_stats = []
            for lid in sp_lids:
                st = oc.island_stats.get(("space", int(lid)))
                if st is not None:
                    sp_stats.append((float(getattr(st, "total_weight", 1.0)), st.to_dict()))
            sp_stats.sort(key=lambda x: -x[0])
            top_sp = sp_stats[:3]
            tot_sp = sum(w for w, _ in top_sp) + 1e-6
            for w, d in top_sp:
                weighted.append((d, (w / tot_sp) * 0.28))

        if not weighted:
            return {
                "fov_x_deg": 56.0,
                "horizon_y_norm": 0.45,
                "pitch_deg": -8.0,
                "camera_height_units": 1.0,
                "source": "default_geometry_prior",
                "coord_convention": "right_handed_gravity_aligned (+X right, +Y up, +Z forward, ground Y=0)",
            }

        w_sum = sum(w for _, w in weighted) + 1e-8
        fov = sum(float(d.get("fov_x_deg", 56.0)) * w for d, w in weighted) / w_sum
        hy = sum(float(d.get("horizon_y_norm", 0.45)) * w for d, w in weighted) / w_sum
        pitch = sum(float(d.get("pitch_deg", -10.0)) * w for d, w in weighted) / w_sum
        return {
            "fov_x_deg": round(float(np.clip(fov, 30.0, 110.0)), 1),
            "horizon_y_norm": round(float(np.clip(hy, 0.05, 0.95)), 3),
            "pitch_deg": round(float(np.clip(pitch, -45.0, 45.0)), 1),
            "camera_height_units": 1.0,
            "source": "geometry_only_semantic_and_space_islands",
            "coord_convention": "right_handed_gravity_aligned (+X right, +Y up, +Z forward, ground Y=0)",
        }

    # ------------------------------------------------------------------
    # Step Implementations (True Causal Data Chain)
    # ------------------------------------------------------------------
    def _run_step_01_theme(
        self,
        raw_prompt: str,
        theme_vec: np.ndarray,
        *,
        subject_hints: list[str] | None = None,
    ) -> dict[str, Any]:
        raw_islands = []
        for ilid, info in self.medium_field.islands.items():
            raw_cos = float(np.dot(theme_vec, info["center"]))
            raw_islands.append({
                "lid": ilid,
                "tier": f"L{info['tier']}",
                "raw_cosine": round(raw_cos, 4),
            })
        raw_islands.sort(key=lambda x: -x["raw_cosine"])

        if subject_hints:
            cues = [sanitize_label(h, max_len=40, fallback="subject") for h in subject_hints if str(h).strip()]
        else:
            raw_cues = extract_neutral_visual_cues(raw_prompt, max_cues=14)
            # Rank only to break a capacity tie. A weak or missing memory hit
            # is never a reason to drop a cue when there is room for it.
            if self.seven_eye.available and len(raw_cues) > 8:
                scored_cues: list[tuple[float, int, str]] = []
                for idx_c, c in enumerate(raw_cues):
                    hits_c = self.seven_eye.query_semantic_beam(self.encode_text(c), top_k_roots=6)
                    top_s = float(hits_c[0].get("leaf_score", 0.0)) if hits_c else 0.0
                    scored_cues.append((top_s, idx_c, c))
                kept = sorted(scored_cues, key=lambda x: -x[0])[:8]
                kept.sort(key=lambda x: x[1])
                cues = [c for _, _, c in kept]
            else:
                cues = raw_cues[:8]
            if not cues:
                cues = [strip_cli_paths(raw_prompt)[:32] or "scene"]

        return {
            "prompt_excerpt": raw_prompt.strip()[:320],
            "scene_islands": raw_islands[:6],
            "extracted_cues": cues,
            "cues_source": "explicit_subject_hints" if subject_hints else "neutral_prompt_clauses",
        }

    def _run_step_02_scope(
        self,
        raw_prompt: str,
        theme_vec: np.ndarray,
        pool: ThinkingBufferPool,
    ) -> dict[str, Any]:
        s1 = pool.read_latest("01_theme")
        spont, ranked_islands = self.medium_field.rank_scene_islands(
            theme_vec,
            scene_ext=self.scene_ext,
            top_k=6,
            confidence_k=120.0,
        )
        p7_routing = self.medium_field.build_confidence_fallback_weights(ranked_islands, channel="p7")
        p9_routing = self.medium_field.build_confidence_fallback_weights(ranked_islands, channel="p9")
        phys_cues = detect_physical_hdr_cues(raw_prompt)

        p_lid = p7_routing["primary_lid"]
        p_c7 = p7_routing["primary_confidence"]
        p_c9 = p9_routing["primary_confidence"]
        fb_p7 = p7_routing["fallback_lids"]
        if p_lid is not None and p_c7 >= 0.70 and p_c9 >= 0.70:
            summary = f"Primary island lid={p_lid} has strong support (p7_conf={p_c7}, p9_conf={p_c9}); primary dominates."
        elif p_lid is not None and fb_p7:
            summary = (
                f"Primary spontaneous island lid={p_lid} is sparse (p7_conf={p_c7}, p9_conf={p_c9}); "
                f"remaining uncertainty explicitly routes to fallback lids={fb_p7} (weights={p7_routing['effective_weights']})."
            )
        else:
            summary = "Using unified Level-1 scene statistics across top resonant islands."

        dom_med = spont["dominant_spontaneous_medium"]
        requires_readability = dom_med in ("game_virtual", "print_art_magazine")
        checks = [
            "spatial_3d_crowding",
            "background_detail_clutter",
            "fg_bg_color_merge",
        ]
        if requires_readability:
            checks.append("unrequested_low_key_visibility")

        return {
            "theme_cue_count": len(s1.get("extracted_cues") or []),
            "spontaneous_medium": spont,
            "ranked_scene_islands": ranked_islands,
            "confidence_routing": {
                "primary_lid": p_lid,
                "p7_routing": p7_routing,
                "p9_routing": p9_routing,
                "fallback_lids": fb_p7,
                "summary": summary,
            },
            "physical_lighting_cues": phys_cues,
            "scope_lens": {
                "active_medium_frame": dom_med,
                "requires_high_readability": requires_readability,
                "checks": checks,
            },
        }

    def _run_step_03_composition(
        self,
        theme_vec: np.ndarray,
        pool: ThinkingBufferPool,
    ) -> dict[str, Any]:
        s1 = pool.read_latest("01_theme")
        s2 = pool.read_latest("02_scope")

        ranked = s2.get("ranked_scene_islands") or []
        p9_routing = (s2.get("confidence_routing") or {}).get("p9_routing") or {}
        p9_eff_w: dict[str, float] = dict(p9_routing.get("effective_weights") or {})

        # 3A: 3D Space FIRST — strictly geometry-only camera (ZERO color eye / ZERO HDR!)
        cam_3d = self._query_camera_geometry_only(theme_vec, p9_eff_w, ranked)

        shell_candidates: list[dict[str, Any]] = []
        if self.seven_eye.available:
            for cue in s1.get("extracted_cues") or []:
                hits = self.seven_eye.query_semantic_beam(self.encode_text(cue), top_k_roots=10)
                if hits:
                    sp = hits[0]["physical_space"]
                    if sp["physical_role"] in ("sky_shell", "ground_shell"):
                        shell_candidates.append({
                            "cue": cue,
                            "physical_role": sp["physical_role"],
                            "pos_3d": sp["pos_approx_xyz"],
                            "size_3d": sp["size_approx_whd"],
                            "ground_y_norm": sp["ground_y_norm"],
                            "is_sky_prob": sp["is_sky_prob"],
                            "is_ground_prob": sp["is_ground_prob"],
                        })

        # 3B: 2D Plane SECOND — directly consumes Step 02 `p9_routing.effective_weights`!
        p9_layouts: list[tuple[float, dict[str, Any]]] = []
        for lid_s, w_val in p9_eff_w.items():
            if float(w_val) <= 0.0:
                continue
            lay = self.scene_ext.recall_layout(int(lid_s), max_strips=8)
            if lay is not None:
                p9_layouts.append((float(w_val), lay))

        if p9_layouts:
            p9_layouts.sort(key=lambda x: -x[0])
            tot_w = sum(w for w, _ in p9_layouts) + 1e-8
            hy = sum(w * l["horizon_y"] for w, l in p9_layouts) / tot_w
            sky_y1 = sum(w * l["sky_band_y"][1] for w, l in p9_layouts) / tot_w
            gnd_y0 = sum(w * l["ground_band_y"][0] for w, l in p9_layouts) / tot_w
            primary_lay = p9_layouts[0][1]
            plane_2d = {
                "source_island_weights": {str(l["source_island_lid"]): round(w / tot_w, 3) for w, l in p9_layouts},
                "horizon_y": round(hy, 3),
                "sky_band_y": [0.0, round(sky_y1, 3)],
                "ground_band_y": [round(gnd_y0, 3), 1.0],
                "stuff_strips": primary_lay["stuff_strips"],
                "z_order_rule": "back_to_front_by_camera_z_and_ground_y",
            }
        else:
            plane_2d = {
                "source_island_weights": {},
                "horizon_y": cam_3d["horizon_y_norm"],
                "sky_band_y": [0.0, round(min(0.55, cam_3d["horizon_y_norm"] + 0.08), 3)],
                "ground_band_y": [round(max(0.45, cam_3d["horizon_y_norm"] + 0.12), 3), 1.0],
                "stuff_strips": [],
                "z_order_rule": "back_to_front_by_camera_z_and_ground_y",
            }

        return {
            "order_guarantee": "3d_space_first_then_2d_plane_zero_color_zero_lighting",
            "space_3d": {
                "camera_3d": cam_3d,
                "detected_shells": shell_candidates,
            },
            "plane_2d": plane_2d,
        }

    def _run_step_04_objects(
        self,
        pool: ThinkingBufferPool,
        *,
        peak_overrides: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        s1 = pool.read_latest("01_theme")
        s3 = pool.read_latest("03_composition") or {}
        cam_3d = ((s3.get("space_3d") or {}).get("camera_3d")) or {
            "fov_x_deg": 56.0, "horizon_y_norm": 0.45, "pitch_deg": -10.0, "camera_height_units": 1.0
        }
        peak_overrides = peak_overrides or {}

        entities: list[dict[str, Any]] = []
        used_leaf_ids: set[int] = set()

        for idx, cue in enumerate(s1.get("extracted_cues") or []):
            vec = self.encode_text(cue)
            if self.seven_eye.available:
                hits = self.seven_eye.query_semantic_beam(vec, top_k_roots=12)
                if not hits:
                    continue
                chosen = hits[0]
                if chosen["leaf_id"] in used_leaf_ids:
                    for alt in hits[1:4]:
                        if alt["leaf_id"] not in used_leaf_ids and alt["leaf_score"] >= chosen["leaf_score"] - 0.035:
                            chosen = alt
                            break
                used_leaf_ids.add(chosen["leaf_id"])
                sp = chosen["physical_space"]
                entities.append({
                    "cue": cue,
                    "node_id": chosen["leaf_id"],
                    "semantic_path": chosen["path"],
                    "display_label": chosen["display_label"],
                    "raw_weak_label": chosen["raw_weak_label"],
                    "label_dominance": chosen["label_dominance"],
                    "tier": chosen["tier"],
                    "similarity": chosen["leaf_score"],
                    "count": chosen["count"],
                    "physical_role": sp["physical_role"],
                    "pos_3d": list(sp["pos_approx_xyz"]),
                    "size_3d": list(sp["size_approx_whd"]),
                    "ground_y_norm": sp["ground_y_norm"],
                    "contact_state": "on_ground" if sp["ground_y_norm"] >= 0.70 else "elevated",
                    "spatial_peak_index": int(peak_overrides.get(cue, 0)),
                    "available_spatial_peaks": 0,
                })
            else:
                # V6.2 / V6.3 compatibility: preserve real per-entity prototype attributes
                rec = self.v6_engine.recall_entity(cue, vec, top_k=2, include_neighbors=False)
                top = (rec.get("matched_entities") or [None])[0]
                if top is None:
                    continue
                pid = int(top["pid"])
                proto = self.v6_engine.ocean.entity_ocean.prototypes.get(pid)
                is_stf = (
                    bool(float(getattr(proto, "stuff_weight", 0.0)) > 0.5 * max(1e-6, float(getattr(proto, "mass", 1.0))))
                    if proto is not None
                    else bool(top.get("is_stuff", False))
                )
                lbl_l = (top.get("label") or "").lower()
                if is_stf and lbl_l == "sky":
                    phys_r = "sky_shell"
                elif is_stf and lbl_l in ("floor", "ground", "earth", "road", "grass", "sand"):
                    phys_r = "ground_shell"
                else:
                    phys_r = "independent_object"
                entities.append({
                    "cue": cue,
                    "node_id": pid,
                    "semantic_path": [pid],
                    "display_label": sanitize_label(top.get("label"), fallback="emergent"),
                    "raw_weak_label": top.get("label"),
                    "label_dominance": 1.0,
                    "tier": str(top.get("tier", "L2")),
                    "similarity": float(top.get("similarity", 0.0)),
                    "count": int(top.get("count", 1)),
                    "physical_role": phys_r,
                    "pos_3d": [round((idx - 1) * 1.1, 2), 0.0, round(3.0 + idx * 0.6, 2)],
                    "size_3d": list(top.get("size_3d") or [1.0, 1.0, 1.0]),
                    "ground_y_norm": 0.85,
                    "contact_state": str(top.get("contact_state", "on_ground")),
                    "spatial_peak_index": int(peak_overrides.get(cue, 0)),
                    "available_spatial_peaks": 0,
                })

        # Select primary spatial anchor by salience & spatial graph support (NOT blindly entities[0]!)
        spatial_relations: list[dict[str, Any]] = []
        anchor_cue: str | None = None
        if len(entities) >= 2:
            indep_cands = [e for e in entities if e["physical_role"] == "independent_object"] or entities
            def _anchor_score(e: dict[str, Any]) -> float:
                base = float(e["similarity"]) * (1.0 + 0.15 * math.log1p(max(1, int(e["count"]))))
                if self.seven_eye.available:
                    # Bonus if entity has real V6.4 spatial (2 or 0) edges to other entities in scene
                    sp_hits = sum(
                        1 for other in entities
                        if other["cue"] != e["cue"]
                        and self.seven_eye.query_spatial_relation(e["semantic_path"], other["semantic_path"], rel_kinds=(2, 0)).get("found")
                    )
                    base += 0.12 * sp_hits
                return base

            anchor = max(indep_cands, key=_anchor_score)
            anchor_cue = anchor["cue"]

            for target in entities:
                if target["cue"] == anchor["cue"]:
                    continue
                # STRICTLY `rel_kinds=(2, 0)` — NEVER use `kind=1` (physical child parts) for scene placement!
                rel = (
                    self.seven_eye.query_spatial_relation(anchor["semantic_path"], target["semantic_path"], rel_kinds=(2, 0))
                    if self.seven_eye.available
                    else {"found": False, "peaks": []}
                )
                if rel.get("found"):
                    source = f"v64_spatial_kind_{rel['rel_kind']}"
                    coord_frame = rel["coord_frame"]
                    peaks = rel["peaks"]
                    inherited_hops = rel.get("inherited_hops", 0)
                    matched_pair = rel.get("matched_pair")
                else:
                    sp_b = self.v6_engine.query_spatial_prior(
                        anchor["cue"],
                        self.encode_text(anchor["cue"]),
                        target["cue"],
                        self.encode_text(target["cue"]),
                        rel_kind=0,
                    )
                    source = str(sp_b.get("source") or "bchain_gmm")
                    coord_frame = "bchain_subject_normalized"
                    raw_pks = (sp_b.get("multimodal_peaks") or [])[:3]
                    peaks = [{**pk, "coord_frame": coord_frame, "rel_kind": 0} for pk in raw_pks]
                    inherited_hops = None
                    matched_pair = None

                target["available_spatial_peaks"] = len(peaks)
                req_idx = int(peak_overrides.get(target["cue"], 0))
                pk_idx = min(req_idx, max(0, len(peaks) - 1)) if peaks else 0
                target["spatial_peak_index"] = pk_idx

                if peaks and target["physical_role"] == "independent_object":
                    target["pos_3d"] = decode_spatial_peak_position(
                        anchor["pos_3d"], anchor["size_3d"], peaks[pk_idx]
                    )

                spatial_relations.append({
                    "anchor_cue": anchor["cue"],
                    "target_cue": target["cue"],
                    "source": source,
                    "coord_frame": coord_frame,
                    "inherited_hops": inherited_hops,
                    "matched_pair": matched_pair,
                    "selected_peak_index": pk_idx,
                    "peaks": peaks[:3],
                })

        # Actually consume Step `03_composition` camera to project every entity into 2D viewport & z_order!
        for ent in entities:
            proj = project_3d_to_camera_2d(ent["pos_3d"], ent["size_3d"], cam_3d)
            ent["z_cam"] = proj["z_cam"]
            ent["projected_2d_center"] = proj["projected_2d_center"]
            ent["projected_2d_bbox"] = proj["projected_2d_bbox"]
            ent["in_camera_frustum"] = proj["in_camera_frustum"]

        ordered = sorted(
            range(len(entities)),
            key=lambda i: (-float(entities[i]["z_cam"]), float(entities[i]["ground_y_norm"])),
        )
        for z_rank, idx in enumerate(ordered, start=1):
            entities[idx]["z_order"] = z_rank

        return {
            "weak_label_interception": False,
            "spatial_anchor_cue": anchor_cue,
            "camera_projection_applied": True,
            "entities": entities,
            "spatial_3d_relations": spatial_relations,
        }

    def _run_step_05_forms_details(
        self,
        pool: ThinkingBufferPool,
        *,
        entropy_index_overrides: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        s4 = pool.read_latest("04_objects")
        entropy_index_overrides = entropy_index_overrides or {}

        forms: list[dict[str, Any]] = []
        for ent in s4.get("entities") or []:
            cue = ent["cue"]
            path = ent.get("semantic_path") or []
            if self.seven_eye.available and path:
                subj = self.seven_eye.recall_subject_form(path)
                geom = self.seven_eye.recall_comp_geometry(path)
                pbr = self.seven_eye.recall_material_pbr(path)
                ent_alts = self.seven_eye.recall_entropy_density(path, top_k=3)
                e_idx = min(int(entropy_index_overrides.get(cue, 0)), len(ent_alts) - 1)
                parts = self.seven_eye.recall_p6_attached_parts(path, max_parts=4)
            else:
                # V6.2 / V6.3 compatibility: read real per-entity PBR from entity_ocean prototype!
                pid = int(ent.get("node_id", -1))
                proto = self.v6_engine.ocean.entity_ocean.prototypes.get(pid)
                subj = {"subject_node_id": pid if proto else None, "tier": ent.get("tier"), "depth": 0, "count": ent.get("count", 0)}
                sz = ent.get("size_3d") or [1.0, 1.0, 1.0]
                asp = round(max(0.15, float(sz[0]) / max(0.1, float(sz[1]))), 2)
                geom = {"aspect_wh": asp, "canvas_area_share": 0.12, "has_sam2_anatomy": False, "vertical_6slices": [], "sub_blobs": []}
                if proto is not None:
                    sd = proto.summary_dict()
                    raw_m = float(sd.get("metallic", 0.25))
                    pbr = {
                        "roughness": round(float(sd.get("roughness", 0.55)), 3),
                        "metallic_raw": round(raw_m, 3),
                        "metallic_calibrated": round(min(raw_m, 0.50), 3),
                        "emissive": round(float(sd.get("emissive", 0.01)), 3),
                        "translucent": round(float(sd.get("translucent", 0.05)), 3),
                    }
                else:
                    pbr = {"roughness": 0.55, "metallic_raw": 0.25, "metallic_calibrated": 0.15, "emissive": 0.01, "translucent": 0.05}
                ent_alts = [{"detail_density": "medium", "edge_sharpness": 0.06, "fine_grain_rms": 0.025}]
                e_idx = 0
                parts = []

            forms.append({
                "cue": cue,
                "display_label": ent["display_label"],
                "physical_role": ent["physical_role"],
                "subject_form": subj,
                "silhouette_geometry": geom,
                "p6_attached_parts": parts,
                "pbr_material": pbr,
                "texture_entropy": ent_alts[e_idx],
                "entropy_alternatives": ent_alts,
                "selected_entropy_index": e_idx,
            })

        return {
            "greybox_mode": True,
            "color_deferred_to_step": "06b_color",
            "entity_forms": forms,
        }

    def _run_step_06a_lighting(
        self,
        raw_prompt: str,
        theme_vec: np.ndarray,
        pool: ThinkingBufferPool,
        *,
        selected_mode_index: int = 0,
        hdr_mode: str | None = None,
    ) -> dict[str, Any]:
        eff_hdr = str(hdr_mode if hdr_mode is not None else getattr(self, "_active_hdr_mode", "auto") or "auto").strip().lower()
        if eff_hdr not in ("auto", "on", "off"):
            eff_hdr = "auto"
        s2 = pool.read_latest("02_scope")
        s5 = pool.read_latest("05_forms_details") or {}

        # Consume Step 05 greybox surface profile so lighting genuinely responds to the white-model forms!
        forms = s5.get("entity_forms") or []
        roughs = [float((f.get("pbr_material") or {}).get("roughness", 0.55)) for f in forms]
        emissives = [float((f.get("pbr_material") or {}).get("emissive", 0.01)) for f in forms]
        high_cnt = sum(1 for f in forms if (f.get("texture_entropy") or {}).get("detail_density") == "high")
        slice_lumas = [
            float(sl["rel_luma_profile"])
            for f in forms
            for sl in ((f.get("silhouette_geometry") or {}).get("vertical_6slices") or [])
        ]
        greybox_profile = {
            "entity_count": len(forms),
            "mean_roughness": round(float(np.mean(roughs)), 3) if roughs else 0.55,
            "max_emissive": round(float(max(emissives)), 3) if emissives else 0.01,
            "high_detail_share": round(high_cnt / max(1, len(forms)), 3),
            "mean_slice_luma_profile": round(float(np.mean(slice_lumas)), 3) if slice_lumas else 0.5,
        }

        q_ctx = project_scene_ctx(theme_vec)
        p7_routing = (s2.get("confidence_routing") or {}).get("p7_routing") or {}
        p7_eff_w: dict[str, float] = dict(p7_routing.get("effective_weights") or {})

        # Directly consume Step 02 `p7_routing.effective_weights` (zero-confidence islands truly fall back!)
        candidate_modes: list[tuple[float, dict[str, Any]]] = []
        for lid_s, eff_w in p7_eff_w.items():
            w_f = float(eff_w)
            if w_f <= 0.0:
                continue
            modes = self.scene_ext.recall_illumination(int(lid_s), query_sem_ctx=q_ctx, top_k=3)
            for m in modes:
                # Subtle greybox lighting fit: high-roughness / high-detail greyboxes benefit from clear contrast;
                # emissive greyboxes benefit from modes carrying emissive dynamic headroom
                ctr_bonus = 0.08 * (float(m["contrast_iqr"]) / 60.0) if greybox_profile["mean_roughness"] >= 0.52 else 0.0
                em_bonus = 0.10 * float(m["emissive_share"]) if greybox_profile["max_emissive"] >= 0.25 else 0.0
                rank_s = float(m["resonance_score"]) * (0.35 + 0.65 * w_f) + ctr_bonus + em_bonus
                candidate_modes.append((rank_s, {**m, "routing_weight": round(w_f, 4)}))

        candidate_modes.sort(key=lambda r: -r[0])

        distinct_modes: list[dict[str, Any]] = []
        for _, m in candidate_modes:
            dup = False
            for ex in distinct_modes:
                if abs(m["mean_luma"] - ex["mean_luma"]) < 5.0 and abs(m["warm_cool_index"] - ex["warm_cool_index"]) < 0.08:
                    dup = True
                    break
            if not dup:
                distinct_modes.append(m)
            if len(distinct_modes) >= 4:
                break

        bp_l1 = self.v6_engine.conceive_3d(raw_prompt[:260], theme_vec, max_entities=4, prompt_noun_vecs={}, hdr_mode=eff_hdr)
        l1_atmo = bp_l1["scene_atmosphere"]
        hdr_profile = build_hdr_scene_profile(raw_prompt, l1_atmo, hdr_mode=eff_hdr)

        if not distinct_modes:
            ranked = s2.get("ranked_scene_islands") or []
            distinct_modes = [{
                "source_island_lid": ranked[0]["lid"] if ranked else -1,
                "routing_weight": 1.0,
                "mean_luma": l1_atmo["mean_luminance"],
                "contrast_iqr": round(l1_atmo["luma_p10_p50_p90"][2] - l1_atmo["luma_p10_p50_p90"][0], 1),
                "warm_cool_index": l1_atmo["warm_cool_index"],
                "emissive_share": l1_atmo["emissive_share"],
                "luma_p02_p10_p50_p90_p99": l1_atmo["luma_p02_p10_p50_p90_p99"],
                "sky_palette": l1_atmo["chromatic_palette"][:2],
                "ground_palette": l1_atmo["chromatic_palette"][2:4],
                "scene_palette": l1_atmo["chromatic_palette"],
                "weight": 100.0,
                "count": 1,
                "resonance_score": 1.0,
            }]

        sel_idx = min(max(0, int(selected_mode_index)), len(distinct_modes) - 1)
        selected = distinct_modes[sel_idx]
        alternatives = [m for i, m in enumerate(distinct_modes) if i != sel_idx]

        return {
            "lighting_precedes_color": True,
            "greybox_form_profile": greybox_profile,
            "routing_weights_used": p7_eff_w,
            "selected_mode_index": sel_idx,
            "selected_lighting_mode": selected,
            "alternative_lighting_modes": alternatives,
            "hdr_reference": hdr_profile,
        }

    def _run_step_06b_color(
        self,
        pool: ThinkingBufferPool,
        *,
        color_hex_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        s4 = pool.read_latest("04_objects")
        s6a = pool.read_latest("06a_lighting")
        color_hex_overrides = color_hex_overrides or {}

        sel_light = s6a.get("selected_lighting_mode") or {}
        object_colors: list[dict[str, Any]] = []
        collected_albedo_hexes: list[str] = []
        collected_lit_hexes: list[str] = []

        for ent in s4.get("entities") or []:
            cue = ent["cue"]
            path = ent.get("semantic_path") or []
            swatches: list[dict[str, Any]] = []
            if self.seven_eye.available and path:
                swatches = self.seven_eye.recall_color_branches(path, top_k=5)
            else:
                # V6.2 / V6.3 compatibility: derive REAL per-entity swatches + exact Lab from prototype!
                pid = int(ent.get("node_id", -1))
                proto = self.v6_engine.ocean.entity_ocean.prototypes.get(pid)
                if proto is not None:
                    sd = proto.summary_dict()
                    hexes = sanitize_palette(sd.get("chromatic_palette") or [], max_items=4)
                    if not hexes and sd.get("albedo_rgb"):
                        hexes = [rgb01_to_hex(sd["albedo_rgb"])]
                    for j_h, hx in enumerate(hexes):
                        lab_v = [round(float(x), 1) for x in hex_to_lab(hx)]
                        swatches.append({
                            "color_node_id": -(j_h + 1),
                            "hex": hx,
                            "lab": lab_v,
                            "weight": round(1.0 / (j_h + 1), 3),
                            "source": "legacy_prototype_palette",
                        })
            if not swatches:
                fb_pal = sel_light.get("scene_palette") or ["#8c8478"]
                hx = fb_pal[0]
                swatches = [{
                    "color_node_id": -1,
                    "hex": hx,
                    "lab": [round(float(x), 1) for x in hex_to_lab(hx)],
                    "weight": 0.1,
                    "source": "lighting_fallback",
                }]

            # Select by stable hex override (cumulative across Pro critique rounds!)
            chosen_idx = 0
            if cue in color_hex_overrides:
                want_hex = color_hex_overrides[cue].lower()
                for idx_s, sw in enumerate(swatches):
                    if str(sw.get("hex", "")).lower() == want_hex:
                        chosen_idx = idx_s
                        break

            selected = swatches[chosen_idx]
            alternatives = [s for i, s in enumerate(swatches) if i != chosen_idx]
            lit_lab = apply_lighting_to_albedo_lab(selected["lab"], sel_light)
            lit_hex = lab_to_hex(lit_lab)

            collected_albedo_hexes.append(selected["hex"])
            collected_lit_hexes.append(lit_hex)
            object_colors.append({
                "cue": cue,
                "display_label": ent["display_label"],
                "physical_role": ent["physical_role"],
                "selected_swatch": selected,
                "apparent_lit_lab": lit_lab,
                "apparent_lit_hex": lit_hex,
                "alternative_swatches": alternatives,
            })

        # Compute BOTH albedo and lighting-conditioned apparent CIELAB separation using shared background resolver
        bg_refs = resolve_background_lit_labs(object_colors, sel_light)
        albedo_sep: dict[str, float] = {}
        apparent_sep: dict[str, float] = {}
        if bg_refs:
            for co in object_colors:
                if co["physical_role"] == "independent_object":
                    alab = co["selected_swatch"]["lab"]
                    llab = co["apparent_lit_lab"]
                    albedo_sep[co["cue"]] = round(min(delta_e_lab(alab, bl_a) for _, bl_a, _ in bg_refs), 1)
                    apparent_sep[co["cue"]] = round(min(delta_e_lab(llab, bl_l) for _, _, bl_l in bg_refs), 1)

        macro_pal = sanitize_palette(
            (sel_light.get("scene_palette") or [])[:3] + collected_lit_hexes[:3],
            max_items=6,
        )
        ui_tokens = derive_semantic_tokens(
            macro_pal or ["#3c3c3c", "#8c8478"],
            entity_palettes=[[h] for h in collected_lit_hexes[:6]],
            mean_luma=float(sel_light.get("mean_luma", 42.0)),
            warm_cool=float(sel_light.get("warm_cool_index", 0.0)),
        )

        return {
            "color_determined_last": True,
            "lighting_estimate_note": "apparent_lit_lab is an analytical scene-prior lighting estimate (not a path-traced render)",
            "conditioned_on_lighting_lid": sel_light.get("source_island_lid"),
            "conditioned_on_lighting_luma": sel_light.get("mean_luma"),
            "object_colors": object_colors,
            "scene_color_range_hexes": macro_pal,
            "fg_vs_bg_albedo_delta_e": albedo_sep,
            "fg_vs_bg_apparent_delta_e": apparent_sep,
            "ui_design_tokens": ui_tokens,
        }

    # ------------------------------------------------------------------
    # Pro Mode Cumulative, Authorized Local Revision Dispatcher
    # ------------------------------------------------------------------
    def _apply_local_revisions(
        self,
        *,
        pool: ThinkingBufferPool,
        critique: dict[str, Any],
        critique_round: int,
        raw_prompt: str,
        theme_vec: np.ndarray,
        cum_peak_overrides: dict[str, int],
        cum_entropy_overrides: dict[str, int],
        cum_color_hex_overrides: dict[str, str],
        hdr_mode: str = "auto",
    ) -> bool:
        fixable_issues = [iss for iss in (critique.get("issues") or []) if iss.get("fixable")]
        if not fixable_issues:
            return False

        by_step: dict[str, list[dict[str, Any]]] = {}
        for iss in fixable_issues:
            by_step.setdefault(iss["target_step"], []).append(iss)

        any_changed = False

        # 1. Local revision of 04_objects (only cues with available unused peaks!)
        if "04_objects" in by_step:
            cur_s4 = pool.read_latest("04_objects")
            by_cue = {e["cue"]: e for e in (cur_s4.get("entities") or [])}
            moved = False
            for iss in by_step["04_objects"]:
                mc = iss.get("recommended_move_cue")
                if mc and mc in by_cue:
                    cur_i = int(by_cue[mc].get("spatial_peak_index", 0))
                    avail = int(by_cue[mc].get("available_spatial_peaks", 0))
                    if cur_i + 1 < avail:
                        cum_peak_overrides[mc] = cur_i + 1
                        moved = True
            if moved:
                new_s4 = self._run_step_04_objects(pool, peak_overrides=dict(cum_peak_overrides))
                pool.write_step("04_objects", new_s4, reason="critique_spatial_peak_avoidance", critique_round=critique_round)
                any_changed = True

        # 2. Local revision of 05_forms_details
        if "05_forms_details" in by_step:
            ent_moved = False
            for iss in by_step["05_forms_details"]:
                cue = iss.get("cue")
                alt_i = iss.get("recommended_alt_index")
                if cue and alt_i is not None and cum_entropy_overrides.get(cue) != int(alt_i):
                    cum_entropy_overrides[cue] = int(alt_i)
                    ent_moved = True
            if ent_moved:
                new_s5 = self._run_step_05_forms_details(pool, entropy_index_overrides=dict(cum_entropy_overrides))
                pool.write_step("05_forms_details", new_s5, reason="critique_background_detail_calming", critique_round=critique_round)
                any_changed = True

        # 3. Local revision of 06a_lighting
        lighting_changed = False
        if "06a_lighting" in by_step:
            cur_s6a = pool.read_latest("06a_lighting")
            cur_idx = int(cur_s6a.get("selected_mode_index", 0))
            alt_i = by_step["06a_lighting"][0].get("recommended_alt_index")
            if alt_i is not None:
                alt_i_int = int(alt_i)
                new_idx = alt_i_int if alt_i_int < cur_idx else (alt_i_int + 1)
                if new_idx != cur_idx:
                    self._active_hdr_mode = hdr_mode
                    try:
                        new_s6a = self._run_step_06a_lighting(raw_prompt, theme_vec, pool, selected_mode_index=new_idx)
                    finally:
                        self._active_hdr_mode = "auto"
                    pool.write_step("06a_lighting", new_s6a, reason="critique_switch_to_clearer_p7_peak", critique_round=critique_round)
                    lighting_changed = True
                    any_changed = True

        # 4. Local revision of 06b_color (cumulative overrides; if lighting changed, re-evaluate cleanly under new light!)
        if lighting_changed:
            # First re-condition color under the newly selected lighting
            new_s6b = self._run_step_06b_color(pool, color_hex_overrides=dict(cum_color_hex_overrides))
            reason_6b = "recondition_color_after_lighting_revision"
            # If any 06b_color conflict still persists under the new lighting, apply its memory-branch fix now
            if "06b_color" in by_step:
                app_sep = new_s6b.get("fg_vs_bg_apparent_delta_e") or {}
                col_moved = False
                for iss in by_step["06b_color"]:
                    cue = iss.get("cue")
                    rec_hex = iss.get("recommended_hex")
                    if cue and rec_hex and float(app_sep.get(cue, 99.0)) < 14.0:
                        if cum_color_hex_overrides.get(cue) != str(rec_hex).lower():
                            cum_color_hex_overrides[cue] = str(rec_hex).lower()
                            col_moved = True
                if col_moved:
                    new_s6b = self._run_step_06b_color(pool, color_hex_overrides=dict(cum_color_hex_overrides))
                    reason_6b = "recondition_and_reselect_color_after_lighting_revision"
            pool.write_step(
                "06b_color",
                new_s6b,
                reason=reason_6b,
                critique_round=critique_round,
            )
            any_changed = True
        elif "06b_color" in by_step:
            col_moved = False
            for iss in by_step["06b_color"]:
                cue = iss.get("cue")
                rec_hex = iss.get("recommended_hex")
                if cue and rec_hex and cum_color_hex_overrides.get(cue) != str(rec_hex).lower():
                    cum_color_hex_overrides[cue] = str(rec_hex).lower()
                    col_moved = True
            if col_moved:
                new_s6b = self._run_step_06b_color(pool, color_hex_overrides=dict(cum_color_hex_overrides))
                pool.write_step("06b_color", new_s6b, reason="critique_reselect_color_branch", critique_round=critique_round)
                any_changed = True

        return any_changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VisualOcean V6.4 6-Step Creator Engine (Buffer Pool + Audited Freeze)")
    ap.add_argument("--character", default="B1_27yr_V6.4", help="Character bundle folder name under characters_v6/")
    ap.add_argument("--bundle-dir", type=Path, default=None, help="Explicit path to character bundle directory")
    ap.add_argument("--prompt", required=True, help="Raw user creative prompt")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output session directory for buffer/ and frozen/")
    ap.add_argument("--mode", choices=["standard", "pro"], default="pro")
    ap.add_argument("--hints", nargs="*", default=None, help="Optional explicit objective element hints")
    ap.add_argument("--max-rounds", type=int, default=2, help="Max critique rounds in Pro mode")
    ap.add_argument("--index-policy", choices=["full", "consolidated_l1_plus"], default="full")
    ap.add_argument("--use-disk-cache", action="store_true", help="Enable precision-preserving disk index cache")
    ap.add_argument("--resume", action="store_true", help="Resume an existing unfrozen session directory")
    args = ap.parse_args(argv)

    bdir = args.bundle_dir or (Path(ALPHA11_CHARS_V6_DIR) / args.character)
    eng = VisualOceanV64CreatorEngine(
        bdir,
        index_policy=args.index_policy,
        use_disk_cache=args.use_disk_cache,
    )
    res = eng.run_session(
        raw_prompt=args.prompt,
        session_dir=args.out_dir,
        mode=args.mode,
        subject_hints=args.hints,
        max_critique_rounds=args.max_rounds,
        resume=args.resume,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verify"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
