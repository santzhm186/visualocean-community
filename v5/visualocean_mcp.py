"""VisualOcean V5.0 (Release 1.0 / Alpha 1.1) — Item 7: Universal `visualocean-mcp` Stdio Server.

Four-Layer Release 1.0 Architecture (Scheme A — Pure Sealed Brain + Probe Toolbox, Zero API Keys):
  Layer 1 (Memory)        : 7-eye A-chain `V5MultiEyeAdaptiveOcean` + L0-L3 Ebbinghaus + L2->L3 dream firewall
  Layer 2 (Aesthetic)     : Symmetric A<->B `V5AestheticBlackBox` + 4-layer outer skin + V5 continuous semantic field
  Layer 3 (Toolbox)       : Zero-dep pure-Python CDP probes (`3D multi-view / SVG / Canvas / Pixel game`) + ABI assembler
  Layer 4 (Communication) : Zero-dependency pure-Python stdlib stdio JSON-RPC 2.0 MCP server

Exposed Tools:
  1. `ocean_list_characters`
  2. `ocean_conceive`
  3. `ocean_probe_render`
  4. `ocean_assemble_modules`
  5. `ocean_reflect`
  6. `ocean_record_experience`
  7. `ocean_export_character`

Run:
  python -m v5.visualocean_mcp
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import pickle
import shutil
import sys
import traceback
from typing import Any

import numpy as np
from PIL import Image
import torch

from .contracts import (
    ALPHA10_CHARS_DIR,
    ALPHA11_CHARS_V5_DIR,
    ALPHA11_OUTPUTS_DIR,
    DEFAULT_SQLITE_DB,
    ModuleContract,
    V5_EYE_NAMES,
    V5_SEMANTIC_ACTUATOR_EYES,
    assert_frozen_core_intact,
    bootstrap_alpha10_paths,
)
from .dream_ocean import (
    assert_zero_l3_dream_pollution,
    extract_v5_memory_bank,
    upgrade_ocean_v5,
)
from .export_lightweight import (
    load_v5_ocean,
    pack_lightweight_ocean,
    verify_lightweight_equivalence,
)
from .layered_skin import (
    V5AestheticBlackBox,
    V5LazyLayeredStatsMap,
    extract_live_canvas_v5_phys,
)
from .multiscale_planner import (
    DeterministicAssembler,
    MacroBlueprint,
    SubdomainPlan,
    build_macro_blueprint,
    extract_module_spatial_contract,
    patch_scene_params,
)
from .probes_cdp import (
    aggregate_multiview_reflection,
    probe_2d_canvas_or_svg,
    probe_3d_multiview,
    probe_pixel_game,
    probe_web_app,
)
from .semantic_field import V5CrossEyeMemoryTransformer, VisualMemoryChipRetriever
from .vision_critic import VLMVisionConfig, critique_render

bootstrap_alpha10_paths()


def _log(msg: str) -> None:
    """Strictly route all server diagnostics to stderr so stdout stays 100% pure JSON-RPC."""
    sys.stderr.write(f"[visualocean-mcp] {msg}\n")
    sys.stderr.flush()


class _Lazy7EyeSuite:
    """On-demand 7-eye sensory encoder with explicit VRAM hygiene."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._loaded = False
        self.subject_eye = None
        self.comp_eye = None
        self.color_eye = None
        self.material_eye = None
        self.semantic_eye = None
        self.space_eye = None
        self.entropy_eye = None

    def ensure_semantic(self) -> None:
        if self.semantic_eye is not None:
            return
        from five_eye_ocean_v5 import SIGLIP2_MEANS_NPZ
        from semantic_eye_v5 import SemanticEye

        se = SemanticEye(device=self.device, lazy=False)
        if SIGLIP2_MEANS_NPZ.exists():
            se.load_frozen_means(SIGLIP2_MEANS_NPZ)
        self.semantic_eye = se

    def ensure_all_visual(self) -> None:
        self.ensure_semantic()
        if self._loaded:
            return
        from comp_eye_v2 import CompMacroEyeV2
        from entropy_eye_v7 import EntropyEye
        from five_eye_ocean_v5 import SPACE_MEANS_NPZ
        from space_eye_v6 import SpaceEye
        from visual_eyes_v4 import ColorLightEye, MaterialEye, SubjectEye

        self.subject_eye = SubjectEye(device="cpu", lazy=False)
        self.comp_eye = CompMacroEyeV2()
        self.color_eye = ColorLightEye()
        self.material_eye = MaterialEye()
        self.space_eye = SpaceEye(device="cpu", lazy=False)
        if SPACE_MEANS_NPZ.exists():
            self.space_eye.load_frozen_means(SPACE_MEANS_NPZ)
        self.entropy_eye = EntropyEye()
        self._loaded = True

    def encode_text(self, text: str) -> np.ndarray:
        self.ensure_semantic()
        return np.asarray(self.semantic_eye.encode_text(text, apply_centering=True), dtype=np.float64)

    def encode_image_7eyes_and_layered(self, img_path: Path | str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self.ensure_all_visual()
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
            vecs = {
                "subject": np.asarray(self.subject_eye.encode_image(im), dtype=np.float64),
                "comp": np.asarray(self.comp_eye.encode_image(im), dtype=np.float64),
                "color": np.asarray(self.color_eye.encode_image(im), dtype=np.float64),
                "material": np.asarray(self.material_eye.encode_image(im), dtype=np.float64),
                "semantic_eye": np.asarray(self.semantic_eye.encode_image(im, apply_centering=True), dtype=np.float64),
                "space": np.asarray(self.space_eye.encode_image(im, apply_centering=True)["space_vec"], dtype=np.float64),
                "entropy": np.asarray(self.entropy_eye.encode_image(im, apply_centering=True), dtype=np.float64),
            }
            phys = extract_live_canvas_v5_phys(
                im,
                space_eye=self.space_eye,
                entropy_eye=self.entropy_eye,
                subject_eye=self.subject_eye,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return vecs, phys


class VisualOceanV5Service:
    """Core Release 1.0 Service binding Layers 1-3 with single-active-character LRU residency."""

    def __init__(
        self,
        *,
        v5_chars_dir: Path | str = ALPHA11_CHARS_V5_DIR,
        v4_chars_dir: Path | str = ALPHA10_CHARS_DIR,
        outputs_dir: Path | str = ALPHA11_OUTPUTS_DIR,
        device: str = "cpu",
    ) -> None:
        self.v5_chars_dir = Path(v5_chars_dir)
        self.v4_chars_dir = Path(v4_chars_dir)
        self.outputs_dir = Path(outputs_dir)
        self.device = device

        # Fail-closed check on the 5 frozen Phase-1/2 files
        self.frozen_status = assert_frozen_core_intact()

        self.eyes = _Lazy7EyeSuite(device="cpu")
        self.assembler = DeterministicAssembler()
        self._stats_cache: V5LazyLayeredStatsMap | None = None

        # Single-active-character working set (prevents ~290MB ocean.pkl RAM bloat across switches)
        self._active_char_id: str | None = None
        self._active_bundle: dict[str, Any] | None = None

    def _get_stats_cache(self, *, ensure_visual: bool = False) -> V5LazyLayeredStatsMap:
        if ensure_visual:
            self.eyes.ensure_all_visual()
        if self._stats_cache is None:
            cache_p = self.outputs_dir / "v5_layered_stats_cache.json"
            self._stats_cache = V5LazyLayeredStatsMap(
                db_path=DEFAULT_SQLITE_DB,
                v5_cache_json=cache_p,
                space_eye=self.eyes.space_eye,
                entropy_eye=self.eyes.entropy_eye,
                subject_eye=self.eyes.subject_eye,
                allow_sqlite_warm=bool(self.eyes.space_eye is not None),
            )
        else:
            if self._stats_cache.space_eye is None and self.eyes.space_eye is not None:
                self._stats_cache.space_eye = self.eyes.space_eye
                self._stats_cache.entropy_eye = self.eyes.entropy_eye
                self._stats_cache.subject_eye = self.eyes.subject_eye
                self._stats_cache.allow_sqlite_warm = True
        return self._stats_cache

    def _resolve_char_dir(self, char_id: str) -> tuple[Path, bool]:
        v5_p = self.v5_chars_dir / char_id
        if (v5_p / "v5_ocean.pkl").exists() and (v5_p / "v5_bchain_fp16.pt").exists():
            return v5_p, True
        v4_p = self.v4_chars_dir / char_id
        if (v4_p / "ocean.pkl").exists() and (v4_p / "bchain_fp16.pt").exists():
            return v4_p, False
        raise FileNotFoundError(f"Character bundle not found for char_id='{char_id}' in V5 or Alpha 1.0 directories.")

    def _load_active_character(self, char_id: str, *, ensure_visual: bool = False) -> dict[str, Any]:
        if self._active_char_id == char_id and self._active_bundle is not None:
            if ensure_visual:
                self._get_stats_cache(ensure_visual=True)
            return self._active_bundle

        # Evict previous character cleanly before loading next (~290MB ocean.pkl)
        if self._active_bundle is not None:
            self._active_bundle = None
            self._active_char_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        from v4_dream_trainer import ProductCharacterAgent
        from v4_object_skin import V4ObjectSkin
        from v4_ocean_engine import V4DevelopmentalOcean

        cdir, is_v5 = self._resolve_char_dir(char_id)
        if is_v5:
            meta = json.loads((cdir / "v5_manifest.json").read_text(encoding="utf-8"))
            v4_ocean = load_v5_ocean(cdir / "v5_ocean.pkl")
            model = V5CrossEyeMemoryTransformer.from_v4_checkpoint(cdir / "v5_bchain_fp16.pt", device=self.device)
            model.eval()
            frame_lookup = dict(meta.get("frame_lookup_subset") or {})
            # Optional V4-D10 ablation skin from Alpha 1.0 directory if present
            v4_skin_p = self.v4_chars_dir / char_id / "object_skin.json"
            obj_skin = V4ObjectSkin.load(v4_skin_p) if v4_skin_p.exists() else None
        else:
            agent = ProductCharacterAgent.load_bundle(cdir, device=self.device)
            v4_ocean = agent.v4_ocean
            upgrade_ocean_v5(v4_ocean.ocean)
            model = agent.trainer.model
            model.eval()
            frame_lookup = dict(agent.frame_lookup)
            v4_skin_p = cdir / "object_skin.json"
            obj_skin = V4ObjectSkin.load(v4_skin_p) if v4_skin_p.exists() else None
            meta = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))

        sc = self._get_stats_cache(ensure_visual=ensure_visual)
        custom_idx_p = cdir / "custom_assets_index.json"
        custom_phys_p = cdir / "custom_phys_stats.json"
        if custom_idx_p.exists():
            try:
                custom_idx_for_sc = json.loads(custom_idx_p.read_text(encoding="utf-8"))
                for aid, entry in custom_idx_for_sc.items():
                    if isinstance(entry, dict) and entry.get("local_path"):
                        sc._path_lookup[str(aid)] = str(entry["local_path"])
            except Exception as exc:
                _log(f"stats_cache custom_assets_index load skipped: {exc}")
        if custom_phys_p.exists():
            try:
                custom_phys = json.loads(custom_phys_p.read_text(encoding="utf-8"))
                for aid, phys in custom_phys.items():
                    if isinstance(phys, dict):
                        sc._stats[str(aid)] = phys
                        if isinstance(phys.get("entropy"), dict):
                            sc._ent_stats[str(aid)] = phys["entropy"]
                        if isinstance(phys.get("layered"), dict):
                            sc._layered[str(aid)] = phys["layered"]
            except Exception as exc:
                _log(f"stats_cache custom_phys_stats load skipped: {exc}")
        bbox = V5AestheticBlackBox(
            v4_ocean.ocean,
            model,
            sc.stats_proxy(),
            entropy_stats_map=sc.entropy_proxy(),
            frame_lookup=frame_lookup,
            device=self.device,
        )
        retriever = VisualMemoryChipRetriever(v4_ocean.ocean, db_path=DEFAULT_SQLITE_DB, frame_lookup=frame_lookup)
        custom_idx_p = cdir / "custom_assets_index.json"
        if custom_idx_p.exists():
            try:
                custom_idx = json.loads(custom_idx_p.read_text(encoding="utf-8"))
                for aid, entry in custom_idx.items():
                    if isinstance(entry, dict):
                        lpath = entry.get("local_path")
                        tags = entry.get("object_tags")
                        if lpath:
                            retriever._path_lookup[str(aid)] = str(lpath)
                        if isinstance(tags, list):
                            retriever._tags_lookup[str(aid)] = [str(t).strip().lower() for t in tags if str(t).strip()]
            except Exception as exc:
                _log(f"custom_assets_index load skipped: {exc}")

        self._active_char_id = char_id
        self._active_bundle = {
            "char_id": char_id,
            "is_v5": is_v5,
            "bundle_dir": str(cdir),
            "v4_ocean": v4_ocean,
            "model": model,
            "frame_lookup": frame_lookup,
            "blackbox": bbox,
            "retriever": retriever,
            "v4_object_skin": obj_skin,
            "meta": meta,
            "pending_delta_n": 0,
        }
        return self._active_bundle

    # ------------------------------------------------------------------
    # Sealed MCP Tool Implementations
    # ------------------------------------------------------------------
    def list_characters(self) -> dict[str, Any]:
        chars: dict[str, dict[str, Any]] = {}
        if self.v4_chars_dir.exists():
            for d in sorted(self.v4_chars_dir.iterdir()):
                if d.is_dir() and (d / "ocean.pkl").exists():
                    chars[d.name] = {
                        "char_id": d.name,
                        "tier": "v4_alpha10",
                        "bundle_dir": str(d),
                        "has_v5_semantic_field": False,
                    }
        if self.v5_chars_dir.exists():
            for d in sorted(self.v5_chars_dir.iterdir()):
                if d.is_dir() and (d / "v5_ocean.pkl").exists():
                    m_info = {}
                    mp = d / "v5_manifest.json"
                    if mp.exists():
                        try:
                            m_info = json.loads(mp.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    chars[d.name] = {
                        "char_id": d.name,
                        "tier": "v5_semantic_field",
                        "bundle_dir": str(d),
                        "has_v5_semantic_field": True,
                        "l3_clean": bool((m_info.get("l3_audit") or {}).get("ok", True)),
                        "l1_dream_islands": int((m_info.get("l3_audit") or {}).get("l1_dream_islands", 0)),
                    }
        return {
            "ok": True,
            "frozen_core_intact": bool(self.frozen_status.get("ok")),
            "count": len(chars),
            "characters": list(chars.values()),
        }

    def conceive(
        self,
        char_id: str,
        task_prompt: str,
        *,
        domain: str | None = None,
        width: int = 960,
        height: int = 600,
        enable_v4_d10_ablation: bool = False,
        task_vec_override: list[float] | None = None,
    ) -> dict[str, Any]:
        bundle = self._load_active_character(char_id, ensure_visual=(task_vec_override is None))
        if task_vec_override is not None:
            task_vec = np.asarray(task_vec_override, dtype=np.float64)
        else:
            task_vec = self.eyes.encode_text(task_prompt)

        bbox: V5AestheticBlackBox = bundle["blackbox"]
        conceive_res, x_star = bbox._conceive_structured_internal(task_vec)
        if self._stats_cache is not None:
            try:
                self._stats_cache.save_cache()
            except Exception as exc:
                _log(f"layered stats cache save skipped: {exc}")

        # Item 3: Continuous semantic field -> character-owned Visual Memory Chips
        task_u = np.asarray(task_vec, dtype=np.float64)
        task_u = task_u / max(float(np.linalg.norm(task_u)), 1e-12)
        query_vecs: list[tuple[str, np.ndarray]] = [("task_anchor", task_u)]
        if "semantic_eye" in x_star:
            query_vecs.append(("helix_semantic", x_star["semantic_eye"]))
        if bundle["is_v5"] and isinstance(bundle["model"], V5CrossEyeMemoryTransformer):
            try:
                model: V5CrossEyeMemoryTransformer = bundle["model"]
                num_ch = int(getattr(getattr(model, "frame_proj", None), "in_features", 6))
                mem_bank = extract_v5_memory_bank(
                    bundle["v4_ocean"].ocean,
                    frame_lookup=bundle["frame_lookup"],
                    include_l3_ballast=True,
                    num_frame_channels=num_ch,
                )
                from track_b_memory_transformer import memory_bank_to_tensors

                mem_t = memory_bank_to_tensors(mem_bank, self.device)
                vecs_t = {
                    e: torch.as_tensor(x_star[e], dtype=torch.float32, device=self.device).unsqueeze(0)
                    for e in V5_EYE_NAMES
                }
                masks_t = {
                    e: torch.tensor([e == "semantic_eye"], dtype=torch.bool, device=self.device)
                    for e in V5_SEMANTIC_ACTUATOR_EYES
                }
                with torch.inference_mode():
                    out = model(vecs_t, masks_t, mem_t)
                    p_sem = out["preds"]["semantic_eye"]
                    pi = torch.softmax(p_sem["pi_logits"][0], dim=-1).cpu().numpy()
                    mus = p_sem["mu"][0].cpu().numpy()
                    mu_norms = np.maximum(np.linalg.norm(mus, axis=-1, keepdims=True), 1e-12)
                    task_cos = np.clip((mus / mu_norms) @ task_u, 0.0, 1.0)
                    rank_scores = pi * (0.5 + 0.5 * task_cos)
                    order = np.argsort(-rank_scores)
                    for rank, k in enumerate(order[:3]):
                        query_vecs.append((f"sem_mode_{rank + 1}", mus[int(k)]))
            except Exception as exc:
                _log(f"semantic mode probe fallback: {exc}")

        chips_dir = self.outputs_dir / "chips" / char_id
        chip_res = bundle["retriever"].retrieve_chips(
            query_vecs, out_dir=chips_dir, max_chips=4, task_vec=task_u
        )
        exp_hints = list(chip_res.get("experience_text_hints") or [])

        # Optional Phase B A/B toggle for V4-D10 comparison
        v4_d10_cues = None
        if enable_v4_d10_ablation and bundle["v4_object_skin"] is not None:
            words = [w.strip(".,!?;:()[]").lower() for w in task_prompt.split() if len(w.strip()) >= 3]
            try:
                v4_d10_cues = bundle["v4_object_skin"].query_complementary_objects(words[:6], budget=4)
            except Exception:
                v4_d10_cues = None

        bp = build_macro_blueprint(
            task_prompt,
            conceive_res,
            domain=domain,
            width=width,
            height=height,
            visual_memory_chips=chip_res.get("chips"),
            experience_text_hints=exp_hints,
        )

        return {
            "ok": True,
            "char_id": char_id,
            "bundle_tier": "v5_semantic_field" if bundle["is_v5"] else "v4_alpha10",
            "blueprint": bp.to_dict(),
            "memory_chips_strip": chip_res.get("strip_path"),
            "v4_d10_ablation": v4_d10_cues,
        }

    def probe_render(
        self,
        html_path: str,
        *,
        domain: str = "three",
        out_dir: str | None = None,
        width: int = 960,
        height: int = 600,
        interaction_kind: str = "auto",
    ) -> dict[str, Any]:
        out = Path(out_dir) if out_dir else (self.outputs_dir / "probes" / Path(html_path).stem)
        sub_eye = self.eyes.subject_eye  # Use DINOv2 if already loaded, else fast deterministic fallback
        if domain == "three":
            return probe_3d_multiview(html_path, out, width=width, height=height, subject_eye=sub_eye)
        if domain == "pixel":
            return probe_pixel_game(html_path, out, width=width, height=height, subject_eye=sub_eye)
        if domain == "web":
            return probe_web_app(html_path, out, width=width, height=height, interaction_kind=interaction_kind, subject_eye=sub_eye)
        return probe_2d_canvas_or_svg(html_path, out, width=width, height=height, subject_eye=sub_eye)

    def see_render(
        self,
        html_path: str,
        task_prompt: str,
        *,
        domain: str = "web",
        interaction_kind: str = "auto",
        module_ids: list[str] | None = None,
        out_dir: str | None = None,
        use_siglip_rubric: bool = True,
        vlm_url: str | None = None,
        vlm_model: str | None = None,
        vlm_api_key: str = "",
    ) -> dict[str, Any]:
        """Give a blind / text-only model a pair of prosthetic eyes on any rendered HTML5 artifact."""
        probe = self.probe_render(html_path, domain=domain, out_dir=out_dir, interaction_kind=interaction_kind)
        main_p = (probe.get("view_paths") or {}).get("main_34")
        if not main_p or not Path(main_p).exists():
            return {"ok": False, "error": "Probe failed to capture main_34 screenshot.", "probe": probe}
        sem_eye = None
        if use_siglip_rubric:
            try:
                self.eyes.ensure_semantic()
                sem_eye = self.eyes.semantic_eye
            except Exception:
                sem_eye = None
        vlm_cfg = VLMVisionConfig(url=vlm_url, model=vlm_model, api_key=vlm_api_key) if (vlm_url and vlm_model) else None
        crit = critique_render(
            domain=domain,
            task_prompt=task_prompt,
            probe_res=probe,
            main_image_path=main_p,
            interacted_image_path=(probe.get("view_paths") or {}).get("interacted"),
            subject_crop_path=(probe.get("view_paths") or {}).get("subject_crop"),
            semantic_eye=sem_eye,
            module_ids=module_ids,
            vlm_config=vlm_cfg,
        )
        return {**crit, "probe_ok": bool(probe.get("ok")), "view_paths": probe.get("view_paths"), "js_errors": probe.get("js_errors", [])}

    def assemble_modules(
        self,
        blueprint_dict: dict[str, Any],
        modules_list: list[dict[str, Any]],
        *,
        out_html: str | None = None,
        scene_params_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        subs = [SubdomainPlan(**s) for s in (blueprint_dict.get("subdomains") or [])]
        bp = MacroBlueprint(
            task_prompt=str(blueprint_dict.get("task_prompt", "")),
            domain=str(blueprint_dict.get("domain", "canvas")),
            width=int(blueprint_dict.get("width", 960)),
            height=int(blueprint_dict.get("height", 600)),
            outer_skin_cues=str(blueprint_dict.get("outer_skin_cues", "")),
            layered_target=dict(blueprint_dict.get("layered_target") or {}),
            scene_params=dict(blueprint_dict.get("scene_params") or {}),
            subdomains=subs,
        )
        if scene_params_patch:
            bp.scene_params.update(scene_params_patch)
        mods = [ModuleContract(**m) for m in modules_list]
        out_p = Path(out_html) if out_html else (self.outputs_dir / "assembled" / f"{bp.domain}_artifact.html")
        res = self.assembler.assemble(bp, mods, out_html=out_p)
        if res["ok"]:
            res["spatial_contracts"] = [extract_module_spatial_contract(m) for m in mods]
        return {k: v for k, v in res.items() if k != "html"} | {"html_length": len(res.get("html", ""))}

    def reflect(
        self,
        char_id: str,
        task_prompt: str,
        image_paths: dict[str, str],
        *,
        view_confidences: dict[str, float] | None = None,
        write_back: bool = True,
    ) -> dict[str, Any]:
        bundle = self._load_active_character(char_id, ensure_visual=True)
        task_vec = self.eyes.encode_text(task_prompt)

        view_vecs: dict[str, dict[str, np.ndarray]] = {}
        view_phys: dict[str, dict[str, Any]] = {}
        view_layered: dict[str, dict[str, Any]] = {}
        for vname, ipath in image_paths.items():
            if not Path(ipath).exists():
                continue
            vecs, phys = self.eyes.encode_image_7eyes_and_layered(ipath)
            view_vecs[vname] = vecs
            view_phys[vname] = phys
            view_layered[vname] = phys.get("layered") or {}

        if not view_vecs:
            return {"ok": False, "error": "No valid image paths provided for reflection."}

        primary_key = "main_34" if "main_34" in view_vecs else next(iter(view_vecs))
        if len(view_vecs) > 1:
            agg_vecs, merged_layered = aggregate_multiview_reflection(
                view_vecs, view_layered, view_confidences or {k: 1.0 for k in view_vecs}
            )
            cur_phys = dict(view_phys[primary_key])
            cur_phys["layered"] = merged_layered
        else:
            agg_vecs = view_vecs[primary_key]
            cur_phys = view_phys[primary_key]

        bbox: V5AestheticBlackBox = bundle["blackbox"]
        ref_out = bbox.reflect_layered(agg_vecs, cur_phys, task_vec, write_back=write_back)
        return {"ok": True, "char_id": char_id, "views_used": list(view_vecs.keys()), **ref_out}

    def record_experience(
        self,
        char_id: str,
        image_path: str,
        *,
        obs_id: str | None = None,
        medium: str = "lived_reality",
    ) -> dict[str, Any]:
        bundle = self._load_active_character(char_id, ensure_visual=False)
        vecs, _ = self.eyes.encode_image_7eyes_and_layered(image_path)
        v4_ocean = bundle["v4_ocean"]
        uid = v4_ocean._unique_obs_id(obs_id or Path(image_path).stem, v4_ocean.global_month + 1)
        v4_ocean.ocean.observe_multimodal(
            vecs,
            [vecs["semantic_eye"]],
            obs_id=uid,
            sem_labels=[f"live/{medium}"],
            vis_label="live",
        )
        v4_ocean.total_impressions += 1
        bundle["pending_delta_n"] += 1
        l3_audit = assert_zero_l3_dream_pollution(v4_ocean.ocean)
        return {
            "ok": True,
            "char_id": char_id,
            "obs_id": uid,
            "medium": medium,
            "pending_delta_n": bundle["pending_delta_n"],
            "l3_audit": l3_audit,
        }

    def export_character(self, char_id: str, export_dir: str, *, lightweight: bool = True) -> dict[str, Any]:
        bundle = self._load_active_character(char_id, ensure_visual=False)
        l3_audit = assert_zero_l3_dream_pollution(bundle["v4_ocean"].ocean)
        frozen_ok = assert_frozen_core_intact()

        dst = Path(export_dir) / char_id
        dst.mkdir(parents=True, exist_ok=True)
        ocean_dst = dst / "v5_ocean.pkl"
        equivalence: dict[str, Any] | None = None
        if lightweight:
            pack_res = pack_lightweight_ocean(bundle["v4_ocean"], ocean_dst)
            ocean_mb = round(float(pack_res["ocean_mb"]), 2)
            reloaded = load_v5_ocean(ocean_dst)
            equivalence = verify_lightweight_equivalence(bundle["v4_ocean"], reloaded)
        else:
            with ocean_dst.open("wb") as f:
                pickle.dump(bundle["v4_ocean"], f, protocol=pickle.HIGHEST_PROTOCOL)
            ocean_mb = round(ocean_dst.stat().st_size / 1_000_000, 2)

        if isinstance(bundle["model"], V5CrossEyeMemoryTransformer):
            bchain_dst = bundle["model"].export_v5_fp16(dst / "v5_bchain_fp16.pt", dict(bundle["meta"].get("cfg") or {}))
        else:
            src_b = Path(bundle["bundle_dir"]) / "bchain_fp16.pt"
            bchain_dst = dst / "bchain_fp16.pt"
            if src_b.exists():
                shutil.copy2(src_b, bchain_dst)
        bchain_mb = round(bchain_dst.stat().st_size / 1_000_000, 2) if bchain_dst.exists() else 0.0
        total_mb = round(ocean_mb + bchain_mb, 2)

        cert = {
            "version": "v5.3_release1_export",
            "char_id": char_id,
            "is_v5_semantic_field": bundle["is_v5"],
            "lightweight": bool(lightweight),
            "ocean_mb": ocean_mb,
            "bchain_mb": bchain_mb,
            "total_mb": total_mb,
            "equivalence": equivalence,
            "l3_audit": l3_audit,
            "frozen_core_ok": frozen_ok["ok"],
            "frame_lookup_subset": bundle.get("frame_lookup") or {},
        }
        (dst / "v5_manifest.json").write_text(json.dumps(cert, ensure_ascii=False, indent=2), encoding="utf-8")
        public_cert = {k: v for k, v in cert.items() if k != "frame_lookup_subset"}
        return {
            "ok": True,
            "export_path": str(dst),
            "lightweight": bool(lightweight),
            "ocean_mb": ocean_mb,
            "bchain_mb": bchain_mb,
            "total_mb": total_mb,
            "equivalence": equivalence,
            "certificate": public_cert,
        }


# ---------------------------------------------------------------------------
# Zero-Dependency Pure-Python Stdio JSON-RPC 2.0 MCP Server
# ---------------------------------------------------------------------------
MCP_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "ocean_list_characters",
        "description": "List available VisualOcean V5 / Alpha 1.0 characters and their readiness status.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "ocean_conceive",
        "description": "Macro Pass (0-token): strike a character's sealed Aesthetic DNA black box with a task prompt to obtain 4-layer physical coordinates, SCENE_PARAMS, subdomain ABI plan, and character-owned Visual Memory Chips.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "task_prompt": {"type": "string"},
                "domain": {"type": "string", "enum": ["three", "canvas", "svg", "pixel", "web"]},
                "enable_v4_d10_ablation": {"type": "boolean"},
            },
            "required": ["char_id", "task_prompt"],
        },
    },
    {
        "name": "ocean_assemble_modules",
        "description": "Validate the V5 module ABI with a static Node.js JS syntax pre-check when Node.js is available. Assemble one HTML5 artifact with window.__voCamera, window.__voProbe, and window.SCENE_PARAMS, and return extracted spatial_contracts handoff metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "blueprint": {"type": "object"},
                "modules": {"type": "array", "items": {"type": "object"}},
                "out_html": {"type": "string"},
                "scene_params_patch": {"type": "object"},
            },
            "required": ["blueprint", "modules"],
        },
    },
    {
        "name": "ocean_probe_render",
        "description": "Run headless Chromium CDP creation self-check probe: 3D multi-view (3/4 + side + subject crop + contact sheet), 2D/SVG animation check, Web DOM geometry X-ray, or Pixel game auto-start gameplay probe.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "html_path": {"type": "string"},
                "domain": {"type": "string", "enum": ["three", "canvas", "svg", "pixel", "web"]},
                "interaction_kind": {"type": "string", "enum": ["auto", "web", "ppt", "wheel"]},
                "out_dir": {"type": "string"},
            },
            "required": ["html_path"],
        },
    },
    {
        "name": "ocean_see_render",
        "description": "Prosthetic Vision Eye for text-only or multimodal models: renders an HTML5 artifact in headless Chromium, runs deterministic DOM/SVG geometry & craft X-ray + CPU SigLIP2 craft rubrics + optional pluggable VLM critic, and returns a pixel-exact sight_summary, craft_score (0-100), and module-targeted surgical fix list.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "html_path": {"type": "string"},
                "task_prompt": {"type": "string"},
                "domain": {"type": "string", "enum": ["three", "canvas", "svg", "pixel", "web"]},
                "interaction_kind": {"type": "string", "enum": ["auto", "web", "ppt", "wheel"]},
                "module_ids": {"type": "array", "items": {"type": "string"}},
                "out_dir": {"type": "string"},
                "use_siglip_rubric": {"type": "boolean"},
                "vlm_url": {"type": "string"},
                "vlm_model": {"type": "string"},
                "vlm_api_key": {"type": "string"},
            },
            "required": ["html_path", "task_prompt"],
        },
    },
    {
        "name": "ocean_reflect",
        "description": "Run 7-eye + 4-layer + view-aware multi-view reflection on rendered frames against a character's sealed Aesthetic DNA black box. Returns settled status, occlusion alerts, and objective layered physical deltas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "task_prompt": {"type": "string"},
                "image_paths": {"type": "object", "additionalProperties": {"type": "string"}},
                "view_confidences": {"type": "object", "additionalProperties": {"type": "number"}},
                "write_back": {"type": "boolean"},
            },
            "required": ["char_id", "task_prompt", "image_paths"],
        },
    },
    {
        "name": "ocean_record_experience",
        "description": "Record a finished creation or live visual experience back into the character's living A-chain ocean (with ΔN tracking & L3 dream firewall verification).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "image_path": {"type": "string"},
                "obs_id": {"type": "string"},
                "medium": {"type": "string"},
            },
            "required": ["char_id", "image_path"],
        },
    },
    {
        "name": "ocean_export_character",
        "description": "Export a verified portable VisualOcean V5 character bundle (~50 MB lightweight mode by default) with frozen-core, retrieval-equivalence, and zero-L3-pollution integrity certificate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "export_dir": {"type": "string"},
                "lightweight": {"type": "boolean"},
            },
            "required": ["char_id", "export_dir"],
        },
    },
]


class StdioMCPServer:
    """Zero-dependency MCP stdio JSON-RPC 2.0 server (supports NDJSON & Content-Length framing)."""

    def __init__(self, service: VisualOceanV5Service) -> None:
        self.service = service
        self._use_content_length = False
        # Shield protocol stdout from any accidental library print() calls
        self._proto_out = sys.stdout.buffer
        sys.stdout = sys.stderr

    def dispatch_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and expect no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "visualocean-mcp", "version": "5.0.0-alpha1.1"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS_SPEC}
            elif method == "tools/call":
                tname = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                out = self._call_tool(tname, args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "isError": not bool(out.get("ok", True)),
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            _log(f"Error handling {method}: {exc}\n{traceback.format_exc()}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        s = self.service
        if name == "ocean_list_characters":
            return s.list_characters()
        if name == "ocean_conceive":
            return s.conceive(
                args["char_id"],
                args["task_prompt"],
                domain=args.get("domain"),
                enable_v4_d10_ablation=bool(args.get("enable_v4_d10_ablation", False)),
            )
        if name == "ocean_assemble_modules":
            return s.assemble_modules(
                args["blueprint"],
                args["modules"],
                out_html=args.get("out_html"),
                scene_params_patch=args.get("scene_params_patch"),
            )
        if name == "ocean_probe_render":
            return s.probe_render(
                args["html_path"],
                domain=args.get("domain", "three"),
                out_dir=args.get("out_dir"),
                interaction_kind=args.get("interaction_kind", "auto"),
            )
        if name == "ocean_see_render":
            return s.see_render(
                args["html_path"],
                args["task_prompt"],
                domain=args.get("domain", "web"),
                interaction_kind=args.get("interaction_kind", "auto"),
                module_ids=args.get("module_ids"),
                out_dir=args.get("out_dir"),
                use_siglip_rubric=bool(args.get("use_siglip_rubric", True)),
                vlm_url=args.get("vlm_url"),
                vlm_model=args.get("vlm_model"),
                vlm_api_key=str(args.get("vlm_api_key", "")),
            )
        if name == "ocean_reflect":
            return s.reflect(
                args["char_id"],
                args["task_prompt"],
                args["image_paths"],
                view_confidences=args.get("view_confidences"),
                write_back=bool(args.get("write_back", True)),
            )
        if name == "ocean_record_experience":
            return s.record_experience(
                args["char_id"],
                args["image_path"],
                obs_id=args.get("obs_id"),
                medium=args.get("medium", "lived_reality"),
            )
        if name == "ocean_export_character":
            return s.export_character(
                args["char_id"],
                args["export_dir"],
                lightweight=bool(args.get("lightweight", True)),
            )
        raise ValueError(f"Unknown MCP tool: {name}")

    def _read_message(self) -> dict[str, Any] | None:
        buf = sys.stdin.buffer
        line = buf.readline()
        if not line:
            return None
        s = line.decode("utf-8", errors="replace").strip()
        if not s:
            return {}
        if s.lower().startswith("content-length:"):
            self._use_content_length = True
            length = int(s.split(":", 1)[1].strip())
            # Consume remaining headers until blank line
            while True:
                hdr = buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = buf.read(length)
            return json.loads(body.decode("utf-8"))
        return json.loads(s)

    def _write_message(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        out = self._proto_out
        if self._use_content_length:
            out.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii"))
            out.write(raw)
        else:
            out.write(raw + b"\n")
        out.flush()

    def serve_forever(self) -> None:
        _log("visualocean-mcp v5.0.0-alpha1.1 ready on stdio")
        while True:
            msg = self._read_message()
            if msg is None:
                break
            if not msg:
                continue
            resp = self.dispatch_request(msg)
            if resp is not None:
                self._write_message(resp)


def main() -> None:
    svc = VisualOceanV5Service()
    StdioMCPServer(svc).serve_forever()


if __name__ == "__main__":
    main()
