"""VisualOcean V6.2 — Universal Zero-Image CPU-Capable MCP & MCP-App (SEP-1865) Server.

Shared across Antigravity (Plugin + MCP App Side Pane/Sidebar), DeepSeek Harness (`dsh-visual-ocean`),
Codex (`[mcp_servers.visualocean]`), and Pi (`extensions/visualocean.ts`).

Features:
  - Shared Persistent Settings (`~/.visualocean/runtime_settings.json`):
      * One-Click Service Enable/Standby (`enabled`)
      * Active Character Bundle Dropdown (`active_character`)
      * Interference Rheostat (`interference_strength`: 0..100, non-coercive, zero `MUST`)
  - Live Thinking-Graph Event Telemetry (`~/.visualocean/live_events.jsonl` + memory ring buffer)
  - Full MCP Apps (SEP-1865) Support:
      * `ui://visualocean/app.html` (`text/html;profile=mcp-app`)
      * `vo_v6_open_console` (`aux_pane` right side pane + `global` left sidebar entrypoints)
      * `vo_v6_app_control` (app-only UI control tool for service toggle, dropdown, rheostat, live pulse)
  - Full V6.2 Sealed Memory Tools:
      * `vo_v6_list_characters`, `vo_v6_conceive`, `vo_v6_recall_entity`,
        `vo_v6_spatial_prior`, `vo_v6_layer_step_recall`, `vo_v6_assemble`, `vo_v6_reflect`
"""

from __future__ import annotations

from collections import deque
import copy
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback
from typing import Any
from uuid import uuid4

import numpy as np

REPO_ROOT = Path(os.environ.get("VISUALOCEAN_ROOT") or Path(__file__).resolve().parent.parent)
ALPHA11_ROOT = REPO_ROOT
ALPHA10_ROOT = Path(os.environ.get("VISUALOCEAN_ALPHA10_ROOT") or REPO_ROOT)
_CODE_ROOT = (ALPHA10_ROOT / "code") if (ALPHA10_ROOT / "code").exists() else REPO_ROOT
for _p in (
    ALPHA11_ROOT,
    _CODE_ROOT,
    _CODE_ROOT / "phase2",
    _CODE_ROOT / "phase4",
    _CODE_ROOT / "v4_train",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import comp_eye_v2 as _comp_mod
import entropy_eye_v7 as _ent_mod
import five_eye_ocean_v5 as _five_mod
import visual_eyes_v4 as _vis_mod

_CORP_DIR = REPO_ROOT / "phase4" / "corpora"
if not (_CODE_ROOT / "phase4" / "corpora" / "frozen_semantic_eye_means_p2.npz").exists() and _CORP_DIR.exists():
    _vis_mod.FROZEN_EYE_MEANS_NPZ = _CORP_DIR / "frozen_eye_means_p2.npz"
    _comp_mod.COMP_V2_MEANS_NPZ = _CORP_DIR / "frozen_comp_v2_means_p2.npz"
    _ent_mod.FROZEN_ENTROPY_V7_MEANS_NPZ = _CORP_DIR / "frozen_entropy_v7_means_p2.npz"
    _five_mod.SIGLIP2_MEANS_NPZ = _CORP_DIR / "frozen_semantic_eye_means_p2.npz"
    _five_mod.SPACE_MEANS_NPZ = _CORP_DIR / "frozen_space_eye_means_p2.npz"

from v5.contracts import ModuleContract, assert_frozen_core_intact
from v5.visualocean_mcp import _Lazy7EyeSuite
from v6.assembler_v6 import assemble_v62_2d_html, assemble_v62_three_html
from v6.bchain_v6 import V6UnifiedMemoryTransformer
from v6.blueprint_v6 import V6SealedEngine
from v6.bundle_io import SAFE_BCHAIN_TENSORS, SAFE_BUNDLE_FILES
from v6.contracts_v6 import ALPHA11_CHARS_V6_DIR
from v6.design_tokens import (
    compute_scope_rev,
    derive_semantic_tokens,
    normalize_scope,
    scan_code_color_consistency,
    write_w3c_design_tokens_file,
)
from v6.ocean_v6 import PORTABLE_PAIR_LIMIT, VisualOceanV6
from v6.planner_v6 import (
    build_dynamic_interface_schema,
    build_v62_elastic_blueprint,
    extract_prompt_noun_phrases,
)
from v6.promax_blueprint import (
    PROMAX_DEFAULT_STRENGTH,
    audit_foveated_multiscale,
    audit_project_code_density,
    audit_stage_output,
    audit_visual_complexity,
    blueprint_for_medium,
    build_promax_construction_plan,
    build_structural_blueprint_for_entity,
    decompose_archetype_from_v64,
    derive_entropy_reference_spectrum,
    mask_hud_peripheral_zones,
    recall_emergent_hud_from_memory,
)
from v6.security import (
    sanitize_entity_dict,
    sanitize_label,
    sanitize_palette,
    validate_read_code_paths,
    validate_read_image_path,
    validate_write_html_path,
)

SERVER_VERSION = "6.4.0"
CREATOR_ENGINE_VERSION = "6.4.0"
APP_URI = "ui://visualocean/app.html"
_BUNDLE_FILES = SAFE_BUNDLE_FILES
_MANIFESTS = ("v6_manifest.json", "manifest_v6.json")
_OPTIONAL_V64_FILES = (
    "v64_seven_eye_entities.safetensors",
    "v64_seven_eye_entities.json.gz",
    "v63_scene_extensions.safetensors",
    "v63_scene_extensions.json.gz",
    "v63_extensions.safetensors",
    "v63_extensions.json.gz",
)
DEFAULT_APP_HTML_PATH = ALPHA11_ROOT / "v6" / "ui" / "visualocean_app.html"
SHARED_STATE_DIR = Path(os.environ.get("VISUALOCEAN_DATA_DIR") or (Path.home() / ".visualocean"))
SETTINGS_PATH = SHARED_STATE_DIR / "runtime_settings.json"
EVENTS_PATH = SHARED_STATE_DIR / "live_events.jsonl"
V64_SESSIONS_DIR = SHARED_STATE_DIR / "v64_sessions"

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "active_character": "B1_V6.2",
    "interference_strength": 60,  # 0..100 rheostat
    "hdr_mode": "auto",           # "auto" | "on" | "off"
    "creator_mode": "auto",       # "auto" | "off" | "standard" | "pro"
    "default_modality": "three",
    "updated_at": 0.0,
}


CREATOR_MODE_SPECS: dict[str, dict[str, Any]] = {
    "auto": {
        "label_cn": "AUTO（V6.4包自动走Pro / V6.2走轻量）",
        "recommended_strength": None,
    },
    "off": {
        "label_cn": "OFF（关闭对照基线）",
        "recommended_strength": None,
    },
    "standard": {
        "label_cn": "STANDARD（观众下限 · 单轮冻结）",
        "recommended_strength": None,
    },
    "pro": {
        "label_cn": "PRO（创作者流程 · 审视复核冻结）",
        "recommended_strength": None,
    },
    "promax": {
        "label_cn": "PROMAX（深度记忆 · 七眼拆件与复杂度审计）",
        "recommended_strength": PROMAX_DEFAULT_STRENGTH,
    },
    "promaaaaaax": {
        "label_cn": "PROMAAAAAAX（微距频谱 · 三频段弹性门禁）",
        "recommended_strength": PROMAX_DEFAULT_STRENGTH,
    },
    "promaaaaaaaaaax_no_mercy": {
        "label_cn": "PRO MAAAAAAAAAAX No Mercy（用户授权硬规则 · 最多6轮）",
        "recommended_strength": PROMAX_DEFAULT_STRENGTH,
    },
}

_CREATOR_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "off": "off",
    "standard": "standard",
    "std": "standard",
    "pro": "pro",
    "promax": "promax",
    "promaaaaaax": "promaaaaaax",
    "promax_ultra": "promaaaaaax",
    "promax_plus": "promaaaaaax",
    "promax+": "promaaaaaax",
    "promaaaaaaaaaax_no_mercy": "promaaaaaaaaaax_no_mercy",
    "pro_maaaaaaaaaax_no_mercy": "promaaaaaaaaaax_no_mercy",
    "promaaaaaaaaaaxnomercy": "promaaaaaaaaaax_no_mercy",
    "no_mercy": "promaaaaaaaaaax_no_mercy",
    "nomercy": "promaaaaaaaaaax_no_mercy",
}

_NO_MERCY = "promaaaaaaaaaax_no_mercy"
_ELASTIC = "promaaaaaax"
_GATE_LIMITS = {_ELASTIC: 5, _NO_MERCY: 6}


def _normalize_hdr_mode(val: Any) -> str:
    s = str(val or "auto").strip().lower()
    return s if s in ("auto", "on", "off") else "auto"


def _normalize_creator_mode(val: Any, *, strict: bool = False) -> str:
    """Strictly normalize V6.4 creator modes via explicit allowlisted enum/aliases (ZERO fuzzy substring matching)."""
    raw = str("" if val is None else val).strip()
    if not raw:
        if strict:
            raise ValueError("creator_mode must be a non-empty mode name")
        return "auto"
    key = re.sub(r"[\s\-_]+", "_", raw.lower()).strip("_")
    mapped = _CREATOR_MODE_ALIASES.get(key)
    if mapped is not None:
        return mapped
    compact_key = key.replace("_", "")
    mapped_compact = _CREATOR_MODE_ALIASES.get(compact_key)
    if mapped_compact is not None:
        return mapped_compact
    if strict:
        raise ValueError(f"Unsupported creator_mode {val!r}; expected one of {list(CREATOR_MODE_SPECS)}")
    return "auto"


def _float_or_default(val: Any, default: float) -> float:
    """Return float(val) unless val is None or non-finite (explicitly preserves valid 0.0 values!)."""
    if val is None:
        return float(default)
    try:
        f = float(val)
        return f if math.isfinite(f) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _extract_rendered_luminance(phys: dict[str, Any] | None) -> float | None:
    """Read real Rec.709 luminance (`mean_luminance`) from physical stats without fabricating 50.0 when missing."""
    if not isinstance(phys, dict):
        return None
    lum = phys.get("luminance")
    if not isinstance(lum, dict):
        return None
    raw = lum.get("mean_luminance")
    if raw is None:
        raw = lum.get("mean")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return round(val, 1) if math.isfinite(val) else None


def _model_visible_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Return model-facing runtime settings with Standard/Pro double-blind parity preserved."""
    out = {k: settings[k] for k in DEFAULT_SETTINGS if k in settings and k != "updated_at"}
    if out.get("creator_mode") in ("standard", "pro"):
        out["creator_mode"] = "v64_creator"
    return out


def _log(msg: str) -> None:
    sys.stderr.write(f"[visualocean-v6-mcp] {msg}\n")
    sys.stderr.flush()


def load_shared_settings() -> dict[str, Any]:
    out = dict(DEFAULT_SETTINGS)
    try:
        if SETTINGS_PATH.exists():
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                out.update(raw)
    except Exception:
        pass
    out["enabled"] = bool(out.get("enabled", True))
    out["interference_strength"] = max(0, min(100, int(out.get("interference_strength", 60))))
    out["active_character"] = str(out.get("active_character") or "B1_V6.2")
    out["hdr_mode"] = _normalize_hdr_mode(out.get("hdr_mode", "auto"))
    out["creator_mode"] = _normalize_creator_mode(out.get("creator_mode", "auto"))
    return out


def save_shared_settings(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_shared_settings()
    old_mode = cur["creator_mode"]
    for k in ("enabled", "active_character", "interference_strength", "hdr_mode", "creator_mode", "default_modality"):
        if k in patch and patch[k] is not None:
            cur[k] = patch[k]
    cur["enabled"] = bool(cur["enabled"])
    cur["interference_strength"] = max(0, min(100, int(cur["interference_strength"])))
    cur["hdr_mode"] = _normalize_hdr_mode(cur.get("hdr_mode", "auto"))
    cur["creator_mode"] = _normalize_creator_mode(cur.get("creator_mode", "auto"))
    if cur["creator_mode"] != old_mode:
        # Another process may switch away AND back between two calls to this worker.
        cur["mode_epoch"] = uuid4().hex
    cur["updated_at"] = round(time.time(), 3)
    SHARED_STATE_DIR.mkdir(parents=True, exist_ok=True)
    # A browser companion and several MCP processes may save settings concurrently.
    with tempfile.NamedTemporaryFile(dir=SHARED_STATE_DIR, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        json.dump(cur, f, ensure_ascii=False, indent=2)
    try:
        tmp.replace(SETTINGS_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    return cur


def append_live_event(ev: dict[str, Any]) -> dict[str, Any]:
    rec = {"ts": round(time.time(), 3), **ev}
    try:
        SHARED_STATE_DIR.mkdir(parents=True, exist_ok=True)
        with EVENTS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # Keep file compact (last 120 lines)
        if EVENTS_PATH.stat().st_size > 160_000:
            lines = EVENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
            EVENTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass
    return rec


def read_recent_events(limit: int = 24) -> list[dict[str, Any]]:
    if not EVENTS_PATH.exists():
        return []
    try:
        lines = EVENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        out = []
        for ln in lines:
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
        return out
    except Exception:
        return []


def strength_band_guidance(strength: int, bp_v6: dict[str, Any], *, round_idx: int = 1, reflection: dict[str, Any] | None = None, rendered_phys: dict[str, Any] | None = None) -> dict[str, Any]:
    """Translate the user's 0..100 Rheostat into non-coercive (zero `MUST`) aesthetic guidance."""
    s = max(0, min(100, int(strength)))
    atm = bp_v6.get("scene_atmosphere") or {}
    pal = sanitize_palette(atm.get("chromatic_palette"), max_items=5)
    t_luma = atm.get("mean_luminance", 42.0)
    t_wc = atm.get("warm_cool_index", 0.0)
    t_rough = atm.get("roughness_mean", 0.5)
    hdr = atm.get("hdr_profile") or {}
    hdr_note = ""
    if hdr.get("active"):
        pt_v = float(hdr.get("recommended_point_light", 0.0))
        pt_part = f" and strong local emissive/point light (~{pt_v})" if pt_v > 0 else ""
        hdr_note = (
            f" HDR dynamic-range optics are active ({hdr.get('trigger_reason')}): preserve deep shadow floors "
            f"(ambient ~{hdr.get('recommended_ambient')}, key:fill ~{hdr.get('key_fill_ratio')}:1{pt_part}) "
            f"instead of flattening the frame into mid-gray."
        )

    if s == 0:
        return {
            "round": round_idx,
            "strength": 0,
            "band": "bypass_silent",
            "hard_binding": False,
            "guidance_text": "VisualOcean rheostat is at 0% (silent observation mode). Create freely with your own aesthetic judgment.",
        }

    if round_idx >= 2 and reflection is not None:
        base = V6SealedEngine.format_soft_guidance(reflection, bp_v6, round_idx=2, rendered_phys=rendered_phys)
        base["strength"] = s
        base["band"] = "round2_user_choice"
        return base

    if s <= 35:
        band = "gentle_whisper"
        text = (
            f"Character Memory Whisper (Rheostat {s}% — Light Creative Buffer): "
            f"You may draw subtle inspiration from this character's lived mood (luminance ~{t_luma}/100, "
            f"warm-cool {t_wc:+.2f}, tones {pal[:4]}), while keeping full artistic freedom.{hdr_note}"
        )
    elif s <= 70:
        band = "balanced_resonance"
        text = (
            f"Character Memory Resonance (Rheostat {s}% — Balanced Intuition): "
            f"Let this character's lived atmosphere shape the scene naturally: luminance around {t_luma}/100, "
            f"warm-cool balance near {t_wc:+.2f}, surface roughness ~{t_rough}, and signature tones {pal[:5]}. "
            f"Feel free to pull extra entity or spatial memories mid-thought whenever helpful.{hdr_note}"
        )
    else:
        band = "deep_immersion"
        text = (
            f"Character Memory Immersion (Rheostat {s}% — Deep Experiential Resonance, Non-Coercive): "
            f"Lean richly and vividly into this character's lived sensory world — echo its luminance (~{t_luma}/100), "
            f"warm-cool signature ({t_wc:+.2f}), material roughness (~{t_rough}), palette {pal[:5]}, and multimodal "
            f"3D spatial peaks closely so its distinct artistic voice shines through unmistakably.{hdr_note}"
        )
    return {
        "round": round_idx,
        "strength": s,
        "band": band,
        "hard_binding": False,
        "user_choice_note": "Final preference always belongs to the user.",
        "guidance_text": text,
    }


def _bundle_counts(meta: dict[str, Any]) -> dict[str, int | None]:
    """Read modern, legacy and nested counters without deserializing either ocean."""
    def number(*values: Any) -> int | None:
        return next((v for v in values if type(v) is int and v >= 0), None)

    def section(obj: dict[str, Any], key: str) -> dict[str, Any]:
        value = obj.get(key)
        return value if isinstance(value, dict) else {}

    audit = (
        section(section(meta, "bundle_breakdown"), "audit")
        or section(meta, "reload_audit")
        or section(meta, "reload_audit_v62")
    )
    counts = section(section(meta, "memory_profile"), "entity_counts")
    v62_proj = section(meta, "v62_compat_projection")
    v64_info = section(meta, "v64_seven_eye")
    entities = number(
        section(audit, "level2_entity_audit").get("total_prototypes"),
        v62_proj.get("compat_protos"),
        counts.get("total_prototypes"), meta.get("num_entity_prototypes"), meta.get("entity_prototypes"),
    )
    pairs = number(audit.get("spatial_pairs"), v62_proj.get("compat_spatial_pairs"), counts.get("spatial_pairs"),
                   meta.get("num_spatial_pairs"), meta.get("spatial_pairs"))
    # Older portable exports recorded the pre-prune total in the audit.
    trained = number(audit.get("training_spatial_pairs"), counts.get("training_spatial_pairs"), pairs)
    if "training_spatial_pairs" not in audit and pairs is not None and (audit or counts):
        pairs = min(pairs, PORTABLE_PAIR_LIMIT)
    out: dict[str, int | None] = {"num_entities": entities, "num_spatial_pairs": pairs, "training_spatial_pairs": trained}
    if v64_info:
        out["v64_total_nodes"] = number(v64_info.get("total_nodes"))
        out["v64_spatial_pairs"] = number(v64_info.get("spatial_pairs"))
    return out


def _incomplete_gate_result(
    *, mode: str, current: int, character: str, strength: int, revision: dict[str, Any],
    failures: list[tuple[str, str, str]], code_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """No frame, no trusted baseline, or no rounds left: never imply a visual pass."""
    hard = mode == _NO_MERCY
    limit = _GATE_LIMITS[mode]
    retry = current < limit
    if hard:
        status = "NO_MERCY_BLOCKED_DO_NOT_DELIVER" if retry else "NO_MERCY_FAILED_AT_CAP"
    else:
        status = "REVISION_REQUIRED" if retry else "UNRESOLVED_AT_CAP"
    blockers = [reason for _, _, reason in failures]
    rounds = {
        "round_evaluated": current, "max_rounds": limit,
        "next_round": current + int(retry), "needs_revision": retry,
    }
    gate = {
        "policy": "no_mercy_hard_rule_gate" if hard else "memory_anchored_elastic_gate",
        "hard_enforcement": hard, "status": status, "gate_passed": False,
        "delivery_approved": False, "stagnation_detected": False, "hi_texture_delta_vs_prev": None,
        "blocking_reasons": blockers, "round_budget": {"current": current, "max": limit},
    }
    result = {
        "active": True, "character": character, **revision, **rounds,
        "settled": False, "gate_status": status, "interference_strength": strength,
        "v64_craft_audit": {
            **rounds, "weakest_link_veto": True, "elastic_gate": gate,
            "failed_dimensions": [
                {"dimension": dim, "code": code, "value": None, "threshold": None, "advice": reason}
                for dim, code, reason in failures
            ],
        },
        "recommend_candidate_b": retry,
        "soft_guidance": {
            "round": current, "strength": strength, "hard_binding": hard,
            "band": "no_mercy_hard_gate" if hard else "memory_anchored_elastic_gate",
            "guidance_text": f"[{status} ({current}/{limit})] Visual verification incomplete: {'; '.join(blockers)}",
        },
        "decision_owner": "user",
    }
    if hard:
        result["delivery_approved"] = False
    if code_audit is not None:
        result["code_color_audit"] = code_audit
    return result


class VisualOceanV62Service:
    """In-process & stdio-MCP V6.2 sealed service (100% CPU-capable, zero reference images)."""

    def __init__(self, *, device: str = "cpu", chars_dir: Path | None = None) -> None:
        assert_frozen_core_intact()
        self.device = device
        self.chars_dir = Path(chars_dir or ALPHA11_CHARS_V6_DIR).expanduser().resolve()
        self.eyes = _Lazy7EyeSuite(device=device)
        self._engines: dict[str, V6SealedEngine] = {}
        self._v64_engines: dict[str, Any] = {}
        self._text_vec_cache: dict[str, np.ndarray] = {}
        self._scope_states: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(read_recent_events(32), maxlen=64)
        self._boot_ts = time.time()
        self._fixed_payload_cache: tuple[str, float, dict[str, Any]] | None = None
        self._worker_overrides: dict[str, str] = {}

    def _current_settings(self) -> dict[str, Any]:
        """Workers may narrow a live session; they cannot wake it or authorize/revoke hard rules."""
        st = load_shared_settings()
        if self._is_globally_silenced(st):
            return st
        ov = self._worker_overrides
        if ov:
            if "VISUALOCEAN_CREATOR_MODE" in ov:
                cm = _normalize_creator_mode(ov["VISUALOCEAN_CREATOR_MODE"])
                if cm == "off" or _NO_MERCY not in (cm, st["creator_mode"]):
                    st["creator_mode"] = cm
            if "VISUALOCEAN_CHARACTER" in ov:
                st["active_character"] = ov["VISUALOCEAN_CHARACTER"]
            if "VISUALOCEAN_STRENGTH" in ov:
                try:
                    st["interference_strength"] = max(0, min(100, int(ov["VISUALOCEAN_STRENGTH"])))
                except ValueError:
                    pass
            if "VISUALOCEAN_HDR_MODE" in ov:
                st["hdr_mode"] = _normalize_hdr_mode(ov["VISUALOCEAN_HDR_MODE"])
        return st

    @staticmethod
    def _sync_scope_policy(sc: dict[str, Any], st: dict[str, Any]) -> None:
        """Keep module bindings, but never reuse gates or evidence across mode changes."""
        key = (st["creator_mode"], st.get("mode_epoch"))
        if sc.get("control_key", key) != key:
            for field in ("creator_mode", "v64_frozen", "promax_plan", "promax_hud", "promaaaaaax_spectrum"):
                sc.pop(field, None)
            sc["reflect_count"] = 0
            sc["reflect_history"] = []
        sc["control_key"] = key

    @staticmethod
    def _is_globally_silenced(st: dict[str, Any]) -> bool:
        return (
            (not bool(st.get("enabled", True)))
            or (int(st.get("interference_strength", 0)) == 0)
            or (st.get("creator_mode") == "off")
        )

    @staticmethod
    def _effective_strength(
        strength: int | None,
        st: dict[str, Any],
        *,
        explicit_non_default_scope: bool = False,
    ) -> int:
        if VisualOceanV62Service._is_globally_silenced(st):
            return 0
        if strength is None:
            return int(st["interference_strength"])
        return max(0, min(100, int(strength)))

    def _scope_rev_status(
        self,
        *,
        norm_scope: str,
        cid: str,
        eff_strength: int,
        eff_hdr_mode: str,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        prev = self._scope_states.get(norm_scope)
        if prev is not None and "rev" not in prev:  # a pre-conceive gate has no bound palette
            prev = None
        prev_pal = prev["palette"] if prev else []
        cur_rev = compute_scope_rev(
            character=cid,
            strength=eff_strength,
            hdr_mode=eff_hdr_mode,
            scope=norm_scope,
            palette=prev_pal,
        )
        exp = str(expected_rev or "").strip().lower()
        changed = False
        prev_rev = None
        if prev is not None:
            prev_rev = prev["rev"]
            if prev["character"] != cid or prev["strength"] != eff_strength or prev["hdr_mode"] != eff_hdr_mode:
                changed = True
        if exp and exp != cur_rev:
            changed = True
            prev_rev = exp
        info: dict[str, Any] = {"scope": norm_scope, "rev": cur_rev, "rev_changed": changed}
        if changed:
            info["previous_rev"] = prev_rev
            info["rev_notice"] = (
                f"Scope '{norm_scope}' visual revision changed ({prev_rev} -> {cur_rev}; "
                f"character={cid}, strength={eff_strength}%). Apply updated cues only to upcoming steps "
                "and ask the user before rewriting existing project files."
            )
        return info

    def _fixed_payload_section(self, section: str) -> dict[str, Any] | None:
        raw_path = os.environ.get("VISUALOCEAN_FIXED_PAYLOAD", "").strip()
        if not raw_path:
            return None
        p = Path(raw_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"VISUALOCEAN_FIXED_PAYLOAD not found: {p}")
        mtime = p.stat().st_mtime
        if self._fixed_payload_cache is None or self._fixed_payload_cache[0] != str(p) or self._fixed_payload_cache[1] != mtime:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("VISUALOCEAN_FIXED_PAYLOAD must contain a JSON object")
            self._fixed_payload_cache = (str(p), mtime, data)
        payload = self._fixed_payload_cache[2].get(section)
        if not isinstance(payload, dict):
            raise KeyError(f"VISUALOCEAN_FIXED_PAYLOAD missing dict section {section!r}")
        return copy.deepcopy(payload)

    def _emit(self, kind: str, **payload: Any) -> dict[str, Any]:
        ev = append_live_event({"kind": kind, **payload})
        self._events.append(ev)
        return ev

    def _encode_text_cached(self, text: str) -> np.ndarray:
        key = str(text).strip()
        if key not in self._text_vec_cache:
            self._text_vec_cache[key] = self.eyes.encode_text(key).astype(np.float32)
        return self._text_vec_cache[key]

    def _bundle_path(self, name: str) -> Path:
        """A tool may select a complete, installed bundle by a single directory name."""
        if (not isinstance(name, str) or not name or name.startswith(".")
                or name != name.strip() or name.endswith(".")
                or any(c in "/\\:" or ord(c) < 32 for c in name)):
            raise ValueError("Expected a character name, not a path")
        folder = self.chars_dir / name
        if folder.resolve() != folder:
            raise ValueError("Linked character directories are not supported")
        for filename in _BUNDLE_FILES + _MANIFESTS:
            member = folder / filename
            if filename in _MANIFESTS and not member.exists():
                continue
            if not member.is_file():
                raise FileNotFoundError(f"Incomplete or missing V6 character bundle: {name}")
            if member.resolve() != member:
                raise ValueError("Linked character files are not supported")
        return folder

    def _installed(self) -> list[Path]:
        folders = []
        if self.chars_dir.is_dir():
            for entry in sorted(self.chars_dir.iterdir()):
                try:
                    folders.append(self._bundle_path(entry.name))
                except (OSError, ValueError, RuntimeError):
                    continue
        return folders

    @staticmethod
    def _preferred(names: list[str], configured: str) -> str:
        for candidate in (configured, DEFAULT_SETTINGS["active_character"]):
            if candidate in names:
                return candidate
        return names[0] if names else DEFAULT_SETTINGS["active_character"]

    def _resolve_character(self, character: str | None = None) -> str:
        if character:
            try:
                return self._bundle_path(character).name
            except FileNotFoundError:
                _log(f"Unknown character {character!r}, using the active character")
        configured = load_shared_settings()["active_character"]
        try:
            return self._bundle_path(configured).name
        except (OSError, ValueError, RuntimeError):
            return self._preferred([p.name for p in self._installed()], configured)

    def _get_engine(self, character: str) -> V6SealedEngine:
        cid = character
        if cid not in self._engines:
            cdir = self._bundle_path(cid)
            ocean = VisualOceanV6.load_portable_bundle(cdir, allow_legacy_pickle=False)
            model = V6UnifiedMemoryTransformer.load_v6_checkpoint(cdir / SAFE_BCHAIN_TENSORS, device=self.device)
            self._engines[cid] = V6SealedEngine(ocean, model, device=self.device)
        return self._engines[cid]

    def _has_v64_seven_eye(self, character: str) -> bool:
        try:
            cdir = self._bundle_path(character)
        except (OSError, ValueError, FileNotFoundError):
            return False
        return (cdir / "v64_seven_eye_entities.safetensors").is_file() and (cdir / "v64_seven_eye_entities.json.gz").is_file()

    def _get_v64_engine(self, character: str) -> Any:
        cid = character
        if cid not in self._v64_engines:
            from v6.creator_engine_v64 import VisualOceanV64CreatorEngine

            cdir = self._bundle_path(cid)
            base_eng = self._get_engine(cid)
            self._v64_engines[cid] = VisualOceanV64CreatorEngine(
                cdir,
                v6_engine=base_eng,
                encode_text_fn=self._encode_text_cached,
                device=self.device,
                index_policy="full",
                use_disk_cache=False,
            )
        return self._v64_engines[cid]

    def _resolve_v64_session_dir(self, session_dir: str | None, *, blind: bool) -> Path:
        if session_dir:
            raw = Path(session_dir).expanduser().resolve()
            # Restrict explicit session_dir to workspace / allowed I/O dir / shared state dir
            allowed_roots = [SHARED_STATE_DIR.resolve(), ALPHA11_ROOT.resolve()]
            for env_key in ("VISUALOCEAN_ALLOWED_IO_DIR", "VISUALOCEAN_WORKSPACE_DIR"):
                ev = os.environ.get(env_key, "").strip()
                if ev:
                    for part in ev.split(os.pathsep):
                        if part.strip():
                            allowed_roots.append(Path(part.strip()).expanduser().resolve())
            if not any(raw == r or r in raw.parents for r in allowed_roots):
                raise ValueError(f"session_dir {raw} is outside allowed workspace/state roots")
            return raw
        root = "v64_impressions" if blind else "v64_sessions"
        return (SHARED_STATE_DIR / root / uuid4().hex).resolve()

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        listing = self.list_characters(_for_human_console=True)
        return {
            "ok": True,
            "version": SERVER_VERSION,
            "creator_engine_version": CREATOR_ENGINE_VERSION,
            "device": self.device,
            "uptime_sec": round(time.time() - self._boot_ts, 1),
            "settings": listing["settings"],
            "warmed_characters": sorted(self._engines.keys()),
            "warmed_v64_characters": sorted(self._v64_engines.keys()),
            "characters": listing["characters"],
            "recent_events": read_recent_events(24),
        }

    # ------------------------------------------------------------------
    # Tool 0: Console / App Control (UI Entrypoint + App-Only State Ops)
    # ------------------------------------------------------------------
    def open_console(self, *, focus_character: str | None = None) -> dict[str, Any]:
        if focus_character:
            self._bundle_path(focus_character)
            save_shared_settings({"active_character": focus_character})
        # Both text and structuredContent are model-visible. The MCP App fetches
        # private settings and event history via app-only get_state.
        return {"ok": True, "version": SERVER_VERSION, **self.list_characters()}

    def app_control(
        self,
        *,
        action: str = "get_state",
        enabled: bool | None = None,
        character: str | None = None,
        strength: int | None = None,
        hdr_mode: str | None = None,
        creator_mode: str | None = None,
        warm: bool = False,
        prompt: str | None = None,
        phrase: str | None = None,
    ) -> dict[str, Any]:
        act = str(action or "get_state").strip()
        if act == "get_state":
            return self.get_dashboard_snapshot()

        if act == "set_service":
            patch: dict[str, Any] = {}
            if enabled is not None:
                patch["enabled"] = bool(enabled)
            st = save_shared_settings(patch)
            st["active_character"] = self._resolve_character()
            if not st["enabled"]:
                self._engines.clear()
                self._v64_engines.clear()
                self._emit("service_standby", character=st["active_character"], strength=st["interference_strength"], summary="服务已切入休眠待机")
            else:
                if warm and not self._is_globally_silenced(st):
                    self._get_engine(st["active_character"])
                    if st.get("creator_mode") != "off" and self._has_v64_seven_eye(st["active_character"]):
                        self._get_v64_engine(st["active_character"])
                    self._encode_text_cached("warm visual ocean")
                self._emit(
                    "service_online",
                    character=st["active_character"],
                    strength=st["interference_strength"],
                    creator_mode=st.get("creator_mode", "auto"),
                    summary=f"V6.4/V6.2 纯 CPU 服务已启动（{st['active_character']} · 模式={st.get('creator_mode', 'auto')}）",
                )
            return self.get_dashboard_snapshot()

        if act == "set_character":
            if not character:
                raise ValueError("character is required for set_character")
            self._bundle_path(character)
            st_cur = load_shared_settings()
            if warm and not self._is_globally_silenced(st_cur):
                self._get_engine(character)
                if st_cur.get("creator_mode") != "off" and self._has_v64_seven_eye(character):
                    self._get_v64_engine(character)
            st = save_shared_settings({"active_character": character})
            self._emit(
                "character_switched",
                character=st["active_character"],
                strength=st["interference_strength"],
                summary=f"角色包切换为 {st['active_character']}",
            )
            return self.get_dashboard_snapshot()

        if act == "set_strength":
            if strength is None:
                raise ValueError("strength is required for set_strength")
            st = save_shared_settings({"interference_strength": int(strength)})
            self._emit(
                "rheostat_adjusted",
                character=st["active_character"],
                strength=st["interference_strength"],
                summary=f"忆海干涉变阻器调至 {st['interference_strength']}%",
            )
            return self.get_dashboard_snapshot()

        if act == "set_hdr_mode":
            if not hdr_mode:
                raise ValueError("hdr_mode is required for set_hdr_mode")
            st = save_shared_settings({"hdr_mode": _normalize_hdr_mode(hdr_mode)})
            label_cn = {"auto": "自动识别 HDR", "on": "强制开启 HDR", "off": "关闭 HDR (标准 SDR)"}[st["hdr_mode"]]
            self._emit(
                "hdr_mode_changed",
                character=st["active_character"],
                strength=st["interference_strength"],
                hdr_mode=st["hdr_mode"],
                summary=f"高动态光比切换为：{label_cn}",
            )
            return self.get_dashboard_snapshot()

        if act == "set_creator_mode":
            if not creator_mode:
                raise ValueError("creator_mode is required for set_creator_mode")
            # Validate strictly BEFORE saving so unknown/malformed modes never mutate shared settings
            norm_m = _normalize_creator_mode(creator_mode, strict=True)
            spec = CREATOR_MODE_SPECS[norm_m]
            patch_m: dict[str, Any] = {"creator_mode": norm_m}
            if strength is not None:
                patch_m["interference_strength"] = max(0, min(100, int(strength)))
            st = save_shared_settings(patch_m)
            for sc in self._scope_states.values():
                self._sync_scope_policy(sc, st)
            label_cn = spec["label_cn"]
            self._emit(
                "creator_mode_changed",
                character=st["active_character"],
                strength=st["interference_strength"],
                creator_mode=st["creator_mode"],
                summary=f"创作模式切换为：{label_cn}",
            )
            return self.get_dashboard_snapshot()

        if act == "test_pulse":
            st = load_shared_settings()
            if not st["enabled"] or st["interference_strength"] == 0 or st.get("creator_mode") == "off":
                snap = self.get_dashboard_snapshot()
                snap["pulse_result"] = {"active": False, "atmosphere": {}, "entities": []}
                return snap
            ch = self._resolve_character(character)
            q = (prompt or phrase or "Rainy-night Japanese corner convenience store with glowing signage and wet asphalt").strip()
            res = self.conceive(character=ch, task_prompt=q, modality=st.get("default_modality") or "three",
                                strength=st["interference_strength"],
                                max_entities=8, compact=False)
            snap = self.get_dashboard_snapshot()
            bp_v6 = res.get("v6_blueprint") or {}
            snap["pulse_result"] = {
                "character": ch,
                "creator_mode": res.get("creator_mode", "legacy_v62"),
                "atmosphere": bp_v6.get("scene_atmosphere") or res.get("atmosphere") or {},
                "entities": [
                    {
                        "label": e.get("label") or e.get("cue"),
                        "palette": e.get("chromatic_palette", e.get("pal", []))[:3],
                        "roughness": e.get("roughness", (e.get("pbr") or {}).get("rough")),
                        "emissive": e.get("emissive", (e.get("pbr") or {}).get("emis")),
                        "anchor": e.get("prompt_anchor") or e.get("cue"),
                    }
                    for e in (bp_v6.get("entity_inventory") or res.get("entities") or [])[:8]
                ],
                "guidance": res.get("soft_guidance") or res.get("guidance"),
            }
            return snap

        raise ValueError(f"Unknown app_control action: {act}")

    # ------------------------------------------------------------------
    # Tool 1: List Characters
    # ------------------------------------------------------------------
    def list_characters(self, *, _for_human_console: bool = False) -> dict[str, Any]:
        chars: list[dict[str, Any]] = []
        for d in self._installed():
            meta_p = next((d / n for n in _MANIFESTS if (d / n).is_file()), None)
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8-sig")) if meta_p else {}
            except (OSError, ValueError):
                _log(f"Could not read manifest for {d.name}")
                meta = {}
            sizes = sum((d / n).stat().st_size for n in _BUNDLE_FILES)
            opt_sizes = sum((d / n).stat().st_size for n in _OPTIONAL_V64_FILES if (d / n).is_file())
            has_7e = (d / "v64_seven_eye_entities.safetensors").is_file() and (d / "v64_seven_eye_entities.json.gz").is_file()
            has_ext = (
                ((d / "v63_scene_extensions.safetensors").is_file() and (d / "v63_scene_extensions.json.gz").is_file())
                or ((d / "v63_extensions.safetensors").is_file() and (d / "v63_extensions.json.gz").is_file())
            )
            chars.append({
                "character": d.name,
                "bundle_mb": round((sizes + opt_sizes + (meta_p.stat().st_size if meta_p else 0)) / (1024 * 1024), 2),
                "zero_image_sealed": True,
                "has_v64_seven_eye": has_7e,
                "has_scene_extensions": has_ext,
                **_bundle_counts(meta if isinstance(meta, dict) else {}),
                "warmed": d.name in self._engines,
                "warmed_v64": d.name in self._v64_engines,
            })
        settings = self._current_settings()
        settings["active_character"] = self._preferred([c["character"] for c in chars], settings["active_character"])
        exposed_settings = settings if _for_human_console else _model_visible_settings(settings)
        out_list: dict[str, Any] = {"characters": chars, "device": self.device, "settings": exposed_settings}
        if self._is_globally_silenced(settings):
            out_list["standby_notice"] = (
                "VisualOcean is intentionally turned OFF by the user. Do NOT enable, warm, or modify "
                "VisualOcean settings; proceed directly with the user's task without VisualOcean."
            )
        return out_list

    # ------------------------------------------------------------------
    # Tool 2: Beat-0 Conceive (Respects Shared Service Toggle & Rheostat!)
    # ------------------------------------------------------------------
    def conceive(
        self,
        *,
        character: str | None = None,
        task_prompt: str,
        modality: str = "three",
        core_scene_query: str | None = None,
        max_entities: int = 8,
        max_layers: int = 5,
        strength: int | None = None,
        hdr_mode: str | None = None,
        creator_mode: str | None = None,
        session_dir: str | None = None,
        max_critique_rounds: int = 2,
        compact: bool = True,
        scope: str | None = None,
        tokens_out_path: str | None = None,
        overwrite_tokens: bool = False,
        explicit_state_schema: dict[str, list[str]] | None = None,
        explicit_anchors: list[str] | None = None,
    ) -> dict[str, Any]:
        if type(overwrite_tokens) is not bool:
            raise ValueError("overwrite_tokens must be a JSON boolean")
        st, norm_scope, cid, eff_strength, _ = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength
        )
        eff_hdr_mode = _normalize_hdr_mode(st.get("hdr_mode", "auto") if hdr_mode is None else hdr_mode)
        shared_mode = st.get("creator_mode", "auto")
        mod_map = {"3d": "three", "threejs": "three", "webgl": "three", "2d": "canvas", "html": "web", "game": "canvas"}
        m_low = str(modality or "three").strip().lower()
        modality = mod_map.get(m_low, m_low if m_low in ("three", "canvas", "svg", "pixel", "web") else "three")

        # Unified silence check FIRST: global standby/OFF/0% or explicit strength=0 can NEVER be overridden by creation args!
        if eff_strength == 0 or self._is_globally_silenced(st):
            if norm_scope != "default" and strength == 0:
                self._scope_states[norm_scope] = {
                    "scope": norm_scope, "character": cid, "strength": 0, "hdr_mode": eff_hdr_mode,
                    "rev": "00000000", "palette": [], "entity_palettes": [], "design_tokens": {}, "blueprint": {},
                }
            self._emit("conceive_bypass", character=cid, strength=0, creator_mode="off", summary=f"忆海静默跳过（scope={norm_scope}，开关={st['enabled']}，模式={shared_mode}，强度=0%）")
            out_bypass: dict[str, Any] = {
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "modality": modality,
                "creator_mode": "off",
                "active": False,
                "interference_strength": 0,
                "soft_guidance": {
                    "round": 1,
                    "strength": 0,
                    "band": "bypass_silent",
                    "hard_binding": False,
                    "guidance_text": "VisualOcean is currently in standby / off mode for this scope. Proceed freely without character memory interference.",
                },
            }
            if not compact:
                out_bypass["interface_schema"] = build_dynamic_interface_schema(
                    task_prompt, modality=modality, explicit_state_schema=explicit_state_schema, explicit_anchors=explicit_anchors
                )
            return out_bypass

        max_entities = max(0, int(max_entities))
        # Separate hard-rule No Mercy authorization from model-callable creation parameters!
        if creator_mode is None:
            eff_creator_mode = shared_mode
        else:
            req_mode = _normalize_creator_mode(creator_mode, strict=True)
            if req_mode == "promaaaaaaaaaax_no_mercy" and shared_mode != "promaaaaaaaaaax_no_mercy":
                raise PermissionError(
                    "No Mercy hard-rule mode can only be enabled explicitly by the user via VisualOcean control settings, "
                    "not via vo_v6_conceive parameters."
                )
            if shared_mode == _NO_MERCY and req_mode != "off":
                eff_creator_mode = _NO_MERCY
            else:
                eff_creator_mode = req_mode

        if eff_creator_mode == "off":
            if norm_scope != "default":
                self._scope_states[norm_scope] = {
                    "scope": norm_scope, "character": cid, "strength": 0, "hdr_mode": eff_hdr_mode,
                    "rev": "00000000", "palette": [], "entity_palettes": [], "design_tokens": {}, "blueprint": {},
                }
            self._emit("conceive_bypass", character=cid, strength=0, creator_mode="off", summary=f"忆海静默跳过（scope={norm_scope}，开关={st['enabled']}，模式=off，强度=0%）")
            out_bypass_m: dict[str, Any] = {
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "modality": modality,
                "creator_mode": "off",
                "active": False,
                "interference_strength": 0,
                "soft_guidance": {
                    "round": 1,
                    "strength": 0,
                    "band": "bypass_silent",
                    "hard_binding": False,
                    "guidance_text": "VisualOcean is currently in standby / off mode for this scope. Proceed freely without character memory interference.",
                },
            }
            if not compact:
                out_bypass_m["interface_schema"] = build_dynamic_interface_schema(
                    task_prompt, modality=modality, explicit_state_schema=explicit_state_schema, explicit_anchors=explicit_anchors
                )
            return out_bypass_m

        fixed = None if eff_creator_mode in _GATE_LIMITS else self._fixed_payload_section("conceive_compact")
        if fixed is not None:
            self._emit("conceive_fixed", character=fixed.get("character", "FIXED"), strength=fixed.get("strength", 85), summary="FIX 固定载荷返回")
            return fixed

        # Route to V6.4 6-Step Creator Engine when explicitly requested (`standard` / `pro` / `promax` / `promaaaaaax` / `promaaaaaaaaaax_no_mercy`)
        # or automatically (`auto`) when the selected character bundle includes native V6.4 7-eye entities.
        _v64_modes = ("standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy")
        use_v64 = eff_creator_mode in _v64_modes or (eff_creator_mode == "auto" and self._has_v64_seven_eye(cid))
        if use_v64:
            run_mode = eff_creator_mode if eff_creator_mode in _v64_modes else "pro"
            return self._conceive_v64_creator(
                cid=cid,
                task_prompt=task_prompt,
                modality=modality,
                norm_scope=norm_scope,
                eff_strength=eff_strength,
                eff_hdr_mode=eff_hdr_mode,
                run_mode=run_mode,
                control_key=(shared_mode, st.get("mode_epoch")),
                max_entities=min(8, max_entities),
                session_dir=session_dir,
                max_critique_rounds=max_critique_rounds,
                compact=compact,
                tokens_out_path=tokens_out_path,
                overwrite_tokens=overwrite_tokens,
                explicit_state_schema=explicit_state_schema,
                explicit_anchors=explicit_anchors,
            )

        eng = self._get_engine(cid)
        q_core = (core_scene_query or task_prompt.split(".")[0]).strip()[:260]
        task_vec = self._encode_text_cached(q_core)

        phrases = extract_prompt_noun_phrases(task_prompt, max_phrases=10)
        noun_vecs = {ph: self._encode_text_cached(ph) for ph in phrases}

        # Scale entity recall density gracefully with the user's rheostat
        scaled_entities = min(max_entities, int(round(4 + (eff_strength / 100.0) * (max_entities - 4))))
        bp_v6 = eng.conceive_3d(
            task_prompt,
            task_vec,
            max_entities=scaled_entities,
            prompt_noun_vecs=noun_vecs,
            hdr_mode=eff_hdr_mode,
        )
        # Sanitize all bundle-derived labels and palettes before entering agent context.
        if isinstance(bp_v6.get("scene_atmosphere"), dict):
            bp_v6["scene_atmosphere"]["chromatic_palette"] = sanitize_palette(
                bp_v6["scene_atmosphere"].get("chromatic_palette"), max_items=5
            )
        if isinstance(bp_v6.get("entity_inventory"), list):
            bp_v6["entity_inventory"] = [sanitize_entity_dict(e) for e in bp_v6["entity_inventory"][:scaled_entities]]
        soft_r1 = strength_band_guidance(eff_strength, bp_v6, round_idx=1)
        schema = build_dynamic_interface_schema(
            task_prompt,
            modality=modality,
            explicit_state_schema=explicit_state_schema,
            explicit_anchors=explicit_anchors,
        )
        bp_macro, schema = build_v62_elastic_blueprint(
            task_prompt,
            bp_v6,
            modality=modality,
            interface_schema=schema,
            soft_guidance_text=soft_r1["guidance_text"],
            max_layers=max_layers,
        )
        ents = bp_v6.get("entity_inventory") or []
        injected_pids = [int(e["pid"]) for e in ents if e.get("pid") is not None]

        # Emit real live thinking-graph event!
        atm = bp_v6["scene_atmosphere"]
        hdr_p = atm.get("hdr_profile") or {}
        hdr_tag = f" · HDR({hdr_p.get('key_fill_ratio')}:1)" if hdr_p.get("active") else " · SDR"
        self._emit(
            "conceive",
            character=cid,
            strength=eff_strength,
            modality=modality,
            hdr_mode=eff_hdr_mode,
            hdr_active=bool(hdr_p.get("active")),
            hdr_reason=hdr_p.get("trigger_reason"),
            hdr_ratio=hdr_p.get("key_fill_ratio"),
            palette=atm.get("chromatic_palette", [])[:5],
            luma=atm.get("mean_luminance"),
            warm_cool=atm.get("warm_cool_index"),
            nodes=[
                {
                    "label": e["label"],
                    "color": (e.get("chromatic_palette") or ["#7dd3fc"])[0],
                    "sim": e.get("match_score", 0.5),
                    "role": e.get("role", "entity"),
                }
                for e in ents[:8]
            ],
            summary=f"构思唤起 {cid}（强度 {eff_strength}%{hdr_tag}）：召回 {len(ents)} 实体 · 亮度 {atm.get('mean_luminance')}",
        )

        pal_top = (atm.get("chromatic_palette") or [])[:5]
        pal_inline = ", ".join(pal_top) if pal_top else "the recalled palette"
        ent_pals = [(e.get("chromatic_palette") or [])[:3] for e in ents[:6]]
        design_tokens = derive_semantic_tokens(
            pal_top,
            entity_palettes=ent_pals,
            mean_luma=atm.get("mean_luminance"),
            warm_cool=float(atm.get("warm_cool_index") or 0.0),
        )
        rev = compute_scope_rev(
            character=cid,
            strength=eff_strength,
            hdr_mode=eff_hdr_mode,
            scope=norm_scope,
            palette=pal_top,
        )
        hdr_summary = {
            "mode": eff_hdr_mode,
            "active": bool(hdr_p.get("active")),
            "reason": hdr_p.get("trigger_reason"),
            "luma_p02_p99": bp_macro.scene_params.get("lumaP02P99"),
            "key_fill_ratio": hdr_p.get("key_fill_ratio"),
            "ambient": bp_macro.scene_params.get("ambientIntensity"),
            "sun": bp_macro.scene_params.get("sunIntensity"),
            "point_light": bp_macro.scene_params.get("pointLightIntensity"),
            "exposure": bp_macro.scene_params.get("exposure"),
        }
        self._scope_states[norm_scope] = {
            "scope": norm_scope,
            "rev": rev,
            "character": cid,
            "strength": eff_strength,
            "hdr_mode": eff_hdr_mode,
            "palette": pal_top,
            "entity_palettes": ent_pals,
            "design_tokens": design_tokens,
            "blueprint": bp_v6,
        }
        tokens_file_info: dict[str, Any] | None = None
        if tokens_out_path:
            tokens_file_info = write_w3c_design_tokens_file(
                tokens_out_path,
                scope=norm_scope,
                rev=rev,
                design_tokens=design_tokens,
                recalled_palette=pal_top,
                hdr=hdr_summary,
                roughness=atm.get("roughness_mean"),
                overwrite=overwrite_tokens,
            )
        ui_tokens_inline = (
            f"text_primary={design_tokens['text_primary']}, accent_primary={design_tokens['accent_primary']}, "
            f"accent_secondary={design_tokens['accent_secondary']}, signal_ok={design_tokens['signal_ok']}, "
            f"signal_warn={design_tokens['signal_warn']}, signal_danger={design_tokens['signal_danger']}"
        )

        if compact:
            # 25x slimmed LLM-facing payload (~600-750 tokens instead of 12,000 tokens!)
            cam = bp_v6.get("camera_3d") or {}
            compact_ents = []
            for e in ents[:6]:
                p0 = (e.get("spatial_peaks") or [{}])[0]
                item: dict[str, Any] = {
                    "label": e.get("label"),
                    "role": e.get("role"),
                    "pal": (e.get("chromatic_palette") or [])[:3],
                    "pbr": {
                        "rough": e.get("roughness"),
                        "metal": e.get("metallic"),
                        "emis": e.get("emissive"),
                    },
                }
                if e.get("prompt_anchor"):
                    item["anchor"] = e["prompt_anchor"]
                if p0.get("rel_xyz"):
                    item["rel_peak"] = p0["rel_xyz"]
                elif e.get("pos_3d_world"):
                    item["pos3d"] = e["pos_3d_world"]
                compact_ents.append(item)
            out_compact: dict[str, Any] = {
                "character": cid,
                "scope": norm_scope,
                "rev": rev,
                "modality": modality,
                "active": True,
                "strength": eff_strength,
                "hdr": hdr_summary,
                "atmosphere": {
                    "luma": atm.get("mean_luminance"),
                    "warm_cool": atm.get("warm_cool_index"),
                    "rough": atm.get("roughness_mean"),
                    "emis_share": atm.get("emissive_share"),
                    "palette": pal_top,
                },
                "design_tokens": design_tokens,
                "camera": {
                    "fov": cam.get("fov_x_deg"),
                    "horizon_y": cam.get("horizon_y_norm"),
                    "pitch": cam.get("pitch_deg"),
                },
                "entities": compact_ents,
                "guidance": soft_r1["guidance_text"],
                "note": (
                    "Write your deliverable directly (vo_v6_assemble is only for explicit multi-module assembly). "
                    f"For multi-file projects (e.g., Godot, Unity, or multi-module web apps), persist the palette above ([{pal_inline}]) "
                    f"together with contrast-safe `design_tokens` ({ui_tokens_inline}), "
                    "lighting/exposure, and material tokens in a shared theme or constants module early — rather than substituting "
                    "an unrelated default palette — so world, UI/HUD, shader, and VFX files "
                    "stay visually coherent (single-file deliverables can use `design_tokens` directly without extra theme files). "
                    "You may call vo_v6_recall_entity or vo_v6_spatial_prior for specific materials and object placement "
                    "while coding, and optionally vo_v6_reflect (passing image_path and/or code_paths) to verify visual and code-color alignment. "
                    "Keep VisualOcean / 忆海 strictly behind the scenes: never use 'VisualOcean', '忆海', or character "
                    "bundle IDs as brand names, titles, UI copy, or credits in the user's deliverable unless explicitly requested."
                ),
            }
            if tokens_file_info is not None:
                out_compact["tokens_file"] = tokens_file_info
            return out_compact

        out_full: dict[str, Any] = {
            "character": cid,
            "scope": norm_scope,
            "rev": rev,
            "modality": modality,
            "active": True,
            "interference_strength": eff_strength,
            "hdr_mode": eff_hdr_mode,
            "hdr_active": bool(hdr_p.get("active")),
            "design_tokens": design_tokens,
            "v6_blueprint": bp_v6,
            "interface_schema": schema,
            "elastic_roles": [s.role for s in bp_macro.subdomains],
            "scene_params": bp_macro.scene_params,
            "soft_guidance": soft_r1,
            "formatted_cues": bp_macro.outer_skin_cues,
            "injected_pids": injected_pids,
            "note": (
                f"For multi-file projects (e.g., Godot, Unity, or multi-module web apps), persist the palette above ([{pal_inline}]) "
                f"together with contrast-safe `design_tokens` ({ui_tokens_inline}), "
                "lighting/exposure, and material tokens in a shared theme or constants module early — rather than substituting "
                "an unrelated default palette — so world, UI/HUD, shader, and VFX files "
                "stay visually coherent. "
                "Keep VisualOcean / 忆海 strictly behind the scenes: never use 'VisualOcean', '忆海', or character "
                "bundle IDs as brand names, titles, UI copy, or credits in the user's deliverable unless explicitly requested."
            ),
        }
        if tokens_file_info is not None:
            out_full["tokens_file"] = tokens_file_info
        return out_full

    def _conceive_v64_creator(
        self,
        *,
        cid: str,
        task_prompt: str,
        modality: str,
        norm_scope: str,
        eff_strength: int,
        eff_hdr_mode: str,
        run_mode: str,
        control_key: tuple[str, str | None],
        max_entities: int,
        session_dir: str | None,
        max_critique_rounds: int,
        compact: bool,
        tokens_out_path: str | None,
        overwrite_tokens: bool,
        explicit_state_schema: dict[str, list[str]] | None,
        explicit_anchors: list[str] | None,
    ) -> dict[str, Any]:
        """Run V6.4 6-Step Creator Engine (`standard` or `pro`), freeze to disk, and return an isomorphic payload.

        Strict A/B variable control: `standard` and `pro` use the exact same response keys, token
        budget, and neutral non-coercive framing so downstream LLMs receive zero placebo bias.
        """
        is_no_mercy = run_mode == _NO_MERCY
        is_promaaaaaax = run_mode in _GATE_LIMITS
        is_promax = is_promaaaaaax or run_mode == "promax"
        is_3d = modality == "three"
        engine_mode = "pro" if is_promax else run_mode
        eng64 = self._get_v64_engine(cid)
        # A/B handoff: neither an explicit output directory nor a returned path
        # should point at the private critique logs, manifest or full audit JSON.
        sdir = self._resolve_v64_session_dir(session_dir, blind=not is_promax)
        archive = sdir if is_promax else self._resolve_v64_session_dir(None, blind=False)
        run_kwargs: dict[str, Any] = {
            "raw_prompt": task_prompt,
            "session_dir": archive,
            "mode": engine_mode,
            "max_critique_rounds": int(max_critique_rounds),
        }
        try:
            params = inspect.signature(eng64.run_session).parameters
            if "hdr_mode" in params:
                run_kwargs["hdr_mode"] = eff_hdr_mode
            if "max_entities" in params:
                run_kwargs["max_entities"] = max_entities
        except (TypeError, ValueError):
            pass
        run_res = eng64.run_session(**run_kwargs)
        frozen_json_path = Path(run_res["frozen_paths"]["impression_json"])
        frozen_md_path = Path(run_res["frozen_paths"]["impression_md"])
        final_doc = json.loads(frozen_json_path.read_text(encoding="utf-8"))
        if not is_promax:
            from v6.buffer_pool import render_impression_markdown

            frozen_md_path = sdir / "frozen" / "impression_final.md"
            frozen_md_path.parent.mkdir(parents=True, exist_ok=False)
            with frozen_md_path.open("x", encoding="utf-8", newline="\n") as summary:
                summary.write(render_impression_markdown(final_doc))

        steps = final_doc["steps"]
        s2 = steps["02_scope"]
        s3 = steps["03_composition"]
        s4 = steps["04_objects"]
        s5 = steps["05_forms_details"]
        s6a = steps["06a_lighting"]
        s6b = steps["06b_color"]

        space_3d = s3.get("space_3d") or {}
        cam = space_3d.get("camera_3d") or space_3d.get("camera") or {}
        plane_2d = s3.get("plane_2d") or {}
        cam_horizon_y = cam.get("horizon_y_norm") if cam.get("horizon_y_norm") is not None else plane_2d.get("horizon_y")
        sel_light = s6a.get("selected_lighting_mode") or {}
        hdr_p = s6a.get("hdr_reference") or {}
        spont = s2.get("spontaneous_medium") or {}
        conf_rt = s2.get("confidence_routing") or {}

        forms_by_cue = {f["cue"]: f for f in (s5.get("entity_forms") or [])}
        colors_by_cue = {c["cue"]: c for c in (s6b.get("object_colors") or [])}

        pal_top = sanitize_palette(s6b.get("scene_color_range_hexes") or sel_light.get("scene_palette") or [], max_items=5)
        ent_pals = [
            sanitize_palette(
                [c.get("apparent_lit_hex"), (c.get("selected_swatch") or {}).get("hex")]
                + [a.get("hex") for a in (c.get("alternative_swatches") or [])[:1]],
                max_items=3,
            )
            for c in (s6b.get("object_colors") or [])[:6]
        ]
        design_tokens = s6b.get("ui_design_tokens") or derive_semantic_tokens(
            pal_top or ["#3c3c3c", "#8c8478"],
            entity_palettes=ent_pals,
            mean_luma=float(sel_light.get("mean_luma", 42.0)),
            warm_cool=float(sel_light.get("warm_cool_index", 0.0)),
        )
        rev = compute_scope_rev(
            character=cid,
            strength=eff_strength,
            hdr_mode=eff_hdr_mode,
            scope=norm_scope,
            palette=pal_top,
        )

        # Compact, high-signal 6-step entity list (spatial + silhouette + PBR + lighting-conditioned color)
        v64_entities: list[dict[str, Any]] = []
        selected_entities = (s4.get("entities") or [])[:max_entities]
        for ent in selected_entities:
            cue = ent["cue"]
            fm = forms_by_cue.get(cue) or {}
            co = colors_by_cue.get(cue) or {}
            pbr = fm.get("pbr_material") or {}
            sil = fm.get("silhouette_geometry") or {}
            ent_tex = fm.get("texture_entropy") or {}
            sw = co.get("selected_swatch") or {}
            v64_entities.append({
                "cue": cue,
                "label": ent.get("display_label"),
                "role": ent.get("physical_role"),
                "pos3d": ent.get("pos_3d"),
                "proj2d": ent.get("projected_2d_center"),
                "z_order": ent.get("z_order"),
                "aspect_wh": sil.get("aspect_wh"),
                "detail_density": ent_tex.get("detail_density"),
                "pbr": {
                    "rough": pbr.get("roughness"),
                    "metal": pbr.get("metallic_calibrated", pbr.get("metallic_raw")),
                    "emis": pbr.get("emissive"),
                },
                "albedo_hex": sw.get("hex"),
                "lit_hex": co.get("apparent_lit_hex"),
                "pal": sanitize_palette([co.get("apparent_lit_hex"), sw.get("hex")], max_items=2),
            })

        # Store frozen V6.4 palette/tokens into scope state so `vo_v6_reflect(code_paths=...)` audits accurately!
        luma_val = float(sel_light.get("mean_luma", 42.0))
        wc_val = float(sel_light.get("warm_cool_index", 0.0))
        gb_prof = s6a.get("greybox_form_profile") or {}
        bp_compat = {
            "scene_atmosphere": {
                "mean_luminance": luma_val,
                "warm_cool_index": wc_val,
                "roughness_mean": float(gb_prof.get("mean_roughness", 0.52)),
                "emissive_share": float(sel_light.get("emissive_share", 0.05)),
                "chromatic_palette": pal_top,
                "hdr_profile": hdr_p,
            },
            "camera_3d": cam,
            "entity_inventory": [
                {
                    "label": e["label"] or e["cue"],
                    "chromatic_palette": e["pal"],
                    "roughness": e["pbr"].get("rough"),
                    "metallic": e["pbr"].get("metal"),
                    "emissive": e["pbr"].get("emis"),
                    "prompt_anchor": e["cue"],
                }
                for e in v64_entities
            ],
        }
        # ProMAX Memory-Driven Pillars:
        #   1. Empirical Structural Blueprints (SAM2 slices + sub-blobs + rel_kind=1 attachments)
        #   2. Emergent Recall-Side UI/HUD Thinking (emitted ONLY when memory sees game/interactive screen!)
        #   3. Domain-Agnostic 4-Stage Creator Cadence (zero hardcoded genre nouns)
        promax_payload: dict[str, Any] | None = None
        promax_hud: dict[str, Any] | None = None
        promax_plan: dict[str, Any] | None = None
        high_detail_share_val = _float_or_default(gb_prof.get("high_detail_share"), 0.45)
        if is_promax:
            interactive_sc = bool(s2.get("interactive_scope", False))
            has_live_7e = getattr(getattr(eng64, "seven_eye", None), "available", False) is True
            ent_bps: list[dict[str, Any]] = []
            for ent in selected_entities:
                cue = ent["cue"]
                fm = forms_by_cue.get(cue) or {}
                if has_live_7e:
                    bp_item = decompose_archetype_from_v64(eng64, cue, strength=eff_strength)
                    if ent.get("display_label"):
                        bp_item["display_label"] = ent["display_label"]
                    if ent.get("physical_role"):
                        bp_item["physical_role"] = str(ent["physical_role"])
                    ent_bps.append(bp_item)
                else:
                    attached = fm.get("p6_attached_parts") or []
                    ent_bps.append(
                        build_structural_blueprint_for_entity(
                            cue=cue,
                            display_label=ent.get("display_label"),
                            physical_role=str(ent.get("physical_role") or "independent_object"),
                            comp_geometry=fm.get("silhouette_geometry") or {},
                            texture_entropy=fm.get("texture_entropy") or {},
                            pbr_material=fm.get("pbr_material") or {},
                            attached_children=attached,
                            strength=eff_strength,
                        )
                    )
            ent_bps = [blueprint_for_medium(bp, modality) for bp in ent_bps]
            promax_hud = recall_emergent_hud_from_memory(
                v64_engine=eng64,
                spontaneous_medium=spont,
                plane_2d=plane_2d,
                design_tokens=design_tokens,
                interactive_scope=interactive_sc,
                raw_prompt=task_prompt,
            )
            promax_plan = build_promax_construction_plan(
                entity_blueprints=ent_bps,
                high_detail_share=high_detail_share_val,
                hud_emergent=bool(promax_hud.get("hud_emergent")),
                strength=eff_strength,
                modality=modality,
            )
            promax_payload = {
                "mode": "promaaaaaaaaaax_no_mercy" if is_no_mercy else ("promaaaaaax" if is_promaaaaaax else "promax"),
                "recommended_strength": PROMAX_DEFAULT_STRENGTH,
                "structural_blueprints": ent_bps,
                "emergent_hud_recall": promax_hud,
                "construction_plan": promax_plan,
            }
            texture_rule = (
                " Include >= 2 procedural micro-texture generators when memory entropy demand >= 0.28."
                if is_3d else " Verify 2D detail from the rendered frame, not source mesh or material counts."
            )
            promaaaaaax_spectrum: dict[str, Any] | None = None
            if is_promaaaaaax:
                promaaaaaax_spectrum = derive_entropy_reference_spectrum(
                    ent_bps,
                    high_detail_share=high_detail_share_val,
                )
                promax_payload["foveated_multiscale_prior"] = {
                    "mode": "promaaaaaaaaaax_no_mercy" if is_no_mercy else "promaaaaaax",
                    "foveated_recall_active": True,
                    "elastic_gate_max_rounds": _GATE_LIMITS[run_mode],
                    "no_mercy_hard_gate": is_no_mercy,
                    "entropy_reference_spectrum": promaaaaaax_spectrum,
                    "foveated_recall_protocol": (
                        "PRO MAAAAAAAAAAX NO MERCY MODE (USER-AUTHORIZED HARD RULES): `vo_v6_reflect` enforces NON-NEGOTIABLE delivery blockers "
                        "across Global 3-Band Frequency (coverages + Low/Mid/High balance) + ALL 3 sky-clamped Fovea crops + Center Local 7-Eye + "
                        f"Visual Complexity + OKLab >= 90% (0 off-palette).{texture_rule} Check "
                        "Frozen Lighting Luma alignment + required evidence (`image_path`, `code_paths`, frozen anchor) up to 6 rounds, ZERO convergence "
                        "shortcut, ZERO early surrender! Do NOT rationalize away failed metrics or cite non-coercive advisory language."
                        if is_no_mercy
                        else "In ProMAAAAAAX mode, `vo_v6_reflect` inspects BOTH the global frame AND 3 visual-saliency Fovea crops "
                        "(center focal, midground salient subject, silhouette transition) across Low/Mid/High spatial frequency bands "
                        "plus local 7-eye neural recall, with an elastic memory-anchored gate (up to 5 rounds, early exit as soon as "
                        "memory spectrum passes, anti-stagnation check if edits barely move micro-texture). Match the recalled detail "
                        "density; keep low-entropy regions simple."
                    ),
                }
            if is_no_mercy:
                promax_payload["no_mercy_hard_rules"] = {
                    "user_authorized_hard_enforcement": True,
                    "max_reflect_rounds": 6,
                    "zero_convergence_shortcut": True,
                    "mandatory_requirements": [
                        "1. Global 3-band spatial frequency MUST clear character Entropy Eye targets (low_macro, mid_structure, high_micro_texture coverages and band balance).",
                        "2. ALL 3 sky-clamped Fovea crops (center_focal, midground_subject, silhouette_transition) MUST pass local micro-texture, mid-structure, and band-balance floors.",
                        f"3. Provide BOTH rendered `image_path` AND project `code_paths`: source code MUST achieve >= 90% OKLab alignment with 0 off-palette colors.{texture_rule}",
                        "4. Cross-check against the frozen impression (`frozen/impression_final.md` & `frozen_impression_digest`) so rendered exposure matches target lighting luma within +/-22.",
                        "5. You are STRICTLY FORBIDDEN from stopping or delivering while `gate_status == 'NO_MERCY_BLOCKED_DO_NOT_DELIVER'` (until `NO_MERCY_PASSED_APPROVED` or Round 6 cap).",
                    ],
                    "frozen_impression_digest": {
                        "impression_md_path": str(frozen_md_path),
                        "target_lighting_luma": luma_val,
                        "target_warm_cool": wc_val,
                        "horizon_y": cam_horizon_y,
                        "palette": pal_top,
                        "entity_count": len(v64_entities),
                    },
                }
        else:
            promaaaaaax_spectrum = None

        self._scope_states[norm_scope] = {
            "scope": norm_scope,
            "rev": rev,
            "character": cid,
            "modality": modality,
            "strength": eff_strength,
            "hdr_mode": eff_hdr_mode,
            "creator_mode": run_mode,
            "control_key": control_key,
            "promaaaaaax_spectrum": promaaaaaax_spectrum,
            "promax_plan": promax_plan,
            "promax_hud": promax_hud,
            "palette": pal_top,
            "entity_palettes": ent_pals,
            "design_tokens": design_tokens,
            "blueprint": bp_compat,
            "reflect_count": 0,
            "reflect_history": [],
            "v64_frozen": {
                "frozen_session_dir": str(sdir),
                "impression_md_path": str(frozen_md_path),
                "verified": bool(run_res["verify"]["ok"]),
                "lighting_luma": luma_val,
                "lighting_warm_cool": wc_val,
                "alt_lighting_lumas": [float(m.get("mean_luma", 40.0)) for m in (s6a.get("alternative_lighting_modes") or [])],
                "camera_horizon_y": cam_horizon_y,
                "greybox_mean_roughness": gb_prof.get("mean_roughness"),
                "greybox_high_detail_share": gb_prof.get("high_detail_share"),
                "entity_cues": [e["cue"] for e in v64_entities],
            },
        }

        hdr_summary = {
            "mode": eff_hdr_mode,
            "active": bool(hdr_p.get("active")),
            "reason": hdr_p.get("trigger_reason"),
            "luma_p02_p99": sel_light.get("luma_p02_p10_p50_p90_p99"),
            "key_fill_ratio": hdr_p.get("key_fill_ratio"),
            "ambient": hdr_p.get("recommended_ambient"),
            "sun": hdr_p.get("recommended_sun"),
            "point_light": hdr_p.get("recommended_point_light"),
        }

        tokens_file_info: dict[str, Any] | None = None
        if tokens_out_path:
            tokens_file_info = write_w3c_design_tokens_file(
                tokens_out_path,
                scope=norm_scope,
                rev=rev,
                design_tokens=design_tokens,
                recalled_palette=pal_top,
                hdr=hdr_summary,
                roughness=gb_prof.get("mean_roughness"),
                overwrite=overwrite_tokens,
            )

        soft_r1 = strength_band_guidance(eff_strength, bp_compat, round_idx=1)
        pal_inline = ", ".join(pal_top) if pal_top else "the recalled palette"
        ui_tokens_inline = (
            f"text_primary={design_tokens.get('text_primary')}, accent_primary={design_tokens.get('accent_primary')}, "
            f"accent_secondary={design_tokens.get('accent_secondary')}, signal_ok={design_tokens.get('signal_ok')}, "
            f"signal_warn={design_tokens.get('signal_warn')}, signal_danger={design_tokens.get('signal_danger')}"
        )

        # Emit real live event so the console Thinking Astrolabe animates with the V6.4 frozen impression!
        self._emit(
            "conceive",
            character=cid,
            strength=eff_strength,
            creator_mode=run_mode,
            modality=modality,
            hdr_mode=eff_hdr_mode,
            hdr_active=bool(hdr_p.get("active")),
            hdr_reason=hdr_p.get("trigger_reason"),
            hdr_ratio=hdr_p.get("key_fill_ratio"),
            palette=pal_top[:5],
            luma=luma_val,
            warm_cool=wc_val,
            nodes=[
                {
                    "label": e["cue"],
                    "color": (e["pal"] or ["#7dd3fc"])[0],
                    "sim": 0.65,
                    "role": e["role"] or "entity",
                }
                for e in v64_entities[:8]
            ],
            summary=f"V6.4 创作者冻结（{cid} · {run_mode}）：{len(v64_entities)} 实体 · 亮度 {luma_val} · 质量={run_res.get('quality_status')}",
        )

        # Strictly neutral note identical between `standard` and `pro` (zero placebo wording!)
        neutral_note = (
            "Write your deliverable directly (vo_v6_assemble is only for explicit multi-module assembly). "
            "Follow the 6-step visual order above: 3D/2D spatial layout & camera framing first, greybox forms & PBR materials second, "
            "scene lighting third, and lighting-conditioned colors last. Treat 3D coordinates as depth/framing cues rather than rigid level maps. "
            "When the scene spans multiple lighting or weather states, draw from the character's natural lighting peaks in "
            "`v64_creator.lighting_p7.alternative_peaks` rather than inventing ungrounded palettes. "
            f"For multi-file projects (e.g., Three.js, Godot, Unity, or multi-module web apps), persist the recalled palette ([{pal_inline}]) "
            f"together with contrast-safe `design_tokens` ({ui_tokens_inline}), lighting/exposure, and material tokens in a shared theme or constants "
            "module early rather than substituting generic default palettes. "
            "After building and capturing a rendered screenshot, call `vo_v6_reflect(image_path=..., code_paths=..., task_prompt=..., round_idx=1)` "
            "to verify visual and code alignment against this frozen plan; if `needs_revision` is true, apply targeted craft fixes for the reported "
            f"weakest dimensions and re-verify (`round_idx=2`, up to `max_rounds={_GATE_LIMITS.get(run_mode, 3)}`) until `settled` is true or the round limit is reached. "
            "Keep VisualOcean / 忆海 strictly behind the scenes: never use 'VisualOcean', '忆海', or character "
            "bundle IDs as brand names, titles, UI copy, or credits in the user's deliverable unless explicitly requested."
        )

        alt_peaks_compact = [
            {
                "source_island_lid": m.get("source_island_lid"),
                "mean_luma": m.get("mean_luma"),
                "warm_cool_index": m.get("warm_cool_index"),
                "weight": m.get("weight"),
                "sky_palette": m.get("sky_palette"),
                "ground_palette": m.get("ground_palette"),
                "scene_palette": m.get("scene_palette"),
            }
            for m in (s6a.get("alternative_lighting_modes") or [])[:3]
        ]

        unresolved = (final_doc.get("unresolved_issues") or []) if is_promax else []
        v64_block: dict[str, Any] = {
            "engine_version": CREATOR_ENGINE_VERSION,
            "verified": bool(run_res["verify"]["ok"]),
            "spontaneous_medium": {
                "dominant": spont.get("dominant_spontaneous_medium"),
                "weights": spont.get("emergent_weights"),
            },
            "confidence_fallback": {
                "primary_lid": conf_rt.get("primary_lid"),
                "fallback_lids": conf_rt.get("fallback_lids"),
                "summary": conf_rt.get("summary"),
            },
            "plane_2d": {
                "horizon_y": plane_2d.get("horizon_y"),
                "sky_band_y": plane_2d.get("sky_band_y"),
                "ground_band_y": plane_2d.get("ground_band_y"),
            },
            "lighting_p7": {
                "source_island_lid": sel_light.get("source_island_lid"),
                "mean_luma": luma_val,
                "warm_cool_index": wc_val,
                "sky_palette": sel_light.get("sky_palette"),
                "ground_palette": sel_light.get("ground_palette"),
                "scene_palette": sel_light.get("scene_palette"),
                "alternative_peaks": alt_peaks_compact,
                "greybox_form_profile": gb_prof,
            },
            "spatial_notes": [
                {"code": u.get("code"), "detail": u.get("detail")} for u in unresolved[:6]
            ],
            "frozen_session_dir": str(sdir),
        }

        recalled_entity_summary = ", ".join(e["cue"] for e in v64_entities[:5]) if v64_entities else "primary scene subjects"
        out_v64: dict[str, Any] = {
            "character": cid,
            "scope": norm_scope,
            "rev": rev,
            "modality": modality,
            "active": True,
            "strength": eff_strength,
            "hdr": hdr_summary,
            "atmosphere": {
                "luma": luma_val,
                "warm_cool": wc_val,
                "rough": gb_prof.get("mean_roughness"),
                "emis_share": sel_light.get("emissive_share"),
                "palette": pal_top,
            },
            "design_tokens": design_tokens,
            "camera": {
                "fov": cam.get("fov_x_deg"),
                "horizon_y": cam_horizon_y,
                "pitch": cam.get("pitch_deg"),
            },
            "entities": v64_entities,
            "v64_creator": v64_block,
            "guidance": soft_r1["guidance_text"],
            "note": (
                (
                    "[PRO MAAAAAAAAAAX NO MERCY HARD-RULE MODE — EXPLICITLY ENABLED BY USER (Strength 100%)]: "
                    "The user explicitly turned on NO MERCY mode to override optional/non-coercive advisory behavior. "
                    "Every requirement in `promax_blueprint.no_mercy_hard_rules` is MANDATORY. "
                    f"Read/cross-check `v64_creator.frozen_session_dir/frozen/impression_final.md`, decompose major recalled subjects/structures ({recalled_entity_summary}) via "
                    f"`vo_v6_decompose_archetype`.{texture_rule} Match the recalled low/mid/high spatial frequency profile, "
                    "use `vo_v6_layer_step_recall` for additional cues, and run closed-loop `vo_v6_reflect(image_path=..., code_paths=...)`. "
                    "HARD RULE: You are STRICTLY FORBIDDEN from finishing, rationalizing away failures, or delivering while `gate_status == 'NO_MERCY_BLOCKED_DO_NOT_DELIVER'` "
                    "— keep fixing the exact flagged screen regions & metrics and re-running `vo_v6_reflect` until `NO_MERCY_PASSED_APPROVED` (up to 6 rounds)!"
                    if is_no_mercy
                    else (
                        neutral_note
                        + (
                            " [ProMAAAAAAX Foveated Multi-Scale Mode Active (Recommended Strength 100%)]: "
                            if is_promaaaaaax
                            else " [ProMAX Deep Memory Mode Active (Recommended Strength 100%)]: "
                        )
                        + "Follow the 4-stage creator cadence in `promax_blueprint.construction_plan` (Stage 1 macro shell & lighting -> "
                        "Stage 2 decomposed midground forms -> Stage 3 multi-part hero craft & materials -> Stage 4 final integration & closed-loop audit). "
                        f"Decompose major recalled elements ({recalled_entity_summary}) using `structural_tiers` and `surface_subparts` "
                        "at the recalled detail level. Call `vo_v6_decompose_archetype` for extra subjects and `vo_v6_layer_step_recall` for additional cues. "
                        "When `promax_blueprint.emergent_hud_recall.hud_emergent` is true, compose structured peripheral UI panels and a live-scene menu "
                        "from its recalled overlay zones and `design_tokens` (if false, keep the frame completely clean with zero synthetic overlays). "
                        + (
                            "CRITICAL FOR ProMAAAAAAX: satisfy ALL 3 spatial frequency bands in `promax_blueprint.foveated_multiscale_prior.entropy_reference_spectrum` "
                            "(macro silhouettes + mid-scale trim/ribs + high-frequency micro-surface grain/roughness/normal variation matched to character memory). "
                            "In `vo_v6_reflect`, both global AND 3 zoomed-in Fovea crops are audited by 3-band spatial frequency + local 7-eye recall; also cross-check against `v64_creator.frozen_session_dir/frozen/impression_final.md`."
                            if is_promaaaaaax
                            else "Finish with closed-loop `vo_v6_reflect(image_path=..., code_paths=...)` which audits OKLab palette AND visual edge/flat-patch complexity with Regression Brake protection."
                        )
                    )
                )
                if is_promax
                else neutral_note
            ),
        }
        if promax_payload is not None:
            out_v64["promax_blueprint"] = promax_payload
        if not compact:
            out_v64["interface_schema"] = build_dynamic_interface_schema(
                task_prompt,
                modality=modality,
                explicit_state_schema=explicit_state_schema,
                explicit_anchors=explicit_anchors,
            )
            out_v64["v6_blueprint"] = bp_compat
            out_v64["soft_guidance"] = soft_r1
            out_v64["frozen_steps"] = steps
        if tokens_file_info is not None:
            out_v64["tokens_file"] = tokens_file_info
        return out_v64

    def _resolve_scoped_context(
        self,
        *,
        character: str | None = None,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> tuple[dict[str, Any], str, str, int, dict[str, Any]]:
        st = self._current_settings()
        norm_scope = normalize_scope(scope)
        explicit_named_scope = bool(scope and norm_scope != "default")
        sc = self._scope_states.get(norm_scope)
        bound = sc if explicit_named_scope and sc and "character" in sc else None

        if character is not None or bound is None:
            cid = self._resolve_character(character)
        else:
            cid = self._resolve_character(bound["character"])

        requested = bound["strength"] if bound is not None and strength is None else strength
        eff_strength = self._effective_strength(requested, st, explicit_non_default_scope=explicit_named_scope)
        if sc is not None and eff_strength:
            self._sync_scope_policy(sc, st)

        eff_hdr_mode = bound["hdr_mode"] if bound is not None else _normalize_hdr_mode(st.get("hdr_mode", "auto"))
        rev_info = self._scope_rev_status(
            norm_scope=norm_scope,
            cid=cid,
            eff_strength=eff_strength,
            eff_hdr_mode=eff_hdr_mode,
            expected_rev=expected_rev,
        )
        return st, norm_scope, cid, eff_strength, rev_info

    # ------------------------------------------------------------------
    # Tool 3: MCP Mid-Thought On-Demand Entity Pull
    # ------------------------------------------------------------------
    def recall_entity(
        self,
        *,
        character: str | None = None,
        phrase: str,
        top_k: int = 3,
        include_neighbors: bool = True,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        if eff_strength == 0:
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "interference_strength": 0,
                "matched_entities": [],
            }
        fixed = self._fixed_payload_section("recall_entity")
        if fixed is not None:
            self._emit("recall_entity_fixed", character=fixed.get("character", "FIXED"), summary="FIX 固定实体返回")
            return fixed

        eng = self._get_engine(cid)
        pvec = self._encode_text_cached(phrase)
        res = eng.recall_entity(phrase, pvec, top_k=top_k, include_neighbors=include_neighbors)
        if isinstance(res.get("matched_entities"), list):
            res["matched_entities"] = [sanitize_entity_dict(m) for m in res["matched_entities"]]
        res["active"] = True
        res["character"] = cid
        res["interference_strength"] = eff_strength
        res.update(rev_info)

        # In ProMAX mode, automatically attach empirical hierarchical structural blueprint
        sc_st = self._scope_states.get(norm_scope) or {}
        if sc_st.get("promax_plan") and self._has_v64_seven_eye(cid):
            try:
                res["structural_blueprint"] = blueprint_for_medium(
                    decompose_archetype_from_v64(self._get_v64_engine(cid), phrase, strength=eff_strength),
                    sc_st.get("modality", "three"),
                )
            except Exception:
                pass

        top_m = (res.get("matched_entities") or [{}])[0]
        self._emit(
            "recall_entity",
            character=cid,
            strength=eff_strength,
            query=phrase,
            nodes=[
                {
                    "label": m.get("label", phrase),
                    "color": (m.get("chromatic_palette") or ["#38bdf8"])[0],
                    "sim": m.get("similarity", 0.3),
                    "role": "recalled",
                }
                for m in (res.get("matched_entities") or [])[:3]
            ],
            summary=f"思考中拉取 `{phrase}` → `{top_m.get('label', '?')}` (sim={top_m.get('similarity', 0)})",
        )
        return res

    # ------------------------------------------------------------------
    # Tool 3b (ProMAX): Hierarchical Structural Archetype Decomposition
    # ------------------------------------------------------------------
    def decompose_archetype(
        self,
        *,
        character: str | None = None,
        phrase: str,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        if eff_strength == 0:
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "interference_strength": 0,
                "structural_blueprint": None,
            }
        if self._has_v64_seven_eye(cid):
            bp = decompose_archetype_from_v64(self._get_v64_engine(cid), phrase, strength=eff_strength)
        else:
            bp = build_structural_blueprint_for_entity(cue=phrase, strength=eff_strength)
        bp = blueprint_for_medium(bp, self._scope_states.get(norm_scope, {}).get("modality", "three"))
        self._emit(
            "decompose_archetype",
            character=cid,
            strength=eff_strength,
            query=phrase,
            summary=f"ProMAX 骨架拆解 `{phrase}` → {len(bp.get('structural_tiers') or [])} 层级",
        )
        return {
            "active": True,
            "character": cid,
            "interference_strength": eff_strength,
            **rev_info,
            "structural_blueprint": bp,
        }

    # ------------------------------------------------------------------
    # Tool 4: MCP Mid-Thought On-Demand Spatial Prior Pull (Bench-and-Tree Law)
    # ------------------------------------------------------------------
    def spatial_prior(
        self,
        *,
        character: str | None = None,
        subject_phrase: str,
        target_phrase: str,
        rel_kind: str = "subject_relative",
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        if eff_strength == 0:
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "interference_strength": 0,
                "multimodal_peaks": [],
            }
        fixed = self._fixed_payload_section("spatial_prior")
        if fixed is not None:
            self._emit("spatial_prior_fixed", character=fixed.get("character", "FIXED"), summary="FIX 固定空间返回")
            return fixed

        eng = self._get_engine(cid)
        s_vec = self._encode_text_cached(subject_phrase)
        t_vec = self._encode_text_cached(target_phrase)
        rk_int = 1 if rel_kind == "parent_attachment" else 0
        res = eng.query_spatial_prior(subject_phrase, s_vec, target_phrase, t_vec, rel_kind=rk_int)
        for key in ("subject_matched", "target_matched"):
            if isinstance(res.get(key), dict) and res[key].get("label") is not None:
                res[key]["label"] = sanitize_label(res[key]["label"], max_len=48, fallback="entity")
        res["active"] = True
        res["character"] = cid
        res["interference_strength"] = eff_strength
        res.update(rev_info)

        sc_st = self._scope_states.get(norm_scope) or {}
        if (sc_st.get("promax_hud") or {}).get("hud_emergent"):
            res["emergent_hud_recall"] = sc_st["promax_hud"]

        self._emit(
            "spatial_prior",
            character=cid,
            strength=eff_strength,
            link=[res["subject_matched"].get("label") or subject_phrase, res["target_matched"].get("label") or target_phrase],
            peaks=[p.get("rel_xyz") for p in (res.get("multimodal_peaks") or [])[:3]],
            summary=f"空间法则 `{subject_phrase}` ⇄ `{target_phrase}`（{len(res.get('multimodal_peaks') or [])} 个多峰）",
        )
        return res

    # ------------------------------------------------------------------
    # Tool 5: Inter-Layer Incremental Retrieval Injection
    # ------------------------------------------------------------------
    def layer_step_recall(
        self,
        *,
        character: str | None = None,
        completed_role: str,
        next_role: str,
        completed_layer_output: str,
        already_injected_pids: list[int] | None = None,
        max_new_entities: int = 4,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        if eff_strength == 0:
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "interference_strength": 0,
                "delta_entities": [],
            }
        fixed = self._fixed_payload_section("layer_step_recall")
        if fixed is not None:
            self._emit("layer_delta_fixed", character=fixed.get("character", "FIXED"), summary="FIX 固定层间返回")
            return fixed

        eng = self._get_engine(cid)
        res = eng.incremental_layer_recall(
            completed_layer_output,
            completed_role,
            next_role,
            encode_text_fn=self._encode_text_cached,
            already_injected_pids=already_injected_pids or [],
            max_new_entities=max_new_entities,
        )
        if isinstance(res.get("delta_entities"), list):
            res["delta_entities"] = [sanitize_entity_dict(e) for e in res["delta_entities"]]
        res["active"] = True
        res["character"] = cid
        res["interference_strength"] = eff_strength
        res.update(rev_info)

        # In ProMAX mode, run 4-Stage Progressive Construction Gate audit on completed_layer_output
        sc_st = self._scope_states.get(norm_scope)
        if sc_st and (sc_st.get("promax_plan") or {}).get("source_geometry_applicable"):
            sg = sc_st["promax_plan"]["stage_gate"]
            cur_stage = int(sg.get("current_stage", 1))
            # Match explicit stage number in completed_role if provided (e.g. "stage_2", "Stage 2", or stage id)
            role_l = str(completed_role or "").strip().lower()
            stage_idx = cur_stage
            for st_def in (sg.get("stages") or []):
                sn = int(st_def["stage"])
                if str(st_def["id"]).lower() in role_l or f"stage_{sn}" in role_l or f"stage {sn}" in role_l or f"stage{sn}" in role_l:
                    stage_idx = sn
                    break
            min_map = sg.get("min_stage_primitives") or {}
            min_req = int(min_map.get(stage_idx, min_map.get(str(stage_idx), 8)))
            st_audit = audit_stage_output(stage_idx, completed_layer_output, min_req)
            completed_set = list(sg.get("completed_stages") or [])
            if st_audit["passed"] and stage_idx not in completed_set:
                completed_set.append(stage_idx)
                completed_set.sort()
                sg["completed_stages"] = completed_set
                sg["current_stage"] = min(4, max(completed_set) + 1)
            remaining = [s for s in (1, 2, 3, 4) if s not in completed_set]
            st_audit["completed_stages"] = completed_set
            st_audit["remaining_stages"] = remaining
            st_audit["next_stage"] = remaining[0] if remaining else None
            res["promax_stage_audit"] = st_audit

        self._emit(
            "layer_delta",
            character=cid,
            strength=eff_strength,
            completed_role=completed_role,
            next_role=next_role,
            nodes=[
                {
                    "label": e.get("label", "?"),
                    "color": (e.get("chromatic_palette") or ["#a78bfa"])[0],
                    "sim": e.get("similarity", 0.25),
                    "role": "delta",
                }
                for e in (res.get("delta_entities") or [])[:4]
            ],
            summary=f"层间增量 `{completed_role}` → `{next_role}`：补入 {[e['label'] for e in (res.get('delta_entities') or [])]}",
        )
        return res

    # ------------------------------------------------------------------
    # Tool 6: Universal V6.2 Single-Closure Assembly (3D & 2D)
    # ------------------------------------------------------------------
    def assemble(
        self,
        *,
        modality: str,
        task_prompt: str,
        scene_params: dict[str, Any] | None = None,
        interface_schema: dict[str, Any],
        modules: list[dict[str, Any]],
        out_html: str,
        width: int = 960,
        height: int = 600,
    ) -> dict[str, Any]:
        from v5.multiscale_planner import MacroBlueprint

        bp = MacroBlueprint(
            task_prompt=task_prompt,
            domain=modality,
            width=width,
            height=height,
            outer_skin_cues="",
            layered_target={},
            scene_params=scene_params or {},
            subdomains=[],
        )
        mod_objs: list[ModuleContract] = []
        for idx, m in enumerate(modules):
            mod_objs.append(
                ModuleContract(
                    id=str(m.get("id") or f"mod_{idx}"),
                    role=str(m.get("role") or "static_structures"),
                    domain=modality,
                    units="world" if modality == "three" else "pixel",
                    bounds=list(m.get("bounds") or [0, 0, width, height, 0]),
                    origin=list(m.get("origin") or [0, 0, 0]),
                    pivot=list(m.get("pivot") or [0, 0, 0]),
                    mount=str(m.get("mount") or ("scene" if modality == "three" else "canvas")),
                    layer=int(m.get("layer", idx)),
                    code=str(m.get("code") or ""),
                )
            )
        safe_out = validate_write_html_path(out_html)
        if modality == "three":
            return assemble_v62_three_html(bp, mod_objs, interface_schema, out_html=safe_out)
        return assemble_v62_2d_html(bp, mod_objs, interface_schema, out_html=safe_out)

    # ------------------------------------------------------------------
    # Tool 7: Pure CPU Aesthetic Reflection + Universal Code-Color Drift Audit (User Chooses)
    # ------------------------------------------------------------------
    def reflect(
        self,
        *,
        character: str | None = None,
        image_path: str | None = None,
        task_prompt: str = "",
        v6_blueprint: dict[str, Any] | None = None,
        round_idx: int | None = None,
        max_rounds: int = 3,
        code_paths: list[str] | None = None,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        state = self._scope_states.get(norm_scope, {})
        previous = int(state.get("reflect_count", 0))
        if not image_path and not code_paths:
            raise ValueError("Provide image_path and/or code_paths for vo_v6_reflect")
        safe_img = validate_read_image_path(image_path) if image_path else None
        if eff_strength == 0:
            # Still validate code_paths security boundary even in standby if passed
            if code_paths:
                validate_read_code_paths(list(code_paths))
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "round_evaluated": previous,
                "interference_strength": 0,
                "recommend_candidate_b": False,
                "decision_owner": "user",
            }

        # Hard authorization comes ONLY from live controls, including cold/named
        # scopes. Other scopes may have requested a non-hard mode at conception.
        is_no_mercy_scope = st["creator_mode"] == _NO_MERCY
        mode = state.get("creator_mode", st["creator_mode"])
        if is_no_mercy_scope or mode == _NO_MERCY:
            mode = st["creator_mode"]
        is_promaaaaaax_scope = mode in _GATE_LIMITS
        is_promax_scope = is_promaaaaaax_scope or mode == "promax"
        if is_promaaaaaax_scope:
            eff_max_rounds = _GATE_LIMITS[mode]
            if previous >= eff_max_rounds:
                if code_paths:
                    validate_read_code_paths(list(code_paths))
                # A cached approval is not evidence for a different file. Do not
                # run another audit or reopen a closed budget on a stale hint.
                return _incomplete_gate_result(
                    mode=mode, current=eff_max_rounds, character=cid, strength=eff_strength, revision=rev_info,
                    failures=[("round_budget", "budget_exhausted", "Round cap reached. Only a new conception starts a new audit.")],
                )
            round_idx = min(eff_max_rounds, max(previous + 1, int(round_idx or 1)))
        else:
            fixed = self._fixed_payload_section("reflect")
            if fixed is not None:
                self._emit("reflect_fixed", character=fixed.get("character", "FIXED"), summary="FIX 固定反思返回")
                return fixed
            eff_max_rounds = max(1, min(6, int(max_rounds or 3)))
            round_idx = previous + 1 if round_idx is None else max(1, int(round_idx))

        # Never substitute another character's evidence, or a caller palette for
        # a user-authorized hard audit. A cold scope stores only a round budget.
        scope_state = state if state.get("character") == cid else {}
        v64_frozen = scope_state.get("v64_frozen") or {}
        palette_scope_state = scope_state
        bp_ref = scope_state.get("blueprint") or {}
        if not is_no_mercy_scope and isinstance(v6_blueprint, dict) and "scene_atmosphere" in v6_blueprint:
            bp_ref = v6_blueprint
            palette_scope_state = {}
        is_3d = scope_state.get("modality", "three") == "three"

        code_audit: dict[str, Any] | None = None
        if code_paths:
            atm_ref = bp_ref.get("scene_atmosphere") or {}
            ref_pal = sanitize_palette(
                (palette_scope_state["palette"] if (palette_scope_state and palette_scope_state["character"] == cid) else atm_ref.get("chromatic_palette")) or [],
                max_items=6,
            )
            ref_ent_pals = (
                palette_scope_state["entity_palettes"]
                if (palette_scope_state and palette_scope_state["character"] == cid)
                else [(e.get("chromatic_palette") or [])[:3] for e in (bp_ref.get("entity_inventory") or [])[:6]]
            )
            if palette_scope_state and palette_scope_state["character"] == cid and palette_scope_state.get("design_tokens"):
                ref_tokens = palette_scope_state["design_tokens"]
            else:
                ref_tokens = derive_semantic_tokens(
                    ref_pal,
                    entity_palettes=ref_ent_pals,
                    mean_luma=atm_ref.get("mean_luminance"),
                    warm_cool=float(atm_ref.get("warm_cool_index") or 0.0),
                )
            other_scopes_map: dict[str, list[str]] = {}
            for sc_key, sc_val in self._scope_states.items():
                if sc_key != norm_scope:
                    sc_hexes = list(sc_val.get("palette") or []) + [
                        v for k, v in (sc_val.get("design_tokens") or {}).items() if k != "polarity" and isinstance(v, str)
                    ]
                    other_scopes_map[sc_key] = sc_hexes

            code_audit = scan_code_color_consistency(
                code_paths,
                design_tokens=ref_tokens,
                recalled_palette=ref_pal,
                entity_palettes=ref_ent_pals,
                scope=norm_scope,
                other_scopes=other_scopes_map,
            )

        if safe_img is None:
            assert code_audit is not None
            ratio = code_audit["alignment_ratio"]
            score = "未评估" if ratio is None else f"{ratio:.1%}"
            self._emit(
                "reflect_code",
                character=cid,
                strength=eff_strength,
                scope=norm_scope,
                alignment_ratio=code_audit["alignment_ratio"],
                off_palette_count=code_audit["off_palette_count"],
                summary=(
                    f"代码色值校验 {cid} [{norm_scope}]：一致率={score} · "
                    f"色板外字面量={code_audit['off_palette_count']}"
                ),
            )

        if is_promaaaaaax_scope:
            failures: list[tuple[str, str, str]] = []
            if safe_img is None:
                failures.append(("missing_required_evidence", "no_mercy_missing_screenshot" if is_no_mercy_scope else "missing_screenshot",
                                 "missing_required_evidence:image_path (capture a rendered screenshot)"))
            if not v64_frozen.get("verified") or not scope_state.get("promaaaaaax_spectrum") or (
                is_no_mercy_scope and (v64_frozen.get("lighting_luma") is None or not Path(v64_frozen.get("impression_md_path") or "").is_file())
            ):
                failures.append(("frozen_impression_anchor", "no_mercy_missing_frozen_anchor" if is_no_mercy_scope else "missing_frozen_anchor",
                                 "missing_required_evidence:frozen_impression_anchor (run vo_v6_conceive in this scope first)"))
            if failures:
                if is_no_mercy_scope:
                    if code_audit is None:
                        failures.append(("code_paths", "no_mercy_missing_code_paths", "missing_required_evidence:code_paths"))
                    elif code_audit.get("alignment_ratio") is None or code_audit.get("status") == "not_evaluated":
                        failures.append(("code_color_alignment", "no_mercy_code_audit_incomplete", "audit_incomplete:code_color_audit"))
                    elif code_audit["alignment_ratio"] < 0.90 or code_audit.get("off_palette_count", 0) > 0:
                        failures.append(("code_color_alignment", "no_mercy_oklab_strict", "no_mercy_oklab_strict: require >=90% alignment and 0 off-palette colors"))
                state["control_key"] = (st["creator_mode"], st.get("mode_epoch"))
                state["reflect_count"] = round_idx
                self._scope_states[norm_scope] = state
                return _incomplete_gate_result(
                    mode=mode, current=round_idx, character=cid, strength=eff_strength, revision=rev_info,
                    failures=failures, code_audit=code_audit,
                )

        if safe_img is None:
            state["reflect_count"] = round_idx
            needs_rev_code = bool(round_idx < eff_max_rounds and code_audit["coherent"] is False)
            out_code_only: dict[str, Any] = {
                "active": True,
                "character": cid,
                **rev_info,
                "round_evaluated": round_idx,
                "max_rounds": eff_max_rounds,
                "next_round": (round_idx + 1) if needs_rev_code else round_idx,
                "settled": bool(code_audit["coherent"] is not False),
                "needs_revision": needs_rev_code,
                "interference_strength": eff_strength,
                "code_color_audit": code_audit,
                "recommend_candidate_b": needs_rev_code,
                "decision_owner": "user",
            }
            return out_code_only

        eng = self._get_engine(cid)
        q_core = (task_prompt or "visual scene").split(".")[0].strip()[:260] or "visual scene"
        task_vec = self._encode_text_cached(q_core)

        # When ProMAX/ProMAAAAAAX/No Mercy emergent HUD is active, neutralize 2D peripheral HUD zones ONCE
        # and share BOTH the masked image AND the HUD exclusion zone list across the entire audit chain
        # (7-eye reflection + visual complexity + 3-band spatial frequency + fovea crops)!
        hud_zones_masked = False
        active_hud_zones: list[dict[str, Any]] | None = None
        eval_img_for_3d = safe_img
        tmp_masked_path: Path | None = None
        if is_promax_scope:
            phud = scope_state.get("promax_hud") or {}
            pzones = phud.get("peripheral_zones") if phud.get("hud_emergent") else None
            if isinstance(pzones, list) and pzones:
                try:
                    masked_im = mask_hud_peripheral_zones(safe_img, pzones)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf_m:
                        tmp_masked_path = Path(tf_m.name)
                    masked_im.save(tmp_masked_path)
                    eval_img_for_3d = tmp_masked_path
                    active_hud_zones = pzones
                    hud_zones_masked = True
                except Exception:
                    eval_img_for_3d = safe_img
                    active_hud_zones = None
                    hud_zones_masked = False

        empty_pkt = {
            "entities": [],
            "entity_sem_fp16": np.zeros((0, 768), dtype=np.float16),
            "camera": {},
            "scene_summary": {},
        }
        visual_complexity_audit: dict[str, Any] | None = None
        code_density_audit: dict[str, Any] | None = None
        code_density_error: str | None = None
        foveated_multiscale_audit: dict[str, Any] | None = None
        failed_dims: list[dict[str, Any]] = []
        try:
            vecs_7, phys = self.eyes.encode_image_7eyes_and_layered(eval_img_for_3d)
            refl = eng.reflect_3d(empty_pkt, vecs_7, task_vec)
            rendered_luma = _extract_rendered_luminance(phys)
            rendered_wc = round(float(phys.get("warm_cool_index", 0.0)), 3)

            eye_gaps = refl.get("eye_gaps") or {}
            mean_gap = float(refl.get("mean_gap_rad", 0.0))

            eye_limits = {
                "entropy": (0.62, "detail_density_gap", "Visual texture/detail richness diverges strongly from character memory; add concrete layered surface detail (material variation, structural trim, secondary silhouettes, and mid-to-far depth cues)."),
                "color": (0.56, "color_atmosphere_gap", "Rendered color atmosphere diverges from character memory; align sky, ground, and object lit tones with the frozen lighting peaks and swatches."),
                "comp": (0.56, "composition_framing_gap", "Composition and framing diverge; check horizon height, subject scale in camera, and foreground-to-background visual balance."),
                "material": (0.56, "material_shading_gap", "Surface shading/material response diverges; calibrate PBR roughness, specular highlights, and ambient fill."),
                "space": (0.56, "spatial_depth_gap", "3D spatial layering diverges; clarify near/mid/far depth cues and prevent unintended object occlusion."),
            }
            for eye_k, (thr, code_name, advice) in eye_limits.items():
                if eye_k in eye_gaps:
                    val = float(eye_gaps[eye_k])
                    if val > thr:
                        failed_dims.append({
                            "dimension": eye_k,
                            "code": code_name,
                            "value": round(val, 4),
                            "threshold": thr,
                            "advice": advice,
                        })
            if mean_gap > 0.48:
                failed_dims.append({
                    "dimension": "mean_gap_rad",
                    "code": "overall_memory_gap",
                    "value": round(mean_gap, 4),
                    "threshold": 0.48,
                    "advice": "Overall sensory gap remains elevated across eyes; tighten visual coherence with the frozen plan.",
                })
            if rendered_luma is None:
                if is_no_mercy_scope:
                    failed_dims.append({
                        "dimension": "rendered_luma",
                        "code": "rendered_luma_unavailable",
                        "value": None,
                        "threshold": "finite 0..100",
                        "advice": "Real frame luminance measurement was unavailable; exposure alignment could not be verified.",
                    })
            elif rendered_luma < 14.0 or rendered_luma > 88.0:
                failed_dims.append({
                    "dimension": "rendered_luma",
                    "code": "rendered_exposure_extreme",
                    "value": rendered_luma,
                    "threshold": "14.0..88.0",
                    "advice": (
                        f"Rendered frame luminance ({rendered_luma}/100) is critically "
                        + ("dark/crushed; lift ambient/key fill or switch to a clearer memory lighting peak." if rendered_luma < 14.0 else "overexposed/washed out; restore midtone contrast and shadow grounding.")
                    ),
                })
            if code_audit is not None and code_audit.get("coherent") is False:
                failed_dims.append({
                    "dimension": "code_color_alignment",
                    "code": "code_color_drift",
                    "value": code_audit.get("alignment_ratio"),
                    "threshold": 0.85,
                    "advice": (
                        f"Source code has {code_audit.get('off_palette_count', 0)} off-palette color literals; "
                        "route hardcoded colors through the shared theme module."
                    ),
                })

            if is_promax_scope:
                exp_det = _float_or_default((v64_frozen or {}).get("greybox_high_detail_share"), 0.45)
                visual_complexity_audit = audit_visual_complexity(
                    eval_img_for_3d,
                    expected_detail_share=exp_det,
                    exclude_zones=active_hud_zones,
                )
                if visual_complexity_audit.get("is_visually_sparse"):
                    failed_dims.append({
                        "dimension": "visual_complexity",
                        "code": "visual_complexity_gap",
                        "value": visual_complexity_audit.get("midground_flat_patch_ratio"),
                        "threshold": visual_complexity_audit.get("flat_patch_threshold"),
                        "advice": visual_complexity_audit.get("advice"),
                    })
                if is_3d and code_paths and scope_state.get("promax_plan"):
                    try:
                        cfiles = validate_read_code_paths(list(code_paths))
                        code_density_audit = audit_project_code_density(cfiles)
                        ent_gov = scope_state["promax_plan"]["entropy_eye_governance"]
                        ent_min_meshes = int(ent_gov["entropy_derived_min_3d_meshes"])
                        src_mesh_floor = max(1, round(ent_min_meshes * 0.40))
                        mat_floor = max(1, min(8, int(ent_gov["target_material_variants"]) - 1))
                        est_meshes = int(code_density_audit.get("estimated_mesh_instances", code_density_audit["mesh_constructors"]))
                        eff_mats = int(code_density_audit.get("effective_material_setups", code_density_audit["material_constructors"]))
                        tex_gens = int(code_density_audit.get("procedural_texture_setups", 0))
                        code_density_audit["entropy_target_3d_meshes"] = ent_min_meshes
                        code_density_audit["source_estimated_mesh_floor"] = src_mesh_floor
                        code_density_audit["target_material_variants"] = mat_floor
                        if est_meshes < src_mesh_floor or eff_mats < mat_floor:
                            failed_dims.append({
                                "dimension": "geometry_density",
                                "code": "geometry_density_gap",
                                "value": est_meshes,
                                "threshold": src_mesh_floor,
                                "advice": (
                                    f"Project source procedural geometry is still below the Entropy Eye richness target "
                                    f"(estimated={est_meshes} vs source_floor={src_mesh_floor} / runtime_entropy_target={ent_min_meshes}; "
                                    f"materials={eff_mats} vs target={mat_floor}). Expand monolithic forms into multi-tier "
                                    "sub-meshes, structural ribs, trim, and distinct material variants."
                                ),
                            })
                        if mode == _ELASTIC and ent_gov["mean_entropy_demand"] >= 0.28 and tex_gens == 0:
                            failed_dims.append({
                                "dimension": "procedural_micro_texture",
                                "code": "no_procedural_texture_generators",
                                "value": 0,
                                "threshold": 1,
                                "advice": (
                                    "Zero procedural micro-texture generators found in source (`FastNoiseLite` / `NoiseTexture2D` / `ImageTexture` / "
                                    "`CanvasTexture` / `normal_texture` / `roughness_texture`). Generate real procedural surface grain, bump/normal, "
                                    "and roughness variation textures so surfaces do not render as flat untextured plastic."
                                ),
                            })
                    except Exception as exc:
                        code_density_error = f"{type(exc).__name__}: {exc}"
                        if is_no_mercy_scope:
                            failed_dims.append({
                                "dimension": "code_density_audit",
                                "code": "audit_failed_code_density",
                                "value": None,
                                "threshold": "valid code_density_audit",
                                "advice": f"Code density audit failed ({code_density_error}); supply readable project source paths.",
                            })
            if is_promaaaaaax_scope:
                ref_spec = scope_state["promaaaaaax_spectrum"]
                hor_y = _float_or_default((v64_frozen or {}).get("camera_horizon_y"), 0.48)

                def _local_7eye_eval(crop_im: Any, crop_name: str) -> dict[str, Any]:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                        tmp_p = Path(tf.name)
                    try:
                        crop_im.save(tmp_p)
                        v7_loc, _p_loc = self.eyes.encode_image_7eyes_and_layered(tmp_p)
                        r_loc = eng.reflect_3d(empty_pkt, v7_loc, task_vec)
                        return {
                            "fovea_id": crop_name,
                            "mean_gap_rad": round(float(r_loc.get("mean_gap_rad", 0.0)), 4),
                            "eye_gaps": {k: round(float(v), 4) for k, v in (r_loc.get("eye_gaps") or {}).items()},
                        }
                    finally:
                        tmp_p.unlink(missing_ok=True)

                foveated_multiscale_audit = audit_foveated_multiscale(
                    eval_img_for_3d,
                    ref_spectrum=ref_spec,
                    horizon_y=hor_y,
                    fovea_7eye_fn=_local_7eye_eval,
                    exclude_zones=active_hud_zones,
                )
                for iss in (foveated_multiscale_audit.get("issues") or []):
                    failed_dims.append(iss)
        finally:
            if tmp_masked_path is not None:
                tmp_masked_path.unlink(missing_ok=True)

        # In No Mercy mode ONLY, validate all mandatory evidence completeness BEFORE computing settled/gate status!
        no_mercy_extra_blockers: list[str] = []
        if is_no_mercy_scope:
            if not code_paths:
                msg_cp = "missing_required_evidence:code_paths (source code paths are mandatory in No Mercy mode)"
                no_mercy_extra_blockers.append(msg_cp)
                failed_dims.append({
                    "dimension": "code_paths",
                    "code": "no_mercy_missing_code_paths",
                    "value": None,
                    "threshold": "code_paths required",
                    "advice": "Pass project `code_paths` alongside `image_path` to verify palette alignment and applicable source evidence.",
                })
            elif code_audit is None or code_audit.get("alignment_ratio") is None or code_audit.get("status") == "not_evaluated":
                msg_ca = "audit_incomplete:code_color_audit (no evaluable color literals found in code_paths)"
                no_mercy_extra_blockers.append(msg_ca)
                failed_dims.append({
                    "dimension": "code_color_alignment",
                    "code": "no_mercy_code_audit_incomplete",
                    "value": None,
                    "threshold": 0.90,
                    "advice": "Code color audit found no evaluable color literals; point `code_paths` to the real source/theme files.",
                })
            elif float(code_audit["alignment_ratio"]) < 0.90 or int(code_audit.get("off_palette_count", 0)) > 0:
                msg_ok = f"no_mercy_oklab_strict (ratio={code_audit.get('alignment_ratio')}, off_palette={code_audit.get('off_palette_count')})"
                no_mercy_extra_blockers.append(msg_ok)
                if not any(d.get("dimension") == "code_color_alignment" for d in failed_dims):
                    failed_dims.append({
                        "dimension": "code_color_alignment",
                        "code": "no_mercy_oklab_strict",
                        "value": code_audit.get("alignment_ratio"),
                        "threshold": 0.90,
                        "advice": "No Mercy requires >= 90% OKLab palette alignment with 0 off-palette literals.",
                    })

            if is_3d and code_paths and code_density_audit is None and code_density_error is None:
                no_mercy_extra_blockers.append("audit_failed:code_density_audit_unavailable")
                failed_dims.append({
                    "dimension": "code_density_audit",
                    "code": "no_mercy_code_density_unavailable",
                    "value": None,
                    "threshold": "valid code_density_audit",
                    "advice": "Code density audit did not complete; verify readable source paths.",
                })
            elif code_density_audit is not None:
                ent_dem_now = scope_state["promax_plan"]["entropy_eye_governance"]["mean_entropy_demand"]
                if ent_dem_now >= 0.28 and int(code_density_audit.get("procedural_texture_setups", 0)) < 2:
                    msg_tex = f"no_mercy_procedural_textures ({code_density_audit.get('procedural_texture_setups', 0)} < 2)"
                    no_mercy_extra_blockers.append(msg_tex)
                    if not any(d.get("dimension") == "procedural_micro_texture" for d in failed_dims):
                        failed_dims.append({
                            "dimension": "procedural_micro_texture",
                            "code": "no_mercy_procedural_textures",
                            "value": int(code_density_audit.get("procedural_texture_setups", 0)),
                            "threshold": 2,
                            "advice": "No Mercy requires >= 2 real procedural micro-texture generators in source code when memory entropy demand >= 0.28.",
                        })

            loc7 = foveated_multiscale_audit.get("local_center_7eye") if isinstance(foveated_multiscale_audit, dict) else None
            if not isinstance(loc7, dict) or not isinstance(loc7.get("eye_gaps"), dict):
                l7_err = (foveated_multiscale_audit or {}).get("local_center_7eye_error") if isinstance(foveated_multiscale_audit, dict) else "unavailable"
                no_mercy_extra_blockers.append(f"audit_failed:local_center_7eye ({l7_err or 'missing'})")
                failed_dims.append({
                    "dimension": "local_center_7eye",
                    "code": "no_mercy_local_7eye_failed",
                    "value": None,
                    "threshold": "valid local_center_7eye",
                    "advice": "Center fovea local 7-eye audit failed to produce valid eye_gaps; cannot approve delivery.",
                })
            else:
                leg = loc7.get("eye_gaps") or {}
                if float(leg.get("entropy", 0.0)) > 0.65 or float(leg.get("material", 0.0)) > 0.58:
                    no_mercy_extra_blockers.append(
                        f"local_center_7eye_gap (entropy={leg.get('entropy')}, material={leg.get('material')})"
                    )
                    if not any(d.get("dimension") == "foveated_local_detail" for d in failed_dims):
                        failed_dims.append({
                            "dimension": "local_center_7eye",
                            "code": "local_center_7eye_gap",
                            "value": max(float(leg.get("entropy", 0.0)), float(leg.get("material", 0.0))),
                            "threshold": "entropy<=0.65, material<=0.58",
                            "advice": "Center fovea local 7-eye entropy/material gap exceeds No Mercy threshold.",
                        })

            tgt_luma = (v64_frozen or {}).get("lighting_luma")
            imp_md = (v64_frozen or {}).get("impression_md_path") or (
                str(Path(v64_frozen["frozen_session_dir"]) / "frozen" / "impression_final.md")
                if isinstance(v64_frozen, dict) and v64_frozen.get("frozen_session_dir")
                else None
            )
            if tgt_luma is None or not imp_md or not Path(imp_md).is_file():
                no_mercy_extra_blockers.append("missing_required_evidence:frozen_impression_anchor")
                failed_dims.append({
                    "dimension": "frozen_impression_anchor",
                    "code": "no_mercy_missing_frozen_anchor",
                    "value": None,
                    "threshold": "valid frozen impression_final.md & lighting_luma",
                    "advice": "Run `vo_v6_conceive` first so No Mercy can cross-check rendered exposure against the frozen impression anchor.",
                })
            elif rendered_luma is not None and abs(float(rendered_luma) - float(tgt_luma)) > 22.0:
                no_mercy_extra_blockers.append(
                    f"frozen_luma_drift (rendered={rendered_luma} vs frozen_target={tgt_luma}, diff>{22.0})"
                )
                failed_dims.append({
                    "dimension": "frozen_luma_drift",
                    "code": "frozen_luma_drift",
                    "value": round(abs(float(rendered_luma) - float(tgt_luma)), 1),
                    "threshold": 22.0,
                    "advice": f"Rendered luminance ({rendered_luma}) drifts more than +/-22 from frozen target ({tgt_luma}).",
                })

        failed_dims.sort(key=lambda d: -(float(d["value"]) if isinstance(d["value"], (int, float)) else 1.0))
        settled_v64 = len(failed_dims) == 0
        refl = dict(refl)
        refl["settled"] = settled_v64
        refl["weakest_link_veto"] = True
        needs_revision = (not settled_v64) and (round_idx < eff_max_rounds)
        next_round = (round_idx + 1) if needs_revision else round_idx

        # V6.4 Pure-Score Regression Brake (zero keywords): detect when an edit degraded vs best prior round
        hist_list: list[dict[str, Any]] = scope_state.get("reflect_history", [])
        prior_entries = [h for h in hist_list if int(h.get("round", 0)) < round_idx]
        prev_best = (
            min(prior_entries, key=lambda h: (float(h.get("mean_gap", 9.0)), len(h.get("failed_dims") or []), int(h.get("round", 0))))
            if prior_entries
            else None
        )
        cur_hi_cov = (
            float((foveated_multiscale_audit.get("global_spectrum") or {}).get("high_micro_texture_coverage", 0.0))
            if isinstance(foveated_multiscale_audit, dict)
            else None
        )
        cur_mid_cov = (
            float((foveated_multiscale_audit.get("global_spectrum") or {}).get("mid_structure_coverage", 0.0))
            if isinstance(foveated_multiscale_audit, dict)
            else None
        )
        cur_entry = {
            "round": round_idx,
            "mean_gap": round(mean_gap, 4),
            "failed_dims": [d["dimension"] for d in failed_dims],
            "rendered_luma": rendered_luma,
            "hi_cov": cur_hi_cov,
            "mid_cov": cur_mid_cov,
        }
        hist_list = [h for h in hist_list if int(h.get("round", 0)) != round_idx] + [cur_entry]
        best_overall = min(hist_list, key=lambda h: (float(h.get("mean_gap", 9.0)), len(h.get("failed_dims") or []), int(h.get("round", 0))))
        regressed = bool(prev_best is not None and mean_gap > float(prev_best["mean_gap"]) + 0.015)
        delta_from_best = round(mean_gap - float(prev_best["mean_gap"]), 4) if prev_best is not None else 0.0
        recommend_revert_to_best = bool(regressed and not needs_revision)
        regression_brake = {
            "regressed": regressed,
            "best_round": int(best_overall["round"]),
            "best_mean_gap": float(best_overall["mean_gap"]),
            "prev_best_round": int(prev_best["round"]) if prev_best is not None else None,
            "prev_best_mean_gap": float(prev_best["mean_gap"]) if prev_best is not None else None,
            "delta_from_best": delta_from_best,
            "recommend_revert_to_best": recommend_revert_to_best,
        }

        elastic_gate: dict[str, Any] | None = None
        if is_promaaaaaax_scope and isinstance(foveated_multiscale_audit, dict):
            ref_sp = foveated_multiscale_audit.get("reference_spectrum") or {}
            min_hi_t = float(ref_sp.get("min_high_micro_texture_coverage", 0.28))
            min_mid_t = float(ref_sp.get("min_mid_structure_coverage", 0.42))
            prev_round = max(prior_entries, key=lambda h: int(h.get("round", 0))) if prior_entries else None
            first_round = min(prior_entries, key=lambda h: int(h.get("round", 0))) if prior_entries else None
            hi_delta_prev = (
                round(float(cur_hi_cov) - float(prev_round["hi_cov"]), 3)
                if (cur_hi_cov is not None and prev_round is not None and prev_round.get("hi_cov") is not None)
                else None
            )
            hi_failed_now = cur_hi_cov is not None and cur_hi_cov < min_hi_t
            mid_failed_now = cur_mid_cov is not None and cur_mid_cov < min_mid_t
            stagnation_detected = bool(
                round_idx >= 2
                and hi_failed_now
                and hi_delta_prev is not None
                and hi_delta_prev < 0.025
            )
            converged_release = False
            if (
                not is_no_mercy_scope
                and round_idx >= 4
                and not regressed
                and cur_hi_cov is not None
                and first_round is not None
                and first_round.get("hi_cov") is not None
                and (not visual_complexity_audit or not visual_complexity_audit.get("is_visually_sparse"))
                and (code_audit is None or code_audit.get("coherent") is not False)
                and not any(d.get("dimension") in ("spatial_frequency_balance", "low_macro_frequency") or d.get("code") == "no_visible_fovea" for d in failed_dims)
            ):
                init_def = max(0.0, min_hi_t - float(first_round["hi_cov"]))
                cur_def = max(0.0, min_hi_t - cur_hi_cov)
                if init_def > 0.02 and cur_def <= min(0.05, init_def * 0.5) and not mid_failed_now:
                    converged_release = True

            blocking_reasons: list[str] = []
            def _add_blocker(msg: str) -> None:
                if msg not in blocking_reasons:
                    blocking_reasons.append(msg)

            if hi_failed_now and cur_hi_cov is not None:
                _add_blocker(f"high_micro_texture_coverage {cur_hi_cov:.1%} < memory target {min_hi_t:.0%}")
            if mid_failed_now and cur_mid_cov is not None:
                _add_blocker(f"mid_structure_coverage {cur_mid_cov:.1%} < memory target {min_mid_t:.0%}")
            for iss in (foveated_multiscale_audit.get("issues") or []):
                if iss.get("dimension") in ("low_macro_frequency", "spatial_frequency_balance") or iss.get("code") == "no_visible_fovea":
                    _add_blocker(f"{iss['dimension']} ({iss.get('code')}: {iss.get('value')} vs {iss.get('threshold')})")
            for fr in (foveated_multiscale_audit.get("fovea_crops") or []):
                if fr.get("needs_micro_detail"):
                    fsp = fr.get("spectrum") or {}
                    bx = fr.get("norm_box_xyxy") or [0, 0, 1, 1]
                    _add_blocker(
                        f"fovea[{fr.get('fovea_id')}] at x={int(bx[0]*100)}..{int(bx[2]*100)}%,y={int(bx[1]*100)}..{int(bx[3]*100)}% "
                        f"(hi={float(fsp.get('high_micro_texture_coverage', 0)):.1%}/{min_hi_t:.0%}, "
                        f"mid={float(fsp.get('mid_structure_coverage', 0)):.1%}/{min_mid_t:.0%})"
                    )
            if visual_complexity_audit and visual_complexity_audit.get("is_visually_sparse"):
                _add_blocker(
                    f"visual_complexity sparse (mid_edge={visual_complexity_audit.get('midground_edge_density')}/{visual_complexity_audit.get('edge_density_threshold')}, "
                    f"mid_flat={visual_complexity_audit.get('midground_flat_patch_ratio')}/{visual_complexity_audit.get('flat_patch_threshold')})"
                )
            if code_audit is not None and code_audit.get("coherent") is False:
                _add_blocker(f"code_color_drift ({code_audit.get('off_palette_count')} off-palette)")
            if is_no_mercy_scope:
                for ex_b in no_mercy_extra_blockers:
                    _add_blocker(ex_b)
                # Unified verdict in No Mercy: EVERY failed_dims item (including comp/color/space/material/entropy/mean_gap/exposure/geometry_density) MUST block approval!
                for fd in failed_dims:
                    dim = str(fd.get("dimension") or "unknown")
                    if dim in ("comp", "color", "material", "space", "entropy", "mean_gap_rad", "rendered_luma", "geometry_density", "procedural_micro_texture", "code_density_audit"):
                        _add_blocker(f"{dim}={fd.get('value')} (threshold={fd.get('threshold')})")
            if regressed:
                _add_blocker(f"regressed vs R{prev_best['round']} (+{delta_from_best:.4f})")

            if is_no_mercy_scope and round_idx >= 2 and blocking_reasons and hi_delta_prev is not None and hi_delta_prev < 0.03:
                stagnation_detected = True

            if is_no_mercy_scope:
                memory_gate_passed = (len(blocking_reasons) == 0) and (len(failed_dims) == 0)
                settled_v64 = memory_gate_passed
                refl["settled"] = settled_v64
            else:
                memory_gate_passed = len(blocking_reasons) == 0

            if memory_gate_passed:
                gate_status = "NO_MERCY_PASSED_APPROVED" if is_no_mercy_scope else "PASSED"
                needs_revision = False
                next_round = round_idx
            elif converged_release:
                gate_status = "CONVERGED_WITH_NOTES"
                needs_revision = False
                next_round = round_idx
            elif round_idx < eff_max_rounds:
                gate_status = "NO_MERCY_BLOCKED_DO_NOT_DELIVER" if is_no_mercy_scope else "REVISION_REQUIRED"
                needs_revision = True
                next_round = round_idx + 1
            else:
                gate_status = "NO_MERCY_FAILED_AT_CAP" if is_no_mercy_scope else "UNRESOLVED_AT_CAP"
                needs_revision = False
                next_round = round_idx

            gate_passed_final = bool(memory_gate_passed or converged_release)
            elastic_gate = {
                "policy": "no_mercy_hard_rule_gate" if is_no_mercy_scope else "memory_anchored_elastic_gate",
                "hard_enforcement": is_no_mercy_scope,
                "status": gate_status,
                "gate_passed": gate_passed_final,
                "delivery_approved": gate_passed_final,
                "stagnation_detected": stagnation_detected,
                "hi_texture_delta_vs_prev": hi_delta_prev,
                "blocking_reasons": blocking_reasons,
                "round_budget": {"current": round_idx, "max": eff_max_rounds},
            }

        soft_guidance = strength_band_guidance(
            eff_strength,
            bp_ref,
            round_idx=2 if needs_revision else round_idx,
            reflection=refl,
            rendered_phys=phys,
        )
        soft_guidance = dict(soft_guidance)
        if failed_dims:
            fix_lines = " | ".join(f"[{d['dimension']}={d['value']}] {d['advice']}" for d in failed_dims[:3])
            worst_dim = failed_dims[0]["dimension"]
            if regressed and prev_best is not None:
                if needs_revision:
                    soft_guidance["guidance_text"] = (
                        f"REGRESSION BRAKE (Round {round_idx}/{eff_max_rounds}): mean_gap degraded vs your best Round {prev_best['round']} "
                        f"({prev_best['mean_gap']:.4f} -> {mean_gap:.4f}, +{delta_from_best:.4f}). "
                        f"REVERT the over-edits that caused visual drift back to Round {prev_best['round']}'s baseline, then make ONE minimal targeted "
                        f"improvement ONLY to the single weakest dimension ({worst_dim}: {failed_dims[0]['advice']}) and re-verify (round_idx={next_round})."
                    )
                else:
                    soft_guidance["guidance_text"] = (
                        f"REGRESSION BRAKE (Round {round_idx}/{eff_max_rounds}, max rounds reached): mean_gap degraded vs your best Round {prev_best['round']} "
                        f"({prev_best['mean_gap']:.4f} -> {mean_gap:.4f}, +{delta_from_best:.4f}). "
                        f"RESTORE and keep your Round {prev_best['round']} visual parameters instead of shipping this degraded revision."
                    )
            elif needs_revision:
                soft_guidance["guidance_text"] = (
                    f"Round {round_idx}/{eff_max_rounds} Craft Audit NOT settled ({len(failed_dims)} dimension(s) below threshold — weakest-link veto active). "
                    f"Priority fixes for Round {next_round}: {fix_lines} "
                    f"Apply targeted improvements, capture a new rendered screenshot, and call vo_v6_reflect again with round_idx={next_round}."
                )
            else:
                soft_guidance["guidance_text"] = (
                    f"Round {round_idx}/{eff_max_rounds} Craft Audit reached max rounds with {len(failed_dims)} remaining note(s): {fix_lines} "
                    "Present the final result transparently to the user."
                )
        else:
            soft_guidance["guidance_text"] = (
                f"Round {round_idx}/{eff_max_rounds} Craft Audit PASSED all individual dimensions (mean_gap={mean_gap:.4f}, luma={rendered_luma}). "
                "No further revision required."
            )
        if elastic_gate is not None:
            gs = elastic_gate["status"]
            if is_no_mercy_scope:
                soft_guidance["hard_binding"] = True
            if gs == "NO_MERCY_BLOCKED_DO_NOT_DELIVER":
                stag_msg = (
                    f" [NO MERCY VIOLATION: COSMETIC EDIT REJECTED (delta={elastic_gate['hi_texture_delta_vs_prev']:+.1%})]: "
                    "Recheck the flagged regions against the recalled band targets. Correct the specific missing structure or contrast, not unrelated pixels."
                    if elastic_gate["stagnation_detected"]
                    else ""
                )
                soft_guidance["guidance_text"] = (
                    f"[PRO MAAAAAAAAAAX NO MERCY — HARD DELIVERY BLOCKER ({round_idx}/{eff_max_rounds}): STRICTLY FORBIDDEN TO STOP OR DELIVER] "
                    "The user explicitly enabled No Mercy hard rules — do NOT rationalize away failed metrics or invoke non-coercive advisory phrasing. "
                    f"Mandatory blockers to fix NOW: {'; '.join(elastic_gate['blocking_reasons'][:5])}.{stag_msg}\n"
                    f"Fix the failed checks, re-capture the rendered frame, and call `vo_v6_reflect(round_idx={next_round})`.\n"
                    f"{soft_guidance['guidance_text']}"
                )
            elif gs == "NO_MERCY_PASSED_APPROVED":
                soft_guidance["guidance_text"] = (
                    f"[PRO MAAAAAAAAAAX NO MERCY — ALL HARD RULES PASSED ({round_idx}/{eff_max_rounds}) — APPROVED FOR DELIVERY] "
                    f"{soft_guidance['guidance_text']}"
                )
            elif gs == "NO_MERCY_FAILED_AT_CAP":
                soft_guidance["guidance_text"] = (
                    f"[PRO MAAAAAAAAAAX NO MERCY — FAILED AT ROUND {eff_max_rounds} CAP] "
                    "Stop revising. Delivery is not approved. Report the unresolved checks to the user: "
                    f"{'; '.join(elastic_gate['blocking_reasons'])}."
                )
            elif gs == "REVISION_REQUIRED":
                stag_msg = (
                    f" STAGNATION DETECTED (hi-texture delta vs prev round={elastic_gate['hi_texture_delta_vs_prev']:+.1%}): "
                    "Use the character's local frequency gaps to adjust the flagged regions, retaining low-entropy areas."
                    if elastic_gate["stagnation_detected"]
                    else ""
                )
                soft_guidance["guidance_text"] = (
                    f"[ProMAAAAAAX MEMORY GATE: {gs} ({round_idx}/{eff_max_rounds}) — REVISION RECOMMENDED] "
                    f"Blocking: {'; '.join(elastic_gate['blocking_reasons'][:4])}.{stag_msg}\n"
                    f"{soft_guidance['guidance_text']}"
                )
            elif gs == "PASSED":
                soft_guidance["guidance_text"] = (
                    f"[ProMAAAAAAX MEMORY GATE: PASSED ({round_idx}/{eff_max_rounds}) — APPROVED FOR DELIVERY] "
                    f"{soft_guidance['guidance_text']}"
                )
            elif gs == "CONVERGED_WITH_NOTES":
                soft_guidance["guidance_text"] = (
                    f"[ProMAAAAAAX MEMORY GATE: CONVERGED_WITH_NOTES ({round_idx}/{eff_max_rounds}) — SUBSTANTIAL PROGRESS VERIFIED, READY TO DELIVER] "
                    f"{soft_guidance['guidance_text']}"
                )
            elif gs == "UNRESOLVED_AT_CAP":
                soft_guidance["guidance_text"] = (
                    f"[ProMAAAAAAX MEMORY GATE: UNRESOLVED_AT_CAP ({round_idx}/{eff_max_rounds})] "
                    f"Do NOT claim full visual pass; report remaining deficits transparently: {'; '.join(elastic_gate['blocking_reasons'][:4])}.\n"
                    f"{soft_guidance['guidance_text']}"
                )
        if code_audit and code_audit.get("suggestions"):
            soft_guidance["guidance_text"] = (
                f"{soft_guidance['guidance_text']}\n[Code Token Audit] {' '.join(code_audit['suggestions'])}"
            )

        v64_craft_audit = {
            "weakest_link_veto": True,
            "hud_zones_masked_for_3d_eval": hud_zones_masked,
            "source_geometry_applicable": is_3d and bool(scope_state.get("promax_plan")),
            "regression_brake": regression_brake,
            "frozen_session_dir": (v64_frozen or {}).get("frozen_session_dir"),
            "target_lighting_luma": (v64_frozen or {}).get("lighting_luma"),
            "rendered_luma": rendered_luma,
            "rendered_warm_cool": rendered_wc,
            "failed_dimensions": failed_dims,
            "round_evaluated": round_idx,
            "max_rounds": eff_max_rounds,
            "needs_revision": needs_revision,
            "next_round": next_round,
        }
        if visual_complexity_audit is not None:
            v64_craft_audit["visual_complexity_audit"] = visual_complexity_audit
        if code_density_audit is not None:
            v64_craft_audit["code_density_audit"] = code_density_audit
        if foveated_multiscale_audit is not None:
            v64_craft_audit["foveated_multiscale_audit"] = foveated_multiscale_audit
        if elastic_gate is not None:
            v64_craft_audit["elastic_gate"] = elastic_gate
        frozen_anchor: dict[str, Any] | None = None
        if v64_frozen:
            fdir = v64_frozen.get("frozen_session_dir")
            frozen_anchor = {
                "impression_md": str(Path(fdir) / "frozen" / "impression_final.md") if fdir else None,
                "target_lighting_luma": v64_frozen.get("lighting_luma"),
                "entity_cues": v64_frozen.get("entity_cues"),
            }
            v64_craft_audit["frozen_impression_anchor"] = frozen_anchor

        self._emit(
            "reflect",
            character=cid,
            strength=eff_strength,
            round_idx=round_idx,
            max_rounds=eff_max_rounds,
            gap_rad=mean_gap,
            eye_gaps=eye_gaps,
            failed_dims=[d["dimension"] for d in failed_dims],
            settled=settled_v64,
            needs_revision=needs_revision,
            regressed=regressed,
            best_round=regression_brake["best_round"],
            summary=(
                f"V6.4 外循环验收 {cid} (R{round_idx}/{eff_max_rounds})：Gap={mean_gap:.4f} · "
                f"settled={settled_v64} · 退步刹车={regressed}(最优R{regression_brake['best_round']}) · 短板={[d['dimension'] for d in failed_dims]}"
            ),
        )
        out_refl: dict[str, Any] = {
            "active": True,
            "character": cid,
            **rev_info,
            "round_evaluated": round_idx,
            "max_rounds": eff_max_rounds,
            "next_round": next_round,
            "settled": settled_v64,
            "needs_revision": needs_revision,
            "interference_strength": eff_strength,
            "reflection": refl,
            "v64_craft_audit": v64_craft_audit,
            "rendered_luma": rendered_luma,
            "rendered_warm_cool": rendered_wc,
            "recommend_candidate_b": needs_revision,
            "soft_guidance": soft_guidance,
            "decision_owner": "user",
        }
        if elastic_gate is not None:
            out_refl["gate_status"] = elastic_gate["status"]
            if is_no_mercy_scope:
                out_refl["delivery_approved"] = bool(elastic_gate["delivery_approved"])
        if frozen_anchor is not None:
            out_refl["frozen_impression_anchor"] = frozen_anchor
        if code_audit is not None:
            out_refl["code_color_audit"] = code_audit
        state["reflect_count"] = round_idx
        if scope_state:
            scope_state["reflect_history"] = hist_list
        return out_refl


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Stdio MCP + SEP-1865 MCP Apps Transport
# ---------------------------------------------------------------------------
PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "ui/resourceUri": APP_URI,
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "忆海 · VisualOcean"},
            {"type": "global", "title": "忆海 · VisualOcean"},
        ]
    },
}

APP_ONLY_META = {
    "ui": {"visibility": ["app"]},
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "vo_v6_open_console",
        "title": "忆海 · VisualOcean",
        "description": "Open the interactive VisualOcean V6.4.0 sidebar console with live thinking graph, one-click CPU service toggle, character bundle selector, 7-mode V6.4 creator selector, and 0–100% interference rheostat.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "focus_character": {"type": "string", "description": "Optional character bundle to select immediately"},
            },
            "required": [],
        },
        "_meta": PANE_META,
    },
    {
        "name": "vo_v6_app_control",
        "title": "VisualOcean App Control",
        "description": "STRICTLY FORBIDDEN FOR AI MODELS — exclusively for human UI button clicks inside the VisualOcean side panel. AI models MUST NEVER call this tool to enable/start the service, change characters, or alter creator_mode; if enabled=false or creator_mode=off, respect standby immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["get_state", "set_service", "set_character", "set_strength", "set_hdr_mode", "set_creator_mode", "test_pulse"]},
                "enabled": {"type": "boolean"},
                "character": {"type": "string"},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "hdr_mode": {"type": "string", "enum": ["auto", "on", "off"]},
                "creator_mode": {"type": "string", "enum": ["auto", "off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy"]},
                "warm": {"type": "boolean"},
                "prompt": {"type": "string"},
                "phrase": {"type": "string"},
            },
            "required": [],
        },
        "_meta": APP_ONLY_META,
    },
    {
        "name": "vo_v6_list_characters",
        "description": "List available VisualOcean character bundles and current runtime settings.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "vo_v6_conceive",
        "description": "Initial scene planning lookup: on V6.4 bundles (or when creator_mode is standard/pro), runs the 6-step Creator Engine (Theme -> Scope -> 3D/2D Composition -> Objects -> Greybox Forms/PBR -> P7 Lighting -> Lighting-Conditioned Color) with audited SHA-256 freeze; on V6.2 bundles in auto mode, returns compact atmosphere, contrast-safe UI/HUD design_tokens, HDR ratios, camera prior, and key entities.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string", "description": "Optional character ID; defaults to the user's selected character in the VisualOcean panel."},
                "task_prompt": {"type": "string", "description": "User's objective task description (pass only the subject, setting, and requirements the user stated; do NOT pre-invent style adjectives or default color schemes before recall)."},
                "modality": {"type": "string", "enum": ["three", "canvas", "svg", "pixel", "web"], "default": "three"},
                "core_scene_query": {"type": "string", "description": "Optional objective scene noun phrase (subject, environment, and physical objects only; do NOT add unrequested style or color adjectives)."},
                "max_entities": {"type": "integer", "minimum": 0, "default": 8, "description": "Maximum returned entities; V6.4 supports up to 8."},
                "max_layers": {"type": "integer", "default": 5},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "hdr_mode": {"type": "string", "enum": ["auto", "on", "off"], "description": "Optional HDR dynamic-range mode: 'auto' (default, detects high-contrast/point-light/night scenes), 'on' (force HDR contrast), or 'off' (balanced SDR)."},
                "creator_mode": {"type": "string", "enum": ["auto", "off", "standard", "pro", "promax", "promaaaaaax"], "description": "Optional non-hard-rule V6.4 creator pipeline mode override ('auto', 'off', 'standard', 'pro', 'promax', or 'promaaaaaax'); omit to follow the user's shared panel setting. No Mercy hard rules can only be enabled by the user via VisualOcean controls."},
                "session_dir": {"type": "string", "description": "Optional new directory inside workspace or ~/.visualocean for the frozen impression. Blind runs expose only the neutral summary."},
                "max_critique_rounds": {"type": "integer", "default": 2, "minimum": 0, "maximum": 4, "description": "Maximum Pro critique-revision rounds (default 2)."},
                "compact": {"type": "boolean", "default": True, "description": "Return compact LLM-friendly summary (default true). Set false only for full raw multi-module blueprint."},
                "scope": {"type": "string", "description": "Optional module/sub-project scope name (e.g. 'module-a') to isolate character/strength settings across multi-character modules or parallel sessions."},
                "tokens_out_path": {"type": "string", "description": "Optional workspace `.json` path to deterministically emit a brand-free W3C Design Tokens file (preserves existing user files unless overwrite_tokens=true)."},
                "overwrite_tokens": {"type": "boolean", "default": False, "description": "Set true only after user confirmation to overwrite an existing tokens_out_path file."},
            },
            "required": ["task_prompt"],
        },
    },
    {
        "name": "vo_v6_recall_entity",
        "description": "Query the active or scoped character's entity memory on CPU for palette, luminance, roughness, metallic and emissive properties, 3D scale and co-occurring objects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "phrase": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
                "include_neighbors": {"type": "boolean", "default": True},
                "scope": {"type": "string", "description": "Optional module scope name bound in vo_v6_conceive."},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "expected_rev": {"type": "string", "description": "Optional rev handle from vo_v6_conceive to detect mid-session setting changes."},
            },
            "required": ["phrase"],
        },
    },
    {
        "name": "vo_v6_decompose_archetype",
        "description": "ProMAX structural blueprint lookup: decompose a 3D scene element or hero asset into empirical vertical structural tiers (SAM2 anatomy), surface relief sub-parts, parent-attachment children, material contrast pairs, and target sub-mesh counts so procedural 3D models avoid monolithic single-box geometry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "phrase": {"type": "string", "description": "Objective name of the 3D structure, prop, weapon, vehicle, or character to decompose."},
                "scope": {"type": "string", "description": "Optional module scope name bound in vo_v6_conceive."},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "expected_rev": {"type": "string"},
            },
            "required": ["phrase"],
        },
    },
    {
        "name": "vo_v6_spatial_prior",
        "description": "Query empirical relative 3D placement distributions between two objects (subject and target). Returns distinct valid placement peaks and overlap/clipping avoidance diagnostics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "subject_phrase": {"type": "string"},
                "target_phrase": {"type": "string"},
                "rel_kind": {"type": "string", "enum": ["subject_relative", "parent_attachment"], "default": "subject_relative"},
                "scope": {"type": "string", "description": "Optional module scope name bound in vo_v6_conceive."},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "expected_rev": {"type": "string", "description": "Optional rev handle from vo_v6_conceive to detect mid-session setting changes."},
            },
            "required": ["subject_phrase", "target_phrase"],
        },
    },
    {
        "name": "vo_v6_layer_step_recall",
        "description": "Incremental retrieval between build stages or layers. Reads visible code or summary from a completed layer and returns non-duplicate entity and spatial cues tailored to the next layer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "completed_role": {"type": "string"},
                "next_role": {"type": "string"},
                "completed_layer_output": {"type": "string"},
                "already_injected_pids": {"type": "array", "items": {"type": "integer"}},
                "max_new_entities": {"type": "integer", "default": 4},
                "scope": {"type": "string", "description": "Optional module scope name bound in vo_v6_conceive."},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "expected_rev": {"type": "string", "description": "Optional rev handle from vo_v6_conceive to detect mid-session setting changes."},
            },
            "required": ["completed_role", "next_role", "completed_layer_output"],
        },
    },
    {
        "name": "vo_v6_assemble",
        "description": "Optional multi-module HTML assembler: only use when explicitly combining separate JS modules with an interface_schema from vo_v6_conceive(compact=false). When writing a single standalone HTML file, write the file directly instead of calling this tool.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "modality": {"type": "string", "enum": ["three", "canvas", "svg", "pixel"]},
                "task_prompt": {"type": "string"},
                "scene_params": {"type": "object", "additionalProperties": True},
                "interface_schema": {"type": "object", "additionalProperties": True},
                "modules": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                "out_html": {"type": "string"},
            },
            "required": ["modality", "task_prompt", "interface_schema", "modules", "out_html"],
        },
    },
    {
        "name": "vo_v6_reflect",
        "description": "Evaluate a rendered screenshot (`image_path`) against the active/scoped character's visual memory on CPU, and/or scan project source/shader files (`code_paths`) in OKLab space for off-palette color drift and cross-scope bleed. Returns non-coercive suggestions while keeping final choice with the user.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "image_path": {"type": "string", "description": "Optional path to a rendered single-view screenshot (provide image_path and/or code_paths)."},
                "task_prompt": {"type": "string"},
                "v6_blueprint": {"type": "object", "additionalProperties": True},
                "round_idx": {"type": "integer", "minimum": 1, "description": "Optional round hint. Each active memory-gate check consumes a round; a hint cannot rewind or extend the budget."},
                "max_rounds": {"type": "integer", "default": 3, "minimum": 1, "maximum": 6, "description": "Maximum closed-loop craft audit rounds (default 3; ProMAAAAAAX up to 5; No Mercy up to 6)."},
                "code_paths": {"type": "array", "items": {"type": "string"}, "description": "Optional file or directory paths to scan for universal color-token alignment (#hex, 0xhex, rgb/hsl, Color(), shader vec3)."},
                "scope": {"type": "string", "description": "Optional module scope name bound in vo_v6_conceive."},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "expected_rev": {"type": "string", "description": "Optional rev handle from vo_v6_conceive to detect mid-session setting changes."},
            },
            "required": ["task_prompt"],
        },
    },
]


def _read_app_html() -> str:
    env_p = os.environ.get("VISUALOCEAN_APP_HTML")
    p = Path(env_p) if env_p else DEFAULT_APP_HTML_PATH
    if p.exists():
        return p.read_text(encoding="utf-8")
    return "<!doctype html><html><body style='background:#060912;color:#e6edf3;font-family:sans-serif;padding:16px'>VisualOcean UI asset missing.</body></html>"


def _send_jsonrpc(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _collect_worker_override_env() -> dict[str, str]:
    """Read optional per-worker isolation overrides from environment variables."""
    keys = (
        "VISUALOCEAN_CREATOR_MODE",
        "VISUALOCEAN_CHARACTER",
        "VISUALOCEAN_STRENGTH",
        "VISUALOCEAN_HDR_MODE",
        "VISUALOCEAN_SCOPE",
        "VISUALOCEAN_SESSION_ROOT",
        "VISUALOCEAN_WORKSPACE_DIR",
        "VISUALOCEAN_LOCK_OVERRIDES",
    )
    out: dict[str, str] = {}
    for k in keys:
        v = os.environ.get(k, "").strip()
        if v:
            out[k] = v
    try:
        out["VISUALOCEAN_CLIENT_CWD"] = str(Path.cwd().resolve())
    except Exception:
        pass
    return out


def _resolve_relative_against_cwd(raw_path: Any, client_cwd: str | None) -> Any:
    if not client_cwd or not isinstance(raw_path, str) or not raw_path.strip():
        return raw_path
    p = Path(raw_path.strip()).expanduser()
    if p.is_absolute():
        return raw_path
    return str((Path(client_cwd) / p).resolve())


def _apply_worker_overrides_to_args(
    tool_name: str,
    args: dict[str, Any],
    ov: dict[str, str],
) -> dict[str, Any]:
    """Apply isolated per-worker mode/character/strength/scope overrides without mutating global settings."""
    if not ov:
        return dict(args)
    out = dict(args)
    lock_ov = str(ov.get("VISUALOCEAN_LOCK_OVERRIDES", "")).strip().lower() in ("1", "true", "yes")
    client_cwd = ov.get("VISUALOCEAN_CLIENT_CWD")

    # Resolve any relative file paths against the worker's actual working directory before daemon execution
    if client_cwd:
        for pk in ("image_path", "out_html", "tokens_out_path", "session_dir"):
            if pk in out and out.get(pk):
                out[pk] = _resolve_relative_against_cwd(out[pk], client_cwd)
        if isinstance(out.get("code_paths"), list):
            out["code_paths"] = [_resolve_relative_against_cwd(cp, client_cwd) for cp in out["code_paths"]]

    scoped_tools = {
        "vo_v6_conceive",
        "vo_v6_recall_entity",
        "vo_v6_decompose_archetype",
        "vo_v6_spatial_prior",
        "vo_v6_layer_step_recall",
        "vo_v6_reflect",
    }
    if tool_name in scoped_tools:
        if "VISUALOCEAN_SCOPE" in ov:
            base_sc = ov["VISUALOCEAN_SCOPE"].strip()
            raw_sc = str(out.get("scope") or "").strip()
            if not raw_sc or raw_sc == base_sc:
                out["scope"] = base_sc
            elif not raw_sc.startswith(f"{base_sc}__"):
                out["scope"] = f"{base_sc}__{raw_sc}"
        if "VISUALOCEAN_CHARACTER" in ov and (lock_ov or not out.get("character")):
            out["character"] = ov["VISUALOCEAN_CHARACTER"]
        if "VISUALOCEAN_STRENGTH" in ov and out.get("strength") != 0 and (lock_ov or out.get("strength") is None):
            try:
                out["strength"] = max(0, min(100, int(ov["VISUALOCEAN_STRENGTH"])))
            except ValueError:
                pass
    if tool_name == "vo_v6_conceive":
        if "VISUALOCEAN_CREATOR_MODE" in ov and (lock_ov or not out.get("creator_mode")):
            cm = _normalize_creator_mode(ov["VISUALOCEAN_CREATOR_MODE"])
            if cm != _NO_MERCY and _normalize_creator_mode(out.get("creator_mode")) != "off":
                out["creator_mode"] = cm
        if "VISUALOCEAN_HDR_MODE" in ov and (lock_ov or not out.get("hdr_mode")):
            out["hdr_mode"] = _normalize_hdr_mode(ov["VISUALOCEAN_HDR_MODE"])
        if "VISUALOCEAN_SESSION_ROOT" in ov and not out.get("session_dir"):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            ms = int((time.time() % 1.0) * 1000)
            out["session_dir"] = str((Path(ov["VISUALOCEAN_SESSION_ROOT"]).expanduser().resolve() / f"s_{stamp}_{ms:03d}"))
    return out


def _execute_service_tool(
    svc: VisualOceanV62Service,
    tool_name: str,
    args: dict[str, Any],
    ov: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute one MCP tool against `svc`, honoring isolated per-worker env overrides cleanly."""
    ov = ov or {}
    eff_args = _apply_worker_overrides_to_args(tool_name, args, ov)
    dispatch = {
        "vo_v6_open_console": lambda a: svc.open_console(**a),
        "vo_v6_app_control": lambda a: svc.app_control(**a),
        "vo_v6_list_characters": lambda a: svc.list_characters(),
        "vo_v6_conceive": lambda a: svc.conceive(**a),
        "vo_v6_recall_entity": lambda a: svc.recall_entity(**a),
        "vo_v6_decompose_archetype": lambda a: svc.decompose_archetype(**a),
        "vo_v6_spatial_prior": lambda a: svc.spatial_prior(**a),
        "vo_v6_layer_step_recall": lambda a: svc.layer_step_recall(**a),
        "vo_v6_assemble": lambda a: svc.assemble(**a),
        "vo_v6_reflect": lambda a: svc.reflect(**a),
    }
    if tool_name not in dispatch:
        raise ValueError(f"Unknown tool: {tool_name}")

    prev_ws = os.environ.get("VISUALOCEAN_WORKSPACE_DIR")
    prev_ov = getattr(svc, "_worker_overrides", {})
    merged_ws_parts: list[str] = []
    for raw_ws in (
        prev_ws,
        ov.get("VISUALOCEAN_WORKSPACE_DIR"),
        ov.get("VISUALOCEAN_SESSION_ROOT"),
        ov.get("VISUALOCEAN_CLIENT_CWD"),
    ):
        if raw_ws:
            for part in str(raw_ws).split(os.pathsep):
                if part.strip() and part.strip() not in merged_ws_parts:
                    merged_ws_parts.append(part.strip())
    try:
        svc._worker_overrides = dict(ov)
        if merged_ws_parts:
            os.environ["VISUALOCEAN_WORKSPACE_DIR"] = os.pathsep.join(merged_ws_parts)
        result = dispatch[tool_name](eff_args)
    finally:
        svc._worker_overrides = prev_ov
        if prev_ws is None:
            os.environ.pop("VISUALOCEAN_WORKSPACE_DIR", None)
        else:
            os.environ["VISUALOCEAN_WORKSPACE_DIR"] = prev_ws

    return result


def _proxy_call_daemon(daemon_url: str, token: str, tool_name: str, args: dict[str, Any], ov: dict[str, str]) -> dict[str, Any]:
    """Forward an MCP tool call to a shared local VisualOcean daemon over 127.0.0.1."""
    import urllib.error
    import urllib.request

    payload = json.dumps({"tool": tool_name, "arguments": args, "overrides": ov}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{daemon_url.rstrip('/')}/rpc",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-VisualOcean-Daemon-Token": token,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Shared daemon HTTP {exc.code}: {body}") from exc
    if not data.get("ok"):
        raise RuntimeError(str(data.get("error") or "Shared daemon RPC failed"))
    return data["result"]


def run_shared_daemon(
    *,
    host: str = "127.0.0.1",
    port: int = 18790,
    token: str,
    warm_character: str | None = None,
    device: str = "cpu",
) -> int:
    """Serve ONE warm in-memory VisualOcean V6.4/V6.2 service over localhost HTTP for concurrent CLI workers."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Shared daemon must bind strictly to localhost (127.0.0.1)")
    svc = VisualOceanV62Service(device=device)
    if warm_character and not svc._is_globally_silenced(svc._current_settings()):
        _log(f"Pre-warming shared daemon with {warm_character} ...")
        svc._get_engine(warm_character)
        if svc._has_v64_seven_eye(warm_character):
            svc._get_v64_engine(warm_character)
        svc._encode_text_cached("warm visual ocean")
        _log(f"Shared daemon warm-up complete for {warm_character}")

    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:  # quiet stdio
            _log(f"[daemon] {fmt % a}")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "warmed": sorted(svc._engines.keys()),
                    "warmed_v64": sorted(svc._v64_engines.keys()),
                })
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/rpc":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            if self.headers.get("X-VisualOcean-Daemon-Token", "") != token:
                self._send_json(403, {"ok": False, "error": "invalid daemon token"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                tname = str(body.get("tool") or "")
                targs = body.get("arguments") or {}
                tov = body.get("overrides") or {}
                with lock:
                    res = _execute_service_tool(svc, tname, targs, tov)
                self._send_json(200, {"ok": True, "result": res})
            except Exception as exc:
                _log(traceback.format_exc())
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    print(json.dumps({"daemon_ready": True, "url": f"http://{host}:{srv.server_port}", "warmed_v64": sorted(svc._v64_engines.keys())}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def run_stdio_server(device: str = "cpu") -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    daemon_url = os.environ.get("VISUALOCEAN_DAEMON_URL", "").strip()
    daemon_token = os.environ.get("VISUALOCEAN_DAEMON_TOKEN", "").strip()
    worker_ov = _collect_worker_override_env()
    svc: VisualOceanV62Service | None = None
    if daemon_url:
        _log(f"V6.4/V6.2 MCP stdio proxy ready -> {daemon_url} (overrides={sorted(worker_ov.keys())})")
    else:
        svc = VisualOceanV62Service(device=device)
        _log(f"V6.4/V6.2 MCP & MCP-App server ready on device={device} ({len(TOOL_SCHEMAS)} tools, ui={APP_URI})")

    hide_app_tools = os.environ.get("VISUALOCEAN_HIDE_APP_TOOLS", "").strip().lower() in ("1", "true", "yes")
    _APP_UI_TOOL_NAMES = {"vo_v6_app_control", "vo_v6_open_console"}
    exposed_tools = [t for t in TOOL_SCHEMAS if (not hide_app_tools or t["name"] not in _APP_UI_TOOL_NAMES)]

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "initialize":
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {
                                "tools": {},
                                "resources": {},
                            },
                            "serverInfo": {"name": "visualocean-v62-mcp", "version": SERVER_VERSION},
                        },
                    }
                )
            elif method == "notifications/initialized":
                continue
            elif method == "ping":
                _send_jsonrpc({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _send_jsonrpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": exposed_tools}})
            elif method == "resources/list":
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "resources": [
                                {
                                    "uri": APP_URI,
                                    "name": f"VisualOcean V{SERVER_VERSION} Console",
                                    "description": "Live graph, service toggle, character and creator mode selectors, and interference rheostat",
                                    "mimeType": "text/html;profile=mcp-app",
                                    "_meta": {"ui": {"prefersBorder": False}},
                                }
                            ]
                        },
                    }
                )
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                if uri != APP_URI:
                    raise ValueError(f"Unknown resource URI: {uri}")
                html_text = _read_app_html()
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "contents": [
                                {
                                    "uri": APP_URI,
                                    "mimeType": "text/html;profile=mcp-app",
                                    "text": html_text,
                                    "_meta": {"ui": {"prefersBorder": False}},
                                }
                            ]
                        },
                    }
                )
            elif method == "tools/call":
                name = params.get("name", "")
                args = params.get("arguments") or {}
                if hide_app_tools and name in _APP_UI_TOOL_NAMES:
                    raise PermissionError(
                        f"Tool '{name}' is restricted to human UI controls and cannot be invoked by AI models."
                    )
                if daemon_url:
                    out = _proxy_call_daemon(daemon_url, daemon_token, name, args, worker_ov)
                else:
                    assert svc is not None
                    out = _execute_service_tool(svc, name, args, worker_ov)
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                            "structuredContent": out,
                        },
                    }
                )
            else:
                if req_id is not None:
                    _send_jsonrpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        }
                    )
        except Exception as exc:
            _log(traceback.format_exc())
            if req_id is not None:
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
                    }
                )
    return 0


def _cli_main(argv: list[str] | None = None) -> int:
    """When invoked with no CLI flags, runs stdio MCP server; with control flags, switches shared settings or serves daemon."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return run_stdio_server(device="cpu")

    import argparse
    import secrets

    ap = argparse.ArgumentParser(description="VisualOcean V6.4/V6.2 MCP Server, Shared Daemon & Runtime Control")
    ap.add_argument("--status", action="store_true", help="Print current shared runtime settings and installed characters")
    ap.add_argument("--set-mode", choices=["off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy", "auto"], default=None, help="Set V6.4 creator_mode (and toggle enabled accordingly)")
    ap.add_argument("--character", default=None, help="Set active character bundle (e.g. B1_27yr_V6.4)")
    ap.add_argument("--strength", type=int, default=None, help="Set interference_strength (0..100)")
    ap.add_argument("--hdr-mode", choices=["auto", "on", "off"], default=None, help="Set hdr_mode")
    ap.add_argument("--serve-daemon", action="store_true", help="Run ONE warm shared localhost HTTP daemon for concurrent CLI workers")
    ap.add_argument("--port", type=int, default=18790, help="Port for --serve-daemon (localhost only)")
    ap.add_argument("--daemon-token", default=None, help="Bearer token for --serve-daemon")
    ap.add_argument("--warm-character", default=None, help="Pre-warm this character bundle before accepting RPCs")
    parsed = ap.parse_args(args)

    if parsed.serve_daemon:
        tok = parsed.daemon_token or secrets.token_hex(16)
        return run_shared_daemon(host="127.0.0.1", port=parsed.port, token=tok, warm_character=parsed.warm_character)

    patch: dict[str, Any] = {}
    if parsed.set_mode is not None:
        patch["creator_mode"] = parsed.set_mode
        patch["enabled"] = (parsed.set_mode != "off")
        if parsed.set_mode in ("promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy") and parsed.strength is None:
            patch["interference_strength"] = PROMAX_DEFAULT_STRENGTH
    if parsed.character is not None:
        patch["active_character"] = parsed.character
    if parsed.strength is not None:
        patch["interference_strength"] = parsed.strength
    if parsed.hdr_mode is not None:
        patch["hdr_mode"] = parsed.hdr_mode

    if patch:
        st = save_shared_settings(patch)
        append_live_event({
            "kind": "cli_settings_updated",
            "character": st["active_character"],
            "strength": st["interference_strength"],
            "creator_mode": st["creator_mode"],
            "summary": f"命令行切换配置：enabled={st['enabled']} · mode={st['creator_mode']} · character={st['active_character']} · strength={st['interference_strength']}%",
        })
    else:
        st = load_shared_settings()

    print(json.dumps({"settings": st, "settings_path": str(SETTINGS_PATH)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
