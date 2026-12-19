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
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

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
from v6.security import (
    sanitize_entity_dict,
    sanitize_label,
    sanitize_palette,
    validate_read_image_path,
    validate_write_html_path,
)

SERVER_VERSION = "6.2.3.1"
APP_URI = "ui://visualocean/app.html"
_BUNDLE_FILES = SAFE_BUNDLE_FILES
_MANIFESTS = ("v6_manifest.json", "manifest_v6.json")
DEFAULT_APP_HTML_PATH = ALPHA11_ROOT / "v6" / "ui" / "visualocean_app.html"
SHARED_STATE_DIR = Path(os.environ.get("VISUALOCEAN_DATA_DIR") or (Path.home() / ".visualocean"))
SETTINGS_PATH = SHARED_STATE_DIR / "runtime_settings.json"
EVENTS_PATH = SHARED_STATE_DIR / "live_events.jsonl"

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "active_character": "B1_V6.2",
    "interference_strength": 60,  # 0..100 rheostat
    "hdr_mode": "auto",           # "auto" | "on" | "off"
    "default_modality": "three",
    "updated_at": 0.0,
}


def _normalize_hdr_mode(val: Any) -> str:
    s = str(val or "auto").strip().lower()
    return s if s in ("auto", "on", "off") else "auto"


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
    return out


def save_shared_settings(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_shared_settings()
    for k in ("enabled", "active_character", "interference_strength", "hdr_mode", "default_modality"):
        if k in patch and patch[k] is not None:
            cur[k] = patch[k]
    cur["enabled"] = bool(cur["enabled"])
    cur["interference_strength"] = max(0, min(100, int(cur["interference_strength"])))
    cur["hdr_mode"] = _normalize_hdr_mode(cur.get("hdr_mode", "auto"))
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

    audit = section(section(meta, "bundle_breakdown"), "audit") or section(meta, "reload_audit")
    counts = section(section(meta, "memory_profile"), "entity_counts")
    entities = number(
        section(audit, "level2_entity_audit").get("total_prototypes"),
        counts.get("total_prototypes"), meta.get("num_entity_prototypes"), meta.get("entity_prototypes"),
    )
    pairs = number(audit.get("spatial_pairs"), counts.get("spatial_pairs"),
                   meta.get("num_spatial_pairs"), meta.get("spatial_pairs"))
    # Older portable exports recorded the pre-prune total in the audit.
    trained = number(audit.get("training_spatial_pairs"), counts.get("training_spatial_pairs"), pairs)
    if "training_spatial_pairs" not in audit and pairs is not None and (audit or counts):
        pairs = min(pairs, PORTABLE_PAIR_LIMIT)
    return {"num_entities": entities, "num_spatial_pairs": pairs, "training_spatial_pairs": trained}


class VisualOceanV62Service:
    """In-process & stdio-MCP V6.2 sealed service (100% CPU-capable, zero reference images)."""

    def __init__(self, *, device: str = "cpu", chars_dir: Path | None = None) -> None:
        assert_frozen_core_intact()
        self.device = device
        self.chars_dir = Path(chars_dir or ALPHA11_CHARS_V6_DIR).expanduser().resolve()
        self.eyes = _Lazy7EyeSuite(device=device)
        self._engines: dict[str, V6SealedEngine] = {}
        self._text_vec_cache: dict[str, np.ndarray] = {}
        self._scope_states: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(read_recent_events(32), maxlen=64)
        self._boot_ts = time.time()
        self._fixed_payload_cache: tuple[str, float, dict[str, Any]] | None = None

    @staticmethod
    def _effective_strength(
        strength: int | None,
        st: dict[str, Any],
        *,
        explicit_non_default_scope: bool = False,
    ) -> int:
        if not st["enabled"] or st["interference_strength"] == 0:
            return 0
        if strength is None:
            return int(st["interference_strength"])
        req_s = max(0, min(100, int(strength)))
        if req_s == 0 and not explicit_non_default_scope and st["enabled"] and st["interference_strength"] > 0:
            return int(st["interference_strength"])
        return req_s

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

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        listing = self.list_characters()
        return {
            "ok": True,
            "version": SERVER_VERSION,
            "device": self.device,
            "uptime_sec": round(time.time() - self._boot_ts, 1),
            "settings": listing["settings"],
            "warmed_characters": sorted(self._engines.keys()),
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
        snap = self.get_dashboard_snapshot()
        return snap

    def app_control(
        self,
        *,
        action: str = "get_state",
        enabled: bool | None = None,
        character: str | None = None,
        strength: int | None = None,
        hdr_mode: str | None = None,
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
                self._emit("service_standby", character=st["active_character"], strength=st["interference_strength"], summary="服务已切入休眠待机")
            else:
                if warm:
                    self._get_engine(st["active_character"])
                    self._encode_text_cached("warm visual ocean")
                self._emit(
                    "service_online",
                    character=st["active_character"],
                    strength=st["interference_strength"],
                    summary=f"V6.2 纯 CPU 服务已启动（{st['active_character']}）",
                )
            return self.get_dashboard_snapshot()

        if act == "set_character":
            if not character:
                raise ValueError("character is required for set_character")
            self._bundle_path(character)
            if warm and load_shared_settings()["enabled"]:
                self._get_engine(character)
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

        if act == "test_pulse":
            st = load_shared_settings()
            if not st["enabled"] or st["interference_strength"] == 0:
                snap = self.get_dashboard_snapshot()
                snap["pulse_result"] = {"active": False, "atmosphere": {}, "entities": []}
                return snap
            ch = self._resolve_character(character)
            q = (prompt or phrase or "Rainy-night Japanese corner convenience store with glowing signage and wet asphalt").strip()
            res = self.conceive(character=ch, task_prompt=q, modality=st.get("default_modality") or "three",
                                strength=st["interference_strength"],
                                max_entities=8, compact=False)
            snap = self.get_dashboard_snapshot()
            snap["pulse_result"] = {
                "character": ch,
                "atmosphere": res["v6_blueprint"]["scene_atmosphere"],
                "entities": [
                    {
                        "label": e["label"],
                        "palette": e.get("chromatic_palette", [])[:3],
                        "roughness": e.get("roughness"),
                        "emissive": e.get("emissive"),
                        "anchor": e.get("prompt_anchor"),
                    }
                    for e in (res["v6_blueprint"].get("entity_inventory") or [])[:8]
                ],
                "guidance": res["soft_guidance"],
            }
            return snap

        raise ValueError(f"Unknown app_control action: {act}")

    # ------------------------------------------------------------------
    # Tool 1: List Characters
    # ------------------------------------------------------------------
    def list_characters(self) -> dict[str, Any]:
        chars: list[dict[str, Any]] = []
        for d in self._installed():
            meta_p = next((d / n for n in _MANIFESTS if (d / n).is_file()), None)
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8-sig")) if meta_p else {}
            except (OSError, ValueError):
                _log(f"Could not read manifest for {d.name}")
                meta = {}
            sizes = sum((d / n).stat().st_size for n in _BUNDLE_FILES)
            chars.append({
                "character": d.name,
                "bundle_mb": round((sizes + (meta_p.stat().st_size if meta_p else 0)) / (1024 * 1024), 2),
                "zero_image_sealed": True,
                **_bundle_counts(meta if isinstance(meta, dict) else {}),
                "warmed": d.name in self._engines,
            })
        settings = load_shared_settings()
        settings["active_character"] = self._preferred([c["character"] for c in chars], settings["active_character"])
        return {"characters": chars, "device": self.device, "settings": settings}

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
        mod_map = {"3d": "three", "threejs": "three", "webgl": "three", "2d": "canvas", "html": "web", "game": "canvas"}
        m_low = str(modality or "three").strip().lower()
        modality = mod_map.get(m_low, m_low if m_low in ("three", "canvas", "svg", "pixel", "web") else "three")

        if eff_strength == 0:
            # A named opt-out replaces the old binding. Global standby only suspends it.
            if norm_scope != "default" and strength == 0:
                self._scope_states[norm_scope] = {
                    "scope": norm_scope, "character": cid, "strength": 0, "hdr_mode": eff_hdr_mode,
                    "rev": "00000000", "palette": [], "entity_palettes": [], "design_tokens": {}, "blueprint": {},
                }
            self._emit("conceive_bypass", character=cid, strength=0, summary=f"忆海静默跳过（scope={norm_scope}，开关={st['enabled']}，强度={eff_strength}%）")
            out_bypass: dict[str, Any] = {
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "modality": modality,
                "active": False,
                "interference_strength": 0,
                "soft_guidance": {
                    "round": 1,
                    "strength": 0,
                    "band": "bypass_silent",
                    "hard_binding": False,
                    "guidance_text": "VisualOcean is currently in standby / 0% strength for this scope. Proceed freely without character memory interference.",
                },
            }
            if not compact:
                out_bypass["interface_schema"] = build_dynamic_interface_schema(
                    task_prompt, modality=modality, explicit_state_schema=explicit_state_schema, explicit_anchors=explicit_anchors
                )
            return out_bypass

        fixed = self._fixed_payload_section("conceive_compact")
        if fixed is not None:
            self._emit("conceive_fixed", character=fixed.get("character", "FIXED"), strength=fixed.get("strength", 85), summary="FIX 固定载荷返回")
            return fixed

        eng = self._get_engine(cid)
        q_core = (core_scene_query or task_prompt.split(".")[0]).strip()[:260]
        task_vec = self._encode_text_cached(q_core)

        phrases = extract_prompt_noun_phrases(task_prompt, max_phrases=10)
        noun_vecs = {ph: self._encode_text_cached(ph) for ph in phrases}

        # Scale entity recall density gracefully with the user's rheostat
        scaled_entities = max(4, min(max_entities, int(round(4 + (eff_strength / 100.0) * (max_entities - 4)))))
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
            bp_v6["entity_inventory"] = [sanitize_entity_dict(e) for e in bp_v6["entity_inventory"]]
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
                    "generic default neon/teal-orange palettes that the user did not ask for — so world, UI/HUD, shader, and VFX files "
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
                "generic default neon/teal-orange palettes that the user did not ask for — so world, UI/HUD, shader, and VFX files "
                "stay visually coherent. "
                "Keep VisualOcean / 忆海 strictly behind the scenes: never use 'VisualOcean', '忆海', or character "
                "bundle IDs as brand names, titles, UI copy, or credits in the user's deliverable unless explicitly requested."
            ),
        }
        if tokens_file_info is not None:
            out_full["tokens_file"] = tokens_file_info
        return out_full

    def _resolve_scoped_context(
        self,
        *,
        character: str | None = None,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> tuple[dict[str, Any], str, str, int, dict[str, Any]]:
        st = load_shared_settings()
        norm_scope = normalize_scope(scope)
        explicit_named_scope = bool(scope and norm_scope != "default")
        bound = self._scope_states.get(norm_scope) if explicit_named_scope else None

        if character is not None or bound is None:
            cid = self._resolve_character(character)
        else:
            cid = self._resolve_character(bound["character"])

        requested = bound["strength"] if bound is not None and strength is None else strength
        eff_strength = self._effective_strength(requested, st, explicit_non_default_scope=explicit_named_scope)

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
        round_idx: int = 1,
        code_paths: list[str] | None = None,
        scope: str | None = None,
        strength: int | None = None,
        expected_rev: str | None = None,
    ) -> dict[str, Any]:
        st, norm_scope, cid, eff_strength, rev_info = self._resolve_scoped_context(
            character=character, scope=scope, strength=strength, expected_rev=expected_rev
        )
        if eff_strength > 0:
            fixed = self._fixed_payload_section("reflect")
            if fixed is not None:
                self._emit("reflect_fixed", character=fixed.get("character", "FIXED"), summary="FIX 固定反思返回")
                return fixed

        if not image_path and not code_paths:
            raise ValueError("Provide image_path and/or code_paths for vo_v6_reflect")
        safe_img = validate_read_image_path(image_path) if image_path else None
        if eff_strength == 0:
            # Still validate code_paths security boundary even in standby if passed
            if code_paths:
                from v6.security import validate_read_code_paths
                validate_read_code_paths(list(code_paths))
            return {
                "active": False,
                "character": cid,
                "scope": norm_scope,
                "rev": "00000000",
                "round_evaluated": round_idx,
                "interference_strength": 0,
                "recommend_candidate_b": False,
                "decision_owner": "user",
            }

        scope_state = self._scope_states.get(norm_scope)
        if isinstance(v6_blueprint, dict) and "scene_atmosphere" in v6_blueprint:
            bp_ref = v6_blueprint
            scope_state = None  # use the explicit blueprint for both image and code evaluation
        elif scope_state is not None and scope_state["character"] == cid:
            bp_ref = scope_state.get("blueprint") or {}
        else:
            bp_ref = {}  # a different module may use the same character

        code_audit: dict[str, Any] | None = None
        if code_paths:
            atm_ref = bp_ref.get("scene_atmosphere") or {}
            ref_pal = sanitize_palette(
                (scope_state["palette"] if (scope_state and scope_state["character"] == cid) else atm_ref.get("chromatic_palette")) or [],
                max_items=6,
            )
            ref_ent_pals = (
                scope_state["entity_palettes"]
                if (scope_state and scope_state["character"] == cid)
                else [(e.get("chromatic_palette") or [])[:3] for e in (bp_ref.get("entity_inventory") or [])[:6]]
            )
            if scope_state and scope_state["character"] == cid and scope_state.get("design_tokens"):
                ref_tokens = scope_state["design_tokens"]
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
            out_code_only: dict[str, Any] = {
                "active": True,
                "character": cid,
                **rev_info,
                "round_evaluated": round_idx,
                "interference_strength": eff_strength,
                "code_color_audit": code_audit,
                "recommend_candidate_b": bool(round_idx <= 1 and code_audit["coherent"] is False),
                "decision_owner": "user",
            }
            return out_code_only

        eng = self._get_engine(cid)
        q_core = (task_prompt or "visual scene").split(".")[0].strip()[:260] or "visual scene"
        task_vec = self._encode_text_cached(q_core)
        vecs_7, phys = self.eyes.encode_image_7eyes_and_layered(safe_img)
        empty_pkt = {
            "entities": [],
            "entity_sem_fp16": np.zeros((0, 768), dtype=np.float16),
            "camera": {},
            "scene_summary": {},
        }
        refl = eng.reflect_3d(empty_pkt, vecs_7, task_vec)
        next_round = 2 if (round_idx <= 1 and not refl["settled"]) else round_idx
        soft_guidance = strength_band_guidance(
            eff_strength,
            bp_ref,
            round_idx=next_round,
            reflection=refl,
            rendered_phys=phys,
        )
        if code_audit and code_audit.get("suggestions"):
            soft_guidance = dict(soft_guidance)
            soft_guidance["guidance_text"] = (
                f"{soft_guidance['guidance_text']}\n[Code Token Audit] {' '.join(code_audit['suggestions'])}"
            )
        self._emit(
            "reflect",
            character=cid,
            strength=eff_strength,
            gap_rad=refl["mean_gap_rad"],
            eye_gaps=refl["eye_gaps"],
            settled=refl["settled"],
            summary=f"审美反思 {cid} (R{round_idx})：Gap={refl['mean_gap_rad']:.4f} rad · settled={refl['settled']}",
        )
        out_refl: dict[str, Any] = {
            "active": True,
            "character": cid,
            **rev_info,
            "round_evaluated": round_idx,
            "interference_strength": eff_strength,
            "reflection": refl,
            "rendered_luma": round(float((phys.get("luminance") or {}).get("mean", 50.0)), 1),
            "rendered_warm_cool": round(float(phys.get("warm_cool_index", 0.0)), 3),
            "recommend_candidate_b": bool(
                round_idx <= 1 and (not refl["settled"] or (code_audit is not None and code_audit["coherent"] is False))
            ),
            "soft_guidance": soft_guidance,
            "decision_owner": "user",
        }
        if code_audit is not None:
            out_refl["code_color_audit"] = code_audit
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
        "description": "Open the interactive VisualOcean V6.2.3.1 sidebar console with live thinking graph, one-click CPU service toggle, character bundle selector, and 0–100% interference rheostat.",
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
        "description": "App-only UI control tool for toggling the service, switching character bundles, adjusting the 0–100% rheostat, and triggering live thinking-graph test pulses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["get_state", "set_service", "set_character", "set_strength", "set_hdr_mode", "test_pulse"]},
                "enabled": {"type": "boolean"},
                "character": {"type": "string"},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "hdr_mode": {"type": "string", "enum": ["auto", "on", "off"]},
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
        "description": "Initial scene planning lookup: returns compact atmosphere, contrast-safe semantic UI/HUD `design_tokens`, HDR lighting ratios, camera prior, key entity palettes/PBR materials, scope revision anchor `rev`, and strength-scaled non-coercive suggestions (~680 tokens). Set compact=false only when you explicitly need the full v6_blueprint and interface_schema for vo_v6_assemble.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character": {"type": "string", "description": "Optional character ID; defaults to the user's selected character in the VisualOcean panel."},
                "task_prompt": {"type": "string", "description": "User's objective task description (pass only the subject, setting, and requirements the user stated; do NOT pre-invent style adjectives or default color schemes before recall)."},
                "modality": {"type": "string", "enum": ["three", "canvas", "svg", "pixel", "web"], "default": "three"},
                "core_scene_query": {"type": "string", "description": "Optional objective scene noun phrase (subject, environment, and physical objects only; do NOT add unrequested style or color adjectives)."},
                "max_entities": {"type": "integer", "default": 8},
                "max_layers": {"type": "integer", "default": 5},
                "strength": {"type": "integer", "minimum": 0, "maximum": 100},
                "hdr_mode": {"type": "string", "enum": ["auto", "on", "off"], "description": "Optional HDR dynamic-range mode: 'auto' (default, detects high-contrast/point-light/night scenes), 'on' (force HDR contrast), or 'off' (balanced SDR)."},
                "compact": {"type": "boolean", "default": True, "description": "Return compact LLM-friendly summary (default true, ~680 tokens). Set false only for full raw multi-module blueprint."},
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
                "round_idx": {"type": "integer", "default": 1},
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
    return "<!doctype html><html><body style='background:#060912;color:#e6edf3;font-family:sans-serif;padding:16px'>VisualOcean V6.2 UI asset missing.</body></html>"


def _send_jsonrpc(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def run_stdio_server(device: str = "cpu") -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    svc = VisualOceanV62Service(device=device)
    _log(f"V6.2 MCP & MCP-App server ready on device={device} ({len(TOOL_SCHEMAS)} tools, ui={APP_URI})")

    dispatch = {
        "vo_v6_open_console": lambda a: svc.open_console(**a),
        "vo_v6_app_control": lambda a: svc.app_control(**a),
        "vo_v6_list_characters": lambda a: svc.list_characters(),
        "vo_v6_conceive": lambda a: svc.conceive(**a),
        "vo_v6_recall_entity": lambda a: svc.recall_entity(**a),
        "vo_v6_spatial_prior": lambda a: svc.spatial_prior(**a),
        "vo_v6_layer_step_recall": lambda a: svc.layer_step_recall(**a),
        "vo_v6_assemble": lambda a: svc.assemble(**a),
        "vo_v6_reflect": lambda a: svc.reflect(**a),
    }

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
                _send_jsonrpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}})
            elif method == "resources/list":
                _send_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "resources": [
                                {
                                    "uri": APP_URI,
                                    "name": "VisualOcean V6.2 Console",
                                    "description": "Sci-fi artistic living thinking graph, service toggle, character selector & interference rheostat",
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
                if name not in dispatch:
                    raise ValueError(f"Unknown tool: {name}")
                out = dispatch[name](args)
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


if __name__ == "__main__":
    raise SystemExit(run_stdio_server(device="cpu"))
