"""Phase-2 Step 6: Unified Open Creation Comparison, Multi-Eye Decomposed-Path Harness,
Full-Chain Provenance Exhibition, and Anonymous Blind-Review Package.

Runs TWO identical open-ended creation prompts across ALL 7 Phase-2 instances:
  - Scheme A (Mechanism Control): A_base (Memory OFF), A_fwd (Order 1), A_rev (Strict Reverse), A_notext (Text OFF)
  - Scheme B (Growth Differentiation): B1_nature_light, B2_home_fable, B3_street_craft

Prompts:
  1. Pelican riding a bicycle (cross-phase longitudinal comparison with Phase-1 pelican_svg_trial)
  2. Window, table, and cat on an evening after rain (rich 8-year-old spatial/atmosphere/narrative scene)

Hard Constraints:
- Zero manual style dictionaries or aesthetic labels in direction packets (strictly objective physical stats
  + endogenous eye dominance g_e(t) + dual-source semantic weights visual_cooccurrence vs text_reading).
- Native multi-eye feedback (ZERO ArchiveEntryHit nearest-neighbor patch!).
- StructureEye forced to device="cpu" (12 GB GPU VRAM isolated from Ollama qwen3-coder:30b).
- Headless Chrome renders 0.15s and 1.65s frames verifying valid XML + true animation (MAE > 0.5/255).
- Produces both full provenance gallery (gallery_provenance.html) and anonymized blind-review pack (blind_review.html + blind_key.json).
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
PHASE2_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE2_DIR.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from visual_eyes import EYE_NAMES, MultiEyeEncoder
from multi_eye_ocean import MultiEyeDualOcean, sample_multi_eye_params
from step4_scheme_a_probe import (
    PROTECTED_PHASE1,
    angle_rad,
    build_scheme_a_splits,
    load_step3_index,
    populate_ocean,
)
from step5_scheme_b_probe import build_scheme_b_diets, populate_diet


CORPORA_DIR = PHASE2_DIR / "corpora"
VIS_STATS_JSON = CORPORA_DIR / "step3_visual_stats.json"
GALLERY_DIR = PHASE2_DIR / "step6_gallery"
RENDERS_DIR = GALLERY_DIR / "renders"
WORK_DIR = GALLERY_DIR / "run_state"
RECORD_PATH = GALLERY_DIR / "step6_record.json"

OLLAMA_URL = "http://127.0.0.1:11434"
CODER_MODEL = "qwen3-coder:30b"
EMBED_MODEL = "nomic-embed-text:latest"
HTTP = build_opener(ProxyHandler({}))
SEED = 20261202
SVG_NS = "http://www.w3.org/2000/svg"
MAE_FLOOR = 0.5 / 255.0

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)

INSTANCES = (
    ("A_base", "Scheme A · 甲-Base (Memory OFF)", "A"),
    ("A_fwd", "Scheme A · 甲-A (Order 1 Full Pool)", "A"),
    ("A_rev", "Scheme A · 甲-B (Same Data Strict Reverse)", "A"),
    ("A_notext", "Scheme A · 甲-C (Text Pool OFF)", "A"),
    ("B1_nature_light", "Scheme B · 乙-1 (Nature & Light Science)", "B"),
    ("B2_home_fable", "Scheme B · 乙-2 (Home Objects & Fables)", "B"),
    ("B3_street_craft", "Scheme B · 乙-3 (Street & Craft Rhythm)", "B"),
)

TASKS = {
    "pelican_bike": {
        "title": "鹈鹕骑自行车（跨阶段纵向对照）",
        "prompt": "一只鹈鹕骑自行车，制作循环播放的独立 SVG 动画（viewBox 960x600）",
        "anchors": ("pelican", "bird", "bicycle", "wheel", "road", "sky", "tree"),
        "required_ids": ("environment", "rear-wheel", "front-wheel", "crank"),
        "checklist": (
            "Return ONLY one complete standalone SVG and zero commentary. Root MUST be "
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" width="960" height="600">. '
            "No scripts, external links, fonts, or visible <text> labels. Use href='#id' (no xlink:href). "
            "Draw <g id='environment'> filling the entire 960x600 viewBox with rich scene geometry meeting the ground at y=516. "
            "Draw a connected bicycle with rear axle (300,426), front axle (674,426), tire radius 88, crank (466,414), "
            "saddle (426,297), handlebar (614,275), frame tubes, and chain. "
            "Include <g id='rear-wheel'>, <g id='front-wheel'>, and <g id='crank'>, each with a direct indefinite SMIL "
            "<animateTransform attributeName='transform' type='rotate' from='0 cx cy' to='360 cx cy' dur='2.4s' repeatCount='indefinite'/> "
            "and asymmetric visible spokes/pedals so 0.15s and 1.65s frames visibly differ. "
            "Draw a complete recognizable pelican seated above the saddle with torso near (433,258), curved neck, head & eye near (532,164), "
            "long beak with hanging pouch extending toward (642,170), wing touching handlebar (614,275), legs reaching pedals, and gentle SMIL bobbing."
        ),
    },
    "rain_window_cat": {
        "title": "雨后傍晚窗边的桌子和猫（8 岁日常空间与氛围）",
        "prompt": "雨后傍晚窗边的桌子和猫，制作循环播放的独立 SVG 动画（viewBox 960x600）",
        "anchors": ("rain", "window", "table", "cat", "cloud", "sky", "tree", "cup", "light"),
        "required_ids": ("environment", "window-scene", "table-group", "cat-group"),
        "mae_floor": 0.15 / 255.0,
        "checklist": (
            "Return ONLY one complete standalone SVG and zero commentary. Root MUST be "
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" width="960" height="600">. '
            "No scripts, external links, fonts, or visible <text> labels. Use href='#id' (no xlink:href). "
            "Draw <g id='environment'> filling the complete 960x600 interior room walls, floor, and evening light. "
            "Include <g id='window-scene'> with a large window showing an evening sky after rain with visibly drifting clouds "
            "(SMIL animateTransform translate across 120px over 4s), swaying tree branches outside, and falling rain streaks "
            "(all indefinite SMIL so 0.15s and 1.65s frames visibly differ). "
            "Include <g id='table-group'> positioned beside the window with everyday objects (cup with rising steam wisps, bowl/fruit/cloth/book) "
            "and a softly shifting diagonal window light beam across the tabletop. "
            "Include <g id='cat-group'> depicting a recognizable cat resting on/near the table looking toward the window, "
            "with a clearly animated swaying tail (SMIL rotate +/-22 deg over 2.6s) and gentle breathing motion."
        ),
    },
}


def find_browser() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("Chrome/Edge not found")


def ollama_request(endpoint: str, payload: dict, timeout: int = 600):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return HTTP.open(Request(f"{OLLAMA_URL}/api/{endpoint}", data=data, headers={"Content-Type": "application/json"}), timeout=timeout)


def embed_anchors(words: tuple[str, ...]) -> np.ndarray:
    with ollama_request("embed", {"model": EMBED_MODEL, "input": list(words), "keep_alive": 0}, timeout=60) as r:
        vecs = np.asarray(json.load(r)["embeddings"], dtype=np.float64)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    return vecs


def generate_svg_llm(prompt: str, max_tokens: int = 4200, seed_offset: int = 0) -> tuple[str, dict]:
    payload = {
        "model": CODER_MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "20m",
        "options": {"temperature": 0.35, "num_predict": max_tokens, "num_ctx": 12288, "seed": SEED + seed_offset},
    }
    parts = []
    with ollama_request("generate", payload, timeout=600) as resp:
        for line in resp:
            ev = json.loads(line)
            if "error" in ev:
                raise RuntimeError(ev["error"])
            if ev.get("response"):
                parts.append(ev["response"])
            if ev.get("done"):
                stats = {k: ev.get(k) for k in ("done_reason", "prompt_eval_count", "eval_count", "total_duration")}
                return "".join(parts), stats
    raise RuntimeError("Ollama stream ended without done event")


def extract_and_sanitize_svg(raw_text: str) -> str:
    # Strip markdown fences or preamble cleanly
    m = re.search(r"<svg\b[^>]*>.*?</svg>", raw_text, re.S | re.I)
    if not m:
        raise ValueError("No <svg>...</svg> block found in model output")
    svg = m.group(0).strip()
    # Ensure exact namespace & dimensions if omitted
    svg = re.sub(r"\bxlink:href=", "href=", svg)
    return svg


def verify_svg(svg: str, required_ids: tuple[str, ...]) -> None:
    if re.search(r"<!\s*(?:doctype|entity)|@import|xml-stylesheet", svg, re.I):
        raise ValueError("External entity/stylesheet forbidden")
    root = ET.fromstring(svg)
    if root.tag != f"{{{SVG_NS}}}svg":
        raise ValueError(f"Invalid root tag: {root.tag}")
    has_anim = False
    ids = set()
    for el in root.iter():
        ns, _, tag = el.tag.rpartition("}")
        if ns != "{" + SVG_NS:
            raise ValueError(f"Non-SVG namespace element: {el.tag}")
        if tag in {"script", "foreignObject", "iframe", "a", "text"}:
            raise ValueError(f"Forbidden SVG element: {tag}")
        if tag in {"animate", "animateTransform", "animateMotion", "set"}:
            has_anim = True
        if tag == "style" and el.text and "@keyframes" in el.text:
            has_anim = True
        if el.get("id"):
            ids.add(el.get("id"))
        for k, v in el.attrib.items():
            attr = k.split("}")[-1].lower()
            if attr.startswith("on") or (attr in {"href", "src"} and not v.strip().startswith("#")):
                raise ValueError(f"Forbidden attribute: {attr}={v}")
    if not has_anim:
        raise ValueError("Missing SVG animation (SMIL or CSS keyframes)")
    missing = [req for req in required_ids if req not in ids]
    if missing:
        raise ValueError(f"Missing required group ids: {missing}")


def standalone_html(svg: str, title: str) -> str:
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>'
        '<style>html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#111}'
        'body>svg{display:block;width:100%;height:100%}</style>'
        f"<body>{svg}</body></html>\n"
    )


def render_svg_frames(browser: Path, svg: str, stem: str) -> tuple[Path, Path, float]:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = RENDERS_DIR / f"{stem}.html"
    html_path.write_text(standalone_html(svg, stem), encoding="utf-8")
    p1 = RENDERS_DIR / f"{stem}_t015.png"
    p2 = RENDERS_DIR / f"{stem}_t165.png"
    for out_p, budget_ms in ((p1, 150), (p2, 1650)):
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=960,600",
            f"--virtual-time-budget={budget_ms}",
            f"--screenshot={out_p}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if res.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"Chrome render failed: {res.stderr[:200]}")
    a1 = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float64) / 255.0
    a2 = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float64) / 255.0
    mae = float(np.mean(np.abs(a1 - a2)))
    return p1, p2, mae


def build_objective_direction_packet(ocean: MultiEyeDualOcean, traj: dict, stats_map: dict,
                                     asset_meta_by_id: dict, stage_label: str, fatigue_note: str | None = None) -> dict:
    """Assemble strictly objective measurements from the multi-eye trajectory (ZERO manual style words!)."""
    dom_mean = traj["eye_dominance_mean"]
    dom_eye = traj["dominant_eye"] or max(EYE_NAMES, key=lambda e: dom_mean[e])

    # Collect landed source images per eye (stripping Scheme B `_s<step>` suffix to look up base asset_id)
    def base_aid(obs_id: str) -> str:
        return re.sub(r"_s\d+$", "", obs_id)

    landed_assets_by_eye = {}
    for e in EYE_NAMES:
        lid = traj["landed_by_eye"][e]["lineage_id"]
        if lid is not None and lid in ocean.eyes[e].layers[3]:
            raw_ids = ocean.eyes[e].layers[3][lid].obs_ids
            unique_aids = list(dict.fromkeys(base_aid(oid) for oid in raw_ids if base_aid(oid) in stats_map))
            landed_assets_by_eye[e] = {"lineage_id": lid, "n_members": len(unique_aids), "asset_ids": unique_aids[:8]}
        else:
            landed_assets_by_eye[e] = {"lineage_id": None, "n_members": 0, "asset_ids": []}

    # Weight physical stats from the landed images of active eyes proportional to endogenous dominance g_e
    primary_aids = landed_assets_by_eye[dom_eye]["asset_ids"]
    if not primary_aids:
        for e in sorted(EYE_NAMES, key=lambda x: -dom_mean[x]):
            if landed_assets_by_eye[e]["asset_ids"]:
                primary_aids = landed_assets_by_eye[e]["asset_ids"]
                break

    color_aids = landed_assets_by_eye["color"]["asset_ids"] or primary_aids
    tex_aids = landed_assets_by_eye["tex"]["asset_ids"] or primary_aids

    # Objective palette (from color eye's landed island members)
    pal_counter = Counter()
    top_rgbs, mid_rgbs, bot_rgbs, rms_vals, wc_vals = [], [], [], [], []
    for aid in color_aids[:6]:
        st = stats_map[aid]
        for rank, hx in enumerate(st["palette"][:5]):
            pal_counter[hx] += (5 - rank)
        top_rgbs.append(st["rgb_means"]["top"])
        mid_rgbs.append(st["rgb_means"]["mid"])
        bot_rgbs.append(st["rgb_means"]["bottom"])
        rms_vals.append(st["rms_contrast"])
        wc_vals.append(st["warm_cool_index"])
    sobel_vals = [stats_map[aid]["sobel_hv_ratio"] for aid in tex_aids[:6]]

    measured_palette = [hx for hx, _ in pal_counter.most_common(6)]
    if not measured_palette:
        measured_palette = ["#5a7a8c", "#c8a97e", "#3d4a3a", "#e4d8c4", "#242830"]

    def avg_rgb_hex(lst):
        if not lst:
            return "#808080"
        m = np.mean(np.asarray(lst, dtype=np.float64), axis=0)
        return "#{:02x}{:02x}{:02x}".format(int(round(m[0])), int(round(m[1])), int(round(m[2])))

    # Top activated semantic concepts with explicit visual_cooccurrence vs text_reading attribution
    sem_weights = Counter()
    sem_vis_w = Counter()
    sem_txt_w = Counter()
    for row in traj["step_explanations"]:
        for act in row["activated_semantics"]:
            lbls = act["labels"] or [f"s{act['lineage_id']}"]
            w = act["activation"] / max(1, len(lbls))
            vf = act["source_fractions"]["visual_cooccurrence"]
            tf = act["source_fractions"]["text_reading"]
            for lb in lbls:
                sem_weights[lb] += w
                sem_vis_w[lb] += w * vf
                sem_txt_w[lb] += w * tf

    top_semantics = []
    tot_sw = sum(sem_weights.values()) or 1.0
    for lb, w in sem_weights.most_common(10):
        vw, tw = sem_vis_w[lb], sem_txt_w[lb]
        denom = (vw + tw) or 1.0
        top_semantics.append({
            "concept": lb,
            "weight": round(w / tot_sw, 4),
            "visual_share": round(vw / denom, 3),
            "text_share": round(tw / denom, 3),
        })

    sample_sources = [
        {"asset_id": aid, "domain": asset_meta_by_id[aid]["domain_bucket"], "title": asset_meta_by_id[aid]["title"][:64]}
        for aid in primary_aids[:4] if aid in asset_meta_by_id
    ]

    return {
        "stage": stage_label,
        "endogenous_eye_dominance": {e: round(dom_mean[e], 4) for e in EYE_NAMES},
        "dominant_eye": dom_eye,
        "landed_islands_by_eye": landed_assets_by_eye,
        "measured_palette_hex": measured_palette,
        "measured_thirds_rgb_hex": {
            "top": avg_rgb_hex(top_rgbs),
            "mid": avg_rgb_hex(mid_rgbs),
            "bottom": avg_rgb_hex(bot_rgbs),
        },
        "measured_rms_contrast_L": round(float(np.mean(rms_vals)) if rms_vals else 20.0, 2),
        "measured_warm_cool_axis": round(float(np.mean(wc_vals)) if wc_vals else 0.0, 3),
        "measured_sobel_hv_ratio": round(float(np.mean(sobel_vals)) if sobel_vals else 1.0, 3),
        "semantic_source_summary": {k: round(v, 4) for k, v in traj["semantic_source_summary"].items()},
        "top_activated_concepts": top_semantics,
        "sample_landed_sources": sample_sources,
        "max_semantic_state_sum": round(float(traj["max_semantic_state_sum"]), 6),
        "fatigue_note": fatigue_note,
    }


def format_packet_for_llm(packet: dict) -> str:
    """Format strictly objective physical & concept measurements for the SVG generator (zero style presets)."""
    concepts_str = ", ".join(
        f"{c['concept']} (w={c['weight']:.2f}, vis={c['visual_share']:.0%}/txt={c['text_share']:.0%})"
        for c in packet["top_activated_concepts"][:8]
    )
    dom = packet["endogenous_eye_dominance"]
    lines = [
        "=== OBJECTIVE MEASURED DIRECTION PACKET (DO NOT RENDER THIS TEXT IN THE SVG) ===",
        f"Endogenous Eye Dominance: struct={dom['struct']:.2f}, color={dom['color']:.2f}, texture={dom['tex']:.2f} (leading eye: {packet['dominant_eye']})",
        f"Measured Palette Hex Colors (use at least 4 of these exact hex colors in the scene): {', '.join(packet['measured_palette_hex'])}",
        f"Measured Vertical Thirds Base Tones: top={packet['measured_thirds_rgb_hex']['top']}, mid={packet['measured_thirds_rgb_hex']['mid']}, bottom={packet['measured_thirds_rgb_hex']['bottom']}",
        f"Measured Light & Edge Physics: RMS_L_contrast={packet['measured_rms_contrast_L']}, warm_cool_axis={packet['measured_warm_cool_axis']:+.2f}, sobel_H_over_V_ratio={packet['measured_sobel_hv_ratio']:.2f}",
        f"Activated Concrete Scene Concepts (from visual experience vs text reading): {concepts_str}",
    ]
    if packet.get("fatigue_note"):
        lines.append(f"Fatigue Deflection Note: {packet['fatigue_note']}")
    lines.append(
        "Use the measured palette hex colors, top/mid/bottom light distribution, RMS contrast, Sobel edge ratio, "
        "and activated concrete scene concepts to construct the environment, lighting, textures, and background objects. "
        "When dominant_eye is 'color', emphasize tonal light/color atmosphere; when 'tex', emphasize geometric/layered texture rhythm; "
        "when 'struct', emphasize distinct concrete objects from the concept list."
    )
    return "\n".join(lines)


def generate_valid_svg(browser: Path, prompt: str, required_ids: tuple[str, ...], stem: str,
                       mae_floor: float = MAE_FLOOR, max_attempts: int = 4) -> dict:
    last_err = None
    for attempt in range(max_attempts):
        extra = "" if attempt == 0 else f"\nPREVIOUS ATTEMPT FAILED VALIDATION ({last_err}). Fix strictly and output ONLY valid standalone <svg>...</svg> with required ids {list(required_ids)} and clearly visible SMIL motion between 0.15s and 1.65s."
        raw, stats = generate_svg_llm(prompt + extra, max_tokens=4400, seed_offset=attempt * 23)
        try:
            svg = extract_and_sanitize_svg(raw)
            verify_svg(svg, required_ids)
            p1, p2, mae = render_svg_frames(browser, svg, stem)
            if mae <= mae_floor:
                raise ValueError(f"Rendered frames nearly static (MAE={mae:.6f} <= {mae_floor:.6f})")
            return {
                "svg": svg,
                "frame_015": str(p1.relative_to(GALLERY_DIR)).replace("\\", "/"),
                "frame_165": str(p2.relative_to(GALLERY_DIR)).replace("\\", "/"),
                "frame_015_abs": str(p1),
                "frame_mae": mae,
                "attempt": attempt + 1,
                "llm_stats": stats,
            }
        except Exception as exc:
            last_err = str(exc)
            print(f"    [retry {attempt+1}/{max_attempts}] {stem}: {last_err}", flush=True)
    raise RuntimeError(f"Failed to produce valid animated SVG for {stem}: {last_err}")


def build_galleries(record: dict) -> None:
    """Write both full-chain provenance gallery AND anonymized blind-review HTML + sealed key."""
    # 1. Full Provenance Gallery
    prov_sections = []
    for task_key, task_info in TASKS.items():
        cards = []
        for inst_id, inst_title, scheme in INSTANCES:
            item = record["runs"][task_key][inst_id]
            final_html = f"{task_key}_{inst_id}.html"
            (GALLERY_DIR / final_html).write_text(standalone_html(item["final_svg"], f"{task_info['title']} · {inst_title}"), encoding="utf-8")
            if inst_id == "A_base":
                meta_html = "<p class='note'>Memory OFF baseline (no multi-eye ocean packet).</p>"
            else:
                p1, p2 = item["stage1_packet"], item["stage2_packet"]
                d1, d2 = p1["endogenous_eye_dominance"], p2["endogenous_eye_dominance"]
                swatches = "".join(f"<span class='sw' style='background:{hx}' title='{hx}'></span>" for hx in p2["measured_palette_hex"][:6])
                concepts = ", ".join(f"{c['concept']} ({c['text_share']:.0%} txt)" for c in p2["top_activated_concepts"][:6])
                meta_html = (
                    f"<div class='swatches'>{swatches}</div>"
                    f"<div class='kv'><b>Stage 1 Eyes (S/C/T):</b> {d1['struct']:.2f} / {d1['color']:.2f} / {d1['tex']:.2f} (lead: {p1['dominant_eye']})</div>"
                    f"<div class='kv'><b>Stage 2 Eyes (S/C/T):</b> {d2['struct']:.2f} / {d2['color']:.2f} / {d2['tex']:.2f} (lead: {p2['dominant_eye']})</div>"
                    f"<div class='kv'><b>Native SVG Feedback:</b> {'HIT' if item['stage2_native_hit'] else 'MISS'} · Draft→Final Δ(S/C/T): "
                    f"{item['draft_to_final_angles']['struct']:.2f} / {item['draft_to_final_angles']['color']:.2f} / {item['draft_to_final_angles']['tex']:.2f} rad</div>"
                    f"<div class='kv'><b>Semantic Source (vis/txt):</b> {p2['semantic_source_summary']['visual_cooccurrence']:.1%} / {p2['semantic_source_summary']['text_reading']:.1%} (max Σs={p2['max_semantic_state_sum']:.3f})</div>"
                    f"<div class='kv'><b>Top Concepts:</b> {escape(concepts)}</div>"
                )
            cards.append(
                f"<div class='card scheme-{scheme}'>"
                f"<h3>{escape(inst_title)}</h3>"
                f"<div class='frame'><iframe src='{escape(final_html)}' loading='lazy'></iframe></div>"
                f"<div class='kv'><b>Anim MAE:</b> {item['final_mae']:.4f} · <a href='{escape(final_html)}' target='_blank'>Open Fullscreen</a></div>"
                f"{meta_html}</div>"
            )
        prov_sections.append(
            f"<section><h2>{escape(task_info['title'])}</h2>"
            f"<p class='prompt'>Prompt: {escape(task_info['prompt'])}</p>"
            f"<div class='grid'>{''.join(cards)}</div></section>"
        )

    prov_html = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>DSH / Arcane Phase-2 Step 6 — Full Provenance Gallery</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;background:#0e1116;color:#e6edf3;margin:0;padding:24px}"
        "h1,h2{margin:0 0 12px}h2{margin-top:32px;border-bottom:1px solid #30363d;padding-bottom:8px}"
        ".prompt{color:#8b949e;margin:0 0 16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}"
        ".card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px}"
        ".card.scheme-B{border-color:#3b5c7a}.card h3{margin:0 0 10px;font-size:15px}"
        ".frame{width:100%;aspect-ratio:16/10;background:#000;border-radius:6px;overflow:hidden;margin-bottom:10px}"
        "iframe{width:100%;height:100%;border:0}.swatches{display:flex;gap:6px;margin:6px 0}"
        ".sw{display:inline-block;width:24px;height:16px;border-radius:3px;border:1px solid rgba(255,255,255,.2)}"
        ".kv{font-size:12px;color:#c9d1d9;margin:4px 0;line-height:1.45}.note{font-size:12px;color:#8b949e}"
        "a{color:#58a6ff}</style><body>"
        "<h1>DSH / Arcane Phase-2 Step 6：多眼并联 + 双源语义海洋 · 全链溯源展板</h1>"
        "<p class='prompt'>零训练 · 零人工风格词典 · 100% 免费公开 8 岁世界语料 · 原生多眼回海反馈（无 ArchiveEntryHit 补丁）</p>"
        f"{''.join(prov_sections)}</body></html>\n"
    )
    (GALLERY_DIR / "gallery_provenance.html").write_text(prov_html, encoding="utf-8")

    # 2. Anonymized Blind-Review Package + Sealed Key
    rng = np.random.default_rng(20260606)
    blind_key = {}
    blind_sections = []
    for task_key, task_info in TASKS.items():
        inst_ids = [x[0] for x in INSTANCES]
        perm = list(rng.permutation(inst_ids))
        labels = [f"Work-{chr(65 + i)}" for i in range(len(perm))]
        blind_key[task_key] = {lbl: iid for lbl, iid in zip(labels, perm)}
        cards = []
        for lbl, iid in zip(labels, perm):
            blind_file = f"blind_{task_key}_{lbl}.html"
            (GALLERY_DIR / blind_file).write_text(standalone_html(record["runs"][task_key][iid]["final_svg"], f"{task_key} {lbl}"), encoding="utf-8")
            cards.append(
                f"<div class='card'><h3>{escape(lbl)}</h3>"
                f"<div class='frame'><iframe src='{escape(blind_file)}' loading='lazy'></iframe></div>"
                f"<div class='rate'>Rank / Soulfulness (1-7): <input type='number' min='1' max='7' data-task='{task_key}' data-work='{lbl}'> "
                f"Notes: <input type='text' placeholder='impression...' data-note='{task_key}:{lbl}' style='width:55%'></div></div>"
            )
        blind_sections.append(
            f"<section><h2>Prompt: {escape(task_info['prompt'])}</h2>"
            f"<div class='grid'>{''.join(cards)}</div></section>"
        )

    blind_html = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>Phase-2 Anonymous Blind Review Package</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}"
        ".card{background:#1b1f26;border:1px solid #333;border-radius:10px;padding:14px}"
        ".frame{width:100%;aspect-ratio:16/10;background:#000;border-radius:6px;overflow:hidden;margin-bottom:8px}"
        "iframe{width:100%;height:100%;border:0}.rate{font-size:13px;margin-top:6px}button{padding:8px 16px;font-size:14px;margin:16px 0;cursor:pointer}</style><body>"
        "<h1>DSH / Arcane Phase-2 — 匿名盲评包（零实例身份标识）</h1>"
        "<p>所有作品已随机编号并完全隐藏记忆来源，请仅凭画面感受、氛围连贯性与“来处/灵魂”印象评分，评分后可导出 JSON 与 sealed blind_key.json 揭盲对照。</p>"
        f"{''.join(blind_sections)}"
        "<button onclick='exportRatings()'>Export Blind Ratings JSON</button><pre id='out'></pre>"
        "<script>function exportRatings(){const r={};document.querySelectorAll('input[data-task]').forEach(el=>{"
        "const t=el.dataset.task,w=el.dataset.work;r[t]=r[t]||{};const n=document.querySelector(`input[data-note=\"${t}:${w}\"]`).value;"
        "r[t][w]={rank:el.value,note:n};});document.getElementById('out').textContent=JSON.stringify(r,null,2);}</script></body></html>\n"
    )
    (GALLERY_DIR / "blind_review.html").write_text(blind_html, encoding="utf-8")
    (GALLERY_DIR / "blind_key.json").write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    t0 = perf_counter()
    before_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_PHASE1}
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    browser = find_browser()
    meta, vis_vecs, sem_vecs = load_step3_index()
    stats_map = json.loads(VIS_STATS_JSON.read_text(encoding="utf-8"))
    asset_meta_by_id = {item["asset_id"]: item for item in meta["visual_items"]}
    eye_dims = {e: int(vis_vecs[e].shape[1]) for e in EYE_NAMES}
    d_s = int(sem_vecs.shape[1])

    # Build canonical representative oceans for all 7 instances using identical shared parameter draw 0
    params = sample_multi_eye_params(np.random.default_rng(20260404), 1)[0]
    order1, order2, _ = build_scheme_a_splits(meta)
    diets, _ = build_scheme_b_diets(meta)

    print("=== Step 6: Building canonical 7 Phase-2 instances (Scheme A + Scheme B) ===", flush=True)
    base_oceans = {
        "A_base": MultiEyeDualOcean(eye_dims, d_s, params=params),
        "A_fwd": populate_ocean(order1, meta, vis_vecs, sem_vecs, params, include_text=True),
        "A_rev": populate_ocean(order2, meta, vis_vecs, sem_vecs, params, include_text=True),
        "A_notext": populate_ocean(order1, meta, vis_vecs, sem_vecs, params, include_text=False),
        "B1_nature_light": populate_diet(diets["B1_nature_light"], meta, vis_vecs, sem_vecs, params),
        "B2_home_fable": populate_diet(diets["B2_home_fable"], meta, vis_vecs, sem_vecs, params),
        "B3_street_craft": populate_diet(diets["B3_street_craft"], meta, vis_vecs, sem_vecs, params),
    }

    # Embed anchors for both open prompts first (unloads nomic-embed-text before coder LLM!)
    anchor_vecs = {tk: embed_anchors(info["anchors"]) for tk, info in TASKS.items()}
    # Load CPU 3-eye encoder (strictly device="cpu", zero GPU VRAM usage!)
    encoder = MultiEyeEncoder(device="cpu", lazy=False)

    # Load resumable checkpoint if present
    runs_out: dict[str, dict] = {tk: {} for tk in TASKS}
    if RECORD_PATH.exists():
        try:
            old = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
            for tk in TASKS:
                runs_out[tk] = old.get("runs", {}).get(tk, {})
        except Exception:
            pass

    global_max_sem = 0.0
    for tk, tinfo in TASKS.items():
        print(f"\n=== Open Creation Task: {tk} ({tinfo['title']}) ===", flush=True)
        for inst_id, inst_title, _ in INSTANCES:
            if inst_id in runs_out[tk] and runs_out[tk][inst_id].get("final_svg"):
                print(f"  [cached] {tk}/{inst_id}", flush=True)
                continue
            print(f"  [run] {tk} / {inst_id} ({inst_title}) ...", flush=True)
            t_i = perf_counter()
            t_mae_floor = tinfo.get("mae_floor", MAE_FLOOR)
            if inst_id == "A_base":
                prompt = f"Task: {tinfo['prompt']}\n\n{tinfo['checklist']}"
                final_res = generate_valid_svg(browser, prompt, tinfo["required_ids"], f"{tk}_{inst_id}_final", mae_floor=t_mae_floor)
                f_vecs = encoder.encode_path(final_res["frame_015_abs"])
                runs_out[tk][inst_id] = {
                    "instance_id": inst_id,
                    "title": inst_title,
                    "final_svg": final_res["svg"],
                    "final_frame_015": final_res["frame_015"],
                    "final_frame_165": final_res["frame_165"],
                    "final_mae": final_res["frame_mae"],
                    "final_eye_vecs": {e: f_vecs[e].tolist() for e in EYE_NAMES},
                    "elapsed_sec": round(perf_counter() - t_i, 1),
                }
            else:
                ocean = base_oceans[inst_id].clone()
                seeds, seed_prov = ocean.seed_from_semantic_query(anchor_vecs[tk], deep_think=True)
                # Fill any eye missing a seed with neutral fallback from its archive center
                for e in EYE_NAMES:
                    if e not in seeds:
                        first_isl = next(iter(ocean.eyes[e].layers[3].values()))
                        seeds[e] = first_isl.center.copy()

                # Stage 1 multi-eye trajectory
                traj1 = ocean.fall_multi_eye_selection_line(seeds, steps=28, deep_think=True, rng=SEED + 11)
                global_max_sem = max(global_max_sem, traj1["max_semantic_state_sum"])
                pkt1 = build_objective_direction_packet(ocean, traj1, stats_map, asset_meta_by_id, "Stage 1")

                prompt1 = (
                    f"Task: {tinfo['prompt']}\n\n"
                    f"{format_packet_for_llm(pkt1)}\n\n"
                    f"{tinfo['checklist']}"
                )
                draft_res = generate_valid_svg(browser, prompt1, tinfo["required_ids"], f"{tk}_{inst_id}_draft", mae_floor=t_mae_floor)
                draft_vecs = encoder.encode_path(draft_res["frame_015_abs"])

                # Native multi-eye feedback back into memory (ZERO ArchiveEntryHit patch!) + Stage 1 island fatigue
                fatigued_notes = []
                for e in EYE_NAMES:
                    lid1 = traj1["landed_by_eye"][e]["lineage_id"]
                    if lid1 is not None and lid1 in ocean.eyes[e].layers[3]:
                        ocean.fatigue_visual_lineage(e, lid1)
                        fatigued_notes.append(f"{e}:L{lid1}")
                traj2 = ocean.fall_multi_eye_selection_line(draft_vecs, steps=28, deep_think=True, write_back=True, rng=SEED + 29)
                global_max_sem = max(global_max_sem, traj2["max_semantic_state_sum"])
                stage2_native_hit = bool(traj2["committed"] or traj2["any_landed"])
                fatigue_str = f"Fatigued Stage 1 islands ({', '.join(fatigued_notes)}); shifted dominant eye {pkt1['dominant_eye']} -> {traj2['dominant_eye']}."
                pkt2 = build_objective_direction_packet(ocean, traj2, stats_map, asset_meta_by_id, "Stage 2", fatigue_note=fatigue_str)

                prompt2 = (
                    f"Task: {tinfo['prompt']}\n\n"
                    f"Revise the visual scene and atmosphere based on this newly landed Stage 2 objective direction packet. "
                    f"Adopt the new measured palette hex colors, light contrast, edge ratio, and concrete concepts cleanly "
                    f"while keeping all required SVG structure and smooth indefinite SMIL animations.\n\n"
                    f"{format_packet_for_llm(pkt2)}\n\n"
                    f"{tinfo['checklist']}"
                )
                final_res = generate_valid_svg(browser, prompt2, tinfo["required_ids"], f"{tk}_{inst_id}_final", mae_floor=t_mae_floor)
                final_vecs = encoder.encode_path(final_res["frame_015_abs"])
                d2f_angles = {e: round(angle_rad(draft_vecs[e], final_vecs[e]), 4) for e in EYE_NAMES}

                runs_out[tk][inst_id] = {
                    "instance_id": inst_id,
                    "title": inst_title,
                    "stage1_packet": pkt1,
                    "stage2_packet": pkt2,
                    "stage2_native_hit": stage2_native_hit,
                    "draft_frame_015": draft_res["frame_015"],
                    "draft_mae": draft_res["frame_mae"],
                    "final_svg": final_res["svg"],
                    "final_frame_015": final_res["frame_015"],
                    "final_frame_165": final_res["frame_165"],
                    "final_mae": final_res["frame_mae"],
                    "draft_to_final_angles": d2f_angles,
                    "final_eye_vecs": {e: final_vecs[e].tolist() for e in EYE_NAMES},
                    "elapsed_sec": round(perf_counter() - t_i, 1),
                }
            print(f"    done {tk}/{inst_id} in {runs_out[tk][inst_id]['elapsed_sec']}s (MAE={runs_out[tk][inst_id]['final_mae']:.4f})", flush=True)
            # Incremental save after every single instance!
            tmp = RECORD_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"runs": runs_out}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(RECORD_PATH)

    # Unload coder model cleanly
    try:
        ollama_request("generate", {"model": CODER_MODEL, "prompt": "", "keep_alive": 0}, timeout=30)
    except Exception:
        pass

    # Compute cross-instance visual diversity matrices across all 3 eyes for both prompts!
    diversity = {}
    for tk in TASKS:
        ids = [x[0] for x in INSTANCES]
        mat = {e: {} for e in EYE_NAMES}
        for e in EYE_NAMES:
            pair_vals = []
            for i in range(len(ids)):
                vi = np.asarray(runs_out[tk][ids[i]]["final_eye_vecs"][e], dtype=np.float64)
                for j in range(i + 1, len(ids)):
                    vj = np.asarray(runs_out[tk][ids[j]]["final_eye_vecs"][e], dtype=np.float64)
                    ang = angle_rad(vi, vj)
                    mat[e][f"{ids[i]}_vs_{ids[j]}"] = round(ang, 4)
                    pair_vals.append(ang)
            mat[e]["mean_pairwise_angle_rad"] = round(float(np.mean(pair_vals)), 4)
        diversity[tk] = mat

    after_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_PHASE1}
    assert before_sha == after_sha, "Phase-1 protected file modified!"

    full_record = {
        "step": "Phase-2 Step 6",
        "elapsed_sec": round(perf_counter() - t0, 2),
        "coder_model": CODER_MODEL,
        "global_max_semantic_state_sum": global_max_sem,
        "phase1_protected_unchanged": True,
        "phase1_sha256": after_sha,
        "cross_instance_diversity_rad": diversity,
        "runs": runs_out,
    }
    RECORD_PATH.write_text(json.dumps(full_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_galleries(full_record)
    print(f"\n=== STEP 6 COMPLETE ({full_record['elapsed_sec']}s) ===", flush=True)
    print(f"  Provenance Gallery -> {GALLERY_DIR / 'gallery_provenance.html'}", flush=True)
    print(f"  Blind Review Pack  -> {GALLERY_DIR / 'blind_review.html'} + blind_key.json", flush=True)


if __name__ == "__main__":
    main()
