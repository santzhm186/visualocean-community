"""FT-1 Phase 3 Automated Metrics, T7 Replication Audit & Contact Sheet Generator.

Strictly read-only with respect to all deliverables. Reproducible from raw files.
Outputs saved to E:\\忆海\\visualocean-release\\experiments\\ft1\\analysis\\
and C:\\Users\\Samst\\ft1_runs\\_meta\\sheets\\.
"""

from __future__ import annotations

import colorsys
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

RUN_ROOT = Path(r"C:\Users\Samst\ft1_runs")
EXP_DIR = Path(r"E:\忆海\visualocean-release\experiments\ft1")
ANALYSIS_DIR = EXP_DIR / "analysis"
SHEETS_DIR = RUN_ROOT / "_meta" / "sheets"

# Transparent, auditable style/mood/material lexicon NOT present in T1-T7 neutral prompts
STYLE_WORDS_ZH = [
    "复古", "怀旧", "经典", "温暖", "暖色", "暖调", "冷色", "冷调", "暗色", "深色", "明亮", "清新",
    "精致", "克制", "优雅", "高级", "奢华", "典雅", "静谧", "柔和", "舒缓", "深邃", "极简", "现代",
    "工业", "自然", "治愈", "梦幻", "呼吸感", "氛围", "质感", "杂志", "编辑", "胶片", "剧场", "影院",
    "赛博", "霓虹", "木质", "胡桃木", "红木", "黄铜", "古铜", "羊皮纸", "磨砂", "玻璃感", "手绘",
    "插画风", "写实", "微光", "暮色", "午夜", "柔和光", "温暖光", "暗调", "高对比", "低饱和",
]
STYLE_WORDS_EN = [
    "vintage", "retro", "warm", "warmth", "cozy", "dark", "moody", "elegant", "luxury", "luxurious",
    "refined", "restrained", "minimal", "minimalist", "modern", "editorial", "magazine", "cinematic",
    "ambient", "atmospheric", "atmosphere", "tactile", "aesthetic", "sleek", "crisp", "soft", "gentle",
    "serene", "calm", "tranquil", "colorful", "vibrant", "vivid", "rich", "muted", "earthy", "pastel",
    "neon", "cyberpunk", "industrial", "classic", "nostalgic", "walnut", "mahogany", "brass", "bronze",
    "copper", "parchment", "ivory", "matte", "glossy", "brushed", "wooden", "grain", "film", "glowing",
    "illuminated", "bright", "dramatic", "theatrical", "artisan", "craft", "studio", "audiophile",
]


def rgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    rl, gl, bl = lin(r / 255.0), lin(g / 255.0), lin(b / 255.0)
    x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047
    y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.0
    z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def hex_to_lab(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return rgb_to_lab(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def ciede2000(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - math.sqrt((Cb ** 7) / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if C1p > 1e-12 else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if C2p > 1e-12 else 0.0
    dLp, dCp = L2 - L1, C2p - C1p
    if C1p * C2p == 0:
        dhp = 0.0
    else:
        diff = h2p - h1p
        dhp = diff if abs(diff) <= 180.0 else (diff - 360.0 if diff > 180.0 else diff + 360.0)
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))
    Lbp, Cbp = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hbp = 0.5 * (h1p + h2p)
    elif (h1p + h2p) < 360.0:
        hbp = 0.5 * (h1p + h2p + 360.0)
    else:
        hbp = 0.5 * (h1p + h2p - 360.0)
    T = (
        1.0
        - 0.17 * math.cos(math.radians(hbp - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hbp))
        + 0.32 * math.cos(math.radians(3.0 * hbp + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hbp - 63.0))
    )
    dt = 30.0 * math.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt((Cbp ** 7) / (Cbp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / math.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -math.sin(math.radians(2.0 * dt)) * RC
    return math.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def palette_de2000(p1: list[str], p2: list[str]) -> float:
    n = min(len(p1), len(p2))
    if n == 0:
        return 0.0
    l1 = [hex_to_lab(c) for c in p1[:n]]
    l2 = [hex_to_lab(c) for c in p2[:n]]
    mat = [[ciede2000(l1[i], l2[j]) for j in range(n)] for i in range(n)]
    return min(sum(mat[i][perm[i]] for i in range(n)) for perm in permutations(range(n))) / n


def extract_all_html_colors(html_text: str) -> list[tuple[int, int, int]]:
    rgbs: set[tuple[int, int, int]] = set()
    # #rrggbb
    for m in re.findall(r"#([0-9a-fA-F]{6})\b", html_text):
        rgbs.add((int(m[0:2], 16), int(m[2:4], 16), int(m[4:6], 16)))
    # 0xrrggbb (common in Three.js!)
    for m in re.findall(r"\b0x([0-9a-fA-F]{6})\b", html_text):
        rgbs.add((int(m[0:2], 16), int(m[2:4], 16), int(m[4:6], 16)))
    # #rgb
    for m in re.findall(r"#([0-9a-fA-F]{3})\b", html_text):
        rgbs.add((int(m[0] * 2, 16), int(m[1] * 2, 16), int(m[2] * 2, 16)))
    # rgb() / rgba()
    for r, g, b in re.findall(r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})", html_text, re.I):
        ri, gi, bi = int(r), int(g), int(b)
        if 0 <= ri <= 255 and 0 <= gi <= 255 and 0 <= bi <= 255:
            rgbs.add((ri, gi, bi))
    # hsl() / hsla()
    for h, s, l in re.findall(r"hsla?\(\s*([\d.]+)\s*,\s*([\d.]+)%\s*,\s*([\d.]+)%", html_text, re.I):
        hf = (float(h) % 360.0) / 360.0
        sf = max(0.0, min(1.0, float(s) / 100.0))
        lf = max(0.0, min(1.0, float(l) / 100.0))
        rr, gg, bb = colorsys.hls_to_rgb(hf, lf, sf)
        rgbs.add((int(round(rr * 255)), int(round(gg * 255)), int(round(bb * 255))))
    return list(rgbs)


def kmeans6_hex_and_lab(img_path: Path) -> tuple[list[str], float, float]:
    im = Image.open(img_path).convert("RGB").resize((160, 100))
    arr = np.asarray(im, dtype=np.float32).reshape(-1, 3)
    rng = np.random.default_rng(42)
    centers = arr[rng.choice(len(arr), 6, replace=False)]
    for _ in range(18):
        dists = np.sum((arr[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for k in range(6):
            pts = arr[labels == k]
            if len(pts):
                centers[k] = pts.mean(axis=0)
    counts = np.bincount(labels, minlength=6)
    order = np.argsort(-counts)
    hexes = [f"#{int(centers[k][0]):02x}{int(centers[k][1]):02x}{int(centers[k][2]):02x}" for k in order]
    # Weighted mean L* and warm index (a* + b*)
    weights = counts[order] / max(1, counts.sum())
    labs = [hex_to_lab(h) for h in hexes]
    mean_l = float(sum(w * lab[0] for w, lab in zip(weights, labs)))
    mean_warm = float(sum(w * (lab[1] + lab[2]) for w, lab in zip(weights, labs)))
    return hexes, round(mean_l, 2), round(mean_warm, 2)


def count_style_words(query_text: str, orig_prompt: str) -> list[str]:
    if not query_text:
        return []
    found = []
    q_low = query_text.lower()
    o_low = orig_prompt.lower()
    for w in STYLE_WORDS_ZH:
        if w in query_text and w not in orig_prompt:
            found.append(w)
    for w in STYLE_WORDS_EN:
        if re.search(rf"\b{re.escape(w)}\b", q_low) and not re.search(rf"\b{re.escape(w)}\b", o_low):
            found.append(w)
    return sorted(set(found))


def build_contact_sheets(per_run: list[dict[str, Any]]) -> None:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_run:
        by_task[r["task_id"]].append(r)

    tw, th = 400, 250
    pad, hdr = 14, 30

    # 1. Labeled sheets (rows = arms, cols = reps)
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]:
        arms_order = ["OFF", "B1"] if tid == "T7" else ["OFF", "FIX", "B1", "G7"]
        lookup = {(r["arm"], r["rep"]): r for r in by_task[tid]}
        W = pad + 3 * (tw + pad)
        H = pad + len(arms_order) * (th + hdr + pad)
        board = Image.new("RGB", (W, H), (20, 22, 26))
        draw = ImageDraw.Draw(board)
        for ri, arm in enumerate(arms_order):
            y0 = pad + ri * (th + hdr + pad)
            for ci, rep in enumerate([1, 2, 3]):
                x0 = pad + ci * (tw + pad)
                rec = lookup.get((arm, rep))
                if not rec:
                    continue
                tag = f"{rec['run_id']} | {arm} rep{rep} | {'PASS' if rec['func_ok'] else 'FAIL'}"
                color = (160, 235, 175) if rec["func_ok"] else (255, 140, 140)
                draw.text((x0 + 4, y0 + 6), tag, fill=color)
                sp = rec.get("primary_screenshot")
                if sp and Path(sp).is_file():
                    im = Image.open(sp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                    board.paste(im, (x0, y0 + hdr))
                else:
                    draw.rectangle([x0, y0 + hdr, x0 + tw, y0 + hdr + th], fill=(45, 32, 32), outline=(180, 80, 80))
                    draw.text((x0 + 20, y0 + hdr + 110), "NO SCREENSHOT (index.html missing)", fill=(255, 180, 180))
        board.save(SHEETS_DIR / f"labeled_{tid}.jpg", quality=90)

    # 2. Blinded sheets (shuffled neutral IDs, reveal key saved separately)
    rng = random.Random(20261214)
    reveal_key = {}
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        items = list(by_task[tid])
        rng.shuffle(items)
        cols = 4
        rows_n = 3
        W = pad + cols * (tw + pad)
        H = pad + rows_n * (th + hdr + pad)
        board = Image.new("RGB", (W, H), (20, 22, 26))
        draw = ImageDraw.Draw(board)
        reveal_key[tid] = []
        for idx, rec in enumerate(items):
            ri, ci = divmod(idx, cols)
            x0 = pad + ci * (tw + pad)
            y0 = pad + ri * (th + hdr + pad)
            slot = f"{tid}-{chr(65 + idx)}"
            reveal_key[tid].append({"slot": slot, "run_id": rec["run_id"], "arm": rec["arm"], "rep": rec["rep"], "func_ok": rec["func_ok"]})
            draw.text((x0 + 4, y0 + 6), f"{slot}  ({rec['run_id']})", fill=(228, 232, 240))
            sp = rec.get("primary_screenshot")
            if sp and Path(sp).is_file():
                im = Image.open(sp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                board.paste(im, (x0, y0 + hdr))
            else:
                draw.rectangle([x0, y0 + hdr, x0 + tw, y0 + hdr + th], fill=(45, 32, 32), outline=(180, 80, 80))
                draw.text((x0 + 20, y0 + hdr + 110), "MISSING DELIVERABLE", fill=(255, 180, 180))
        board.save(SHEETS_DIR / f"blind_{tid}.jpg", quality=90)

    (SHEETS_DIR / "blind_sheets_reveal_key.json").write_text(json.dumps(reveal_key, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RUN_ROOT / "_meta" / "phase2_main_summary.json").read_text(encoding="utf-8"))
    verify = json.loads((RUN_ROOT / "_meta" / "phase3_verify.json").read_text(encoding="utf-8"))
    prompts = json.loads((EXP_DIR / "prompts.json").read_text(encoding="utf-8"))["tasks"]

    per_run: list[dict[str, Any]] = []
    for row in summary:
        rid = row["run_id"]
        tid = row["task_id"]
        arm = row["arm"]
        rep = int(row["rep"])
        rdir = RUN_ROOT / rid
        v = verify.get(rid, {})
        orig_prompt = prompts[tid]["body"]

        # Load vo_calls & usage
        vo_calls = json.loads((rdir / "vo_calls.json").read_text(encoding="utf-8")) if (rdir / "vo_calls.json").is_file() else []
        usage = json.loads((rdir / "usage.json").read_text(encoding="utf-8")) if (rdir / "usage.json").is_file() else {}
        vo_tool_counts = usage.get("vo_tool_counts") or {}

        conceive_call = next((c for c in vo_calls if c.get("name") == "vo_v6_conceive"), None)
        conceive_query = ""
        conceive_pal: list[str] = []
        if conceive_call:
            args = conceive_call.get("arguments") or {}
            conceive_query = str(args.get("task_prompt") or "") + " " + str(args.get("core_scene_query") or "")
            res = conceive_call.get("result")
            if isinstance(res, dict):
                conceive_pal = (res.get("atmosphere") or {}).get("palette") or []

        style_words = count_style_words(conceive_query, orig_prompt)

        # Palette adoption (exact or CIEDE2000 < 5.0 across hex/rgb/rgba/hsl/0x)
        html_path = rdir / "index.html"
        adopted_cnt = 0
        pal_len = len(conceive_pal)
        html_color_cnt = 0
        if html_path.is_file():
            html_txt = html_path.read_text(encoding="utf-8", errors="replace")
            rgbs = extract_all_html_colors(html_txt)
            html_color_cnt = len(rgbs)
            if pal_len > 0 and rgbs:
                html_labs = [rgb_to_lab(*c) for c in rgbs]
                for pc in conceive_pal:
                    plab = hex_to_lab(pc)
                    if any(ciede2000(plab, hl) < 5.0 for hl in html_labs):
                        adopted_cnt += 1

        # Screenshot dominant colors
        shots = v.get("screenshots") or []
        primary_shot = shots[0] if shots else None
        # For T7 prefer playing screenshot (02_playing.png) if available
        if tid == "T7" and len(shots) >= 2:
            primary_shot = shots[1]
        dom6, shot_luma, shot_warm = ([], None, None)
        if primary_shot and Path(primary_shot).is_file():
            dom6, shot_luma, shot_warm = kmeans6_hex_and_lab(Path(primary_shot))

        per_run.append({
            "run_id": rid,
            "task_id": tid,
            "arm": arm,
            "rep": rep,
            "iso_ok": bool(row.get("isolation_audit", {}).get("ok")),
            "index_exists": bool(row.get("index_exists")),
            "index_bytes": int(row.get("index_bytes") or 0),
            "timed_out": bool(row.get("timed_out")),
            "elapsed_sec": float(row.get("elapsed_sec") or 0),
            "steps": int(row.get("steps_count") or 0),
            "total_tokens": int(row.get("total_tokens") or 0),
            "output_tokens": int(row.get("output_tokens") or 0),
            "func_ok": bool(v.get("ok")),
            "page_errors": len(v.get("page_errors") or []),
            "vo_call_count": int(row.get("vo_call_count") or 0),
            "conceive_calls": int(vo_tool_counts.get("vo_v6_conceive") or 0),
            "recall_entity_calls": int(vo_tool_counts.get("vo_v6_recall_entity") or 0),
            "spatial_prior_calls": int(vo_tool_counts.get("vo_v6_spatial_prior") or 0),
            "layer_recall_calls": int(vo_tool_counts.get("vo_v6_layer_step_recall") or 0),
            "reflect_calls": int(vo_tool_counts.get("vo_v6_reflect") or 0),
            "query_style_words": style_words,
            "query_style_word_count": len(style_words),
            "conceive_query": conceive_query.strip()[:260],
            "conceive_palette": conceive_pal,
            "html_unique_colors": html_color_cnt,
            "palette_adopted": adopted_cnt,
            "palette_total": pal_len,
            "palette_adoption_rate": round(adopted_cnt / pal_len, 3) if pal_len else None,
            "primary_screenshot": primary_shot,
            "dom6": dom6,
            "shot_luma": shot_luma,
            "shot_warm_ab": shot_warm,
        })

    # Write per-run CSV & JSON
    (ANALYSIS_DIR / "phase3_per_run_metrics.json").write_text(json.dumps(per_run, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_cols = [
        "run_id", "task_id", "arm", "rep", "iso_ok", "func_ok", "timed_out", "elapsed_sec", "steps",
        "total_tokens", "output_tokens", "vo_call_count", "conceive_calls", "reflect_calls",
        "query_style_word_count", "palette_adoption_rate", "shot_luma", "shot_warm_ab",
    ]
    with (ANALYSIS_DIR / "phase3_per_run_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for r in per_run:
            w.writerow({k: r.get(k) for k in csv_cols})

    # Aggregate metrics on T1-T6 (main 72 runs)
    main72 = [r for r in per_run if r["task_id"] != "T7"]
    arms = ["OFF", "FIX", "B1", "G7"]
    arm_stats = {}
    for arm in arms:
        rs = [r for r in main72 if r["arm"] == arm]
        adopts = [r["palette_adoption_rate"] for r in rs if r["palette_adoption_rate"] is not None]
        styles = [r["query_style_word_count"] for r in rs if r["conceive_calls"] > 0]
        arm_stats[arm] = {
            "n": len(rs),
            "func_pass": sum(1 for r in rs if r["func_ok"]),
            "func_pass_rate": round(100.0 * sum(1 for r in rs if r["func_ok"]) / len(rs), 1),
            "iso_ok_n": sum(1 for r in rs if r["iso_ok"]),
            "vo_trigger_rate": round(100.0 * sum(1 for r in rs if r["vo_call_count"] > 0) / len(rs), 1),
            "reflect_trigger_rate": round(100.0 * sum(1 for r in rs if r["reflect_calls"] > 0) / len(rs), 1),
            "mean_style_words": round(float(np.mean(styles)), 2) if styles else None,
            "pct_queries_with_style_words": round(100.0 * sum(1 for s in styles if s > 0) / len(styles), 1) if styles else None,
            "mean_palette_adoption": round(100.0 * float(np.mean(adopts)), 1) if adopts else None,
            "mean_elapsed_min": round(float(np.mean([r["elapsed_sec"] for r in rs])) / 60.0, 1),
            "mean_steps": round(float(np.mean([r["steps"] for r in rs])), 1),
            "mean_tokens_m": round(float(np.mean([r["total_tokens"] for r in rs])) / 1e6, 2),
            "mean_shot_luma": round(float(np.mean([r["shot_luma"] for r in rs if r["shot_luma"] is not None])), 2),
            "mean_shot_warm_ab": round(float(np.mean([r["shot_warm_ab"] for r in rs if r["shot_warm_ab"] is not None])), 2),
        }

    # Color distances: within-arm consistency & between-arm ΔE2000 + separation ratios per task
    color_by_task = {}
    within_all = defaultdict(list)
    between_all = defaultdict(list)
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        t_runs = [r for r in main72 if r["task_id"] == tid and r["dom6"]]
        by_a = defaultdict(list)
        for r in t_runs:
            by_a[r["arm"]].append(r["dom6"])
        w_task = {}
        for arm in arms:
            pals = by_a[arm]
            ds = [palette_de2000(a, b) for a, b in combinations(pals, 2)]
            w_task[arm] = round(float(np.mean(ds)), 2) if ds else None
            within_all[arm].extend(ds)
        b_task = {}
        for a1, a2 in combinations(arms, 2):
            ds = [palette_de2000(p1, p2) for p1 in by_a[a1] for p2 in by_a[a2]]
            key = f"{a1}_vs_{a2}"
            b_task[key] = round(float(np.mean(ds)), 2) if ds else None
            between_all[key].extend(ds)
        # Character separation ratio: ΔE(B1, G7) / mean(within B1, within G7)
        wb1, wg7 = w_task.get("B1"), w_task.get("G7")
        bg = b_task.get("B1_vs_G7")
        sep_b1_g7 = round(bg / ((wb1 + wg7) / 2.0), 3) if (bg and wb1 and wg7) else None
        color_by_task[tid] = {"within": w_task, "between": b_task, "sep_ratio_B1_G7": sep_b1_g7}

    within_overall = {a: round(float(np.mean(within_all[a])), 2) for a in arms if within_all[a]}
    between_overall = {k: round(float(np.mean(v)), 2) for k, v in between_all.items() if v}
    overall_sep_b1_g7 = round(between_overall["B1_vs_G7"] / ((within_overall["B1"] + within_overall["G7"]) / 2.0), 3)
    overall_sep_b1_off = round(between_overall["OFF_vs_B1"] / ((within_overall["B1"] + within_overall["OFF"]) / 2.0), 3)
    overall_sep_b1_fix = round(between_overall["FIX_vs_B1"] / ((within_overall["B1"] + within_overall["FIX"]) / 2.0), 3)

    # T7 Vinyl replication audit
    t7_runs = [r for r in per_run if r["task_id"] == "T7"]
    t7_audit = []
    for r in sorted(t7_runs, key=lambda x: (x["arm"], x["rep"])):
        html_txt = (RUN_ROOT / r["run_id"] / "index.html").read_text(encoding="utf-8", errors="replace") if r["index_exists"] else ""
        wood_hits = sorted(set(re.findall(r"胡桃|木纹|walnut|wood|古铜|黄铜|brass|bronze|羊皮纸|parchment|feTurbulence", html_txt, re.I)))
        t7_audit.append({
            "run_id": r["run_id"], "arm": r["arm"], "rep": r["rep"], "func_ok": r["func_ok"],
            "vo_calls": r["vo_call_count"], "query_style_words": r["query_style_words"],
            "conceive_query": r["conceive_query"], "conceive_palette": r["conceive_palette"],
            "palette_adoption_rate": r["palette_adoption_rate"],
            "shot_luma": r["shot_luma"], "shot_warm_ab": r["shot_warm_ab"],
            "dom6": r["dom6"], "warm_wood_brass_keywords": wood_hits,
        })

    agg = {
        "main72_arm_stats": arm_stats,
        "color_within_overall_de2000": within_overall,
        "color_between_overall_de2000": between_overall,
        "separation_ratios": {
            "B1_vs_G7": overall_sep_b1_g7,
            "B1_vs_OFF": overall_sep_b1_off,
            "B1_vs_FIX": overall_sep_b1_fix,
        },
        "color_by_task": color_by_task,
        "t7_replication_audit": t7_audit,
        "failed_func_runs": [
            {"run_id": r["run_id"], "task_id": r["task_id"], "arm": r["arm"], "rep": r["rep"], "checks": verify.get(r["run_id"], {}).get("checks"), "page_errors": verify.get(r["run_id"], {}).get("page_errors")}
            for r in per_run if not r["func_ok"]
        ],
    }
    (ANALYSIS_DIR / "phase3_aggregate_metrics.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build contact sheets
    build_contact_sheets(per_run)

    print("=== PHASE 3 MAIN-72 ARM STATS ===")
    for a in arms:
        print(a, json.dumps(arm_stats[a], ensure_ascii=False))
    print("\n=== COLOR DISTANCES (CIEDE2000, k-means 6) ===")
    print("Within-arm:", within_overall)
    print("Between-arm:", between_overall)
    print("Separation ratios:", agg["separation_ratios"])
    print("\n=== FAILED FUNCTIONAL RUNS ===")
    for fr in agg["failed_func_runs"]:
        print(f"  {fr['run_id']} ({fr['task_id']} {fr['arm']} rep{fr['rep']}): page_err={fr['page_errors']} checks={ {k:v for k,v in (fr['checks'] or {}).items() if v is False or 'error' in k or 'state' in k} }")
    print("\n=== T7 VINYL REPLICATION ===")
    for item in t7_audit:
        print(f"  {item['run_id']} ({item['arm']} rep{item['rep']}): ok={item['func_ok']} warm_ab={item['shot_warm_ab']} luma={item['shot_luma']} style_words={item['query_style_words']} wood_kw={item['warm_wood_brass_keywords']} pal_adopt={item['palette_adoption_rate']}")


if __name__ == "__main__":
    main()
