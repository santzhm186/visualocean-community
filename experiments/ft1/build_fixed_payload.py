"""Generate the FT-1 Phase 0-B medoid fixed payload from 10 unrelated prompts on B1_V6.2.

Selects the center sample minimizing sum of 5x5 Hungarian CIEDE2000 distances to the other 9,
preserves its exact atmosphere / hdr / camera / guidance, desensitizes entity labels to generic
surface slots (avoiding unrelated-topic noun pollution), and freezes recall/spatial/layer/reflect.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from itertools import permutations
from pathlib import Path

os.environ["VISUALOCEAN_ROOT"] = r"E:\忆海\visualocean-release"
os.environ["VISUALOCEAN_DATA_DIR"] = r"C:\Users\Samst\.gemini\antigravity\brain\73ae90e8-acaf-4a64-afb8-96bad500c965\scratch\_vo_fixgen_state"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.pop("VISUALOCEAN_FIXED_PAYLOAD", None)

sys.path.insert(0, r"E:\忆海\visualocean-release")
from v6.visualocean_v6_mcp import VisualOceanV62Service

UNRELATED_PROMPTS = [
    ("G01", "做一个城市天气与空气质量展示页，包含今日温度、湿度、风速和未来七天预报"),
    ("G02", "做一个个人音乐歌单管理页，包含播放列表、搜索筛选和歌曲收藏功能"),
    ("G03", "画一幅高山清晨云海与松林的静态风景画面"),
    ("G04", "画一座海边灯塔与礁石港湾的黄昏画面"),
    ("G05", "做一个手工陶艺工作室的展示画面，包含拉坯机、陶罐与木架"),
    ("G06", "做一个植物园玻璃温室场景，包含拱形玻璃顶、花盆与石板小路"),
    ("G07", "做一个面包烘焙柜台页面，包含菜单分类、购物车与结账汇总"),
    ("G08", "做一个天文台圆顶与星图浏览页面，包含星座列表与观测日志"),
    ("G09", "画一座跨越山谷的石拱桥与秋日红叶画面"),
    ("G10", "做一个旅行行程规划板，包含每日景点卡片、交通耗时与备忘清单"),
]


def hex_to_lab(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    rl, gl, bl = lin(r), lin(g), lin(b)
    x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047
    y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.0
    z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def ciede2000(lab1, lab2) -> float:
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


def pal_de(p1: list[str], p2: list[str]) -> float:
    n = min(len(p1), len(p2))
    l1, l2 = [hex_to_lab(c) for c in p1[:n]], [hex_to_lab(c) for c in p2[:n]]
    m = [[ciede2000(l1[i], l2[j]) for j in range(n)] for i in range(n)]
    return min(sum(m[i][perm[i]] for i in range(n)) for perm in permutations(range(n))) / n


def main() -> None:
    out_dir = Path(r"E:\忆海\visualocean-release\experiments\ft1")
    out_dir.mkdir(parents=True, exist_ok=True)
    srv = VisualOceanV62Service()
    samples = []
    for gid, prompt in UNRELATED_PROMPTS:
        res = srv.conceive(character="B1_V6.2", task_prompt=prompt, modality="web", strength=85, hdr_mode="auto", compact=True)
        samples.append({"id": gid, "prompt": prompt, "conceive": res})

    # Compute pairwise CIEDE2000 distance matrix and pick medoid
    n = len(samples)
    dist_sums = []
    for i in range(n):
        pi = samples[i]["conceive"]["atmosphere"]["palette"]
        s = sum(pal_de(pi, samples[j]["conceive"]["atmosphere"]["palette"]) for j in range(n) if j != i)
        dist_sums.append((s, i))
        print(f"{samples[i]['id']}: sum_dE={s:.2f} | luma={samples[i]['conceive']['atmosphere']['luma']} | pal={pi}")

    dist_sums.sort()
    best_sum, best_idx = dist_sums[0]
    medoid = samples[best_idx]
    raw_c = medoid["conceive"]
    print(f"\nSelected medoid: {medoid['id']} (sum_dE={best_sum:.2f}) -> {medoid['prompt']}")

    # Desensitize entity labels to generic topic-agnostic surface material slots
    slot_names = [
        ("surface_primary", "primary"),
        ("surface_secondary", "secondary"),
        ("surface_accent", "accent"),
        ("surface_trim", "trim"),
    ]
    raw_ents = raw_c.get("entities") or []
    generic_ents = []
    for idx, (slot_label, slot_role) in enumerate(slot_names):
        src = raw_ents[idx] if idx < len(raw_ents) else {}
        pal = src.get("pal") or raw_c["atmosphere"]["palette"][:3]
        pbr = src.get("pbr") or {"rough": raw_c["atmosphere"]["rough"], "metal": 0.1, "emis": raw_c["atmosphere"]["emis_share"]}
        generic_ents.append({
            "label": slot_label,
            "role": slot_role,
            "pal": pal,
            "pbr": pbr,
        })

    conceive_fixed = {
        "character": "B1_V6.2",
        "modality": "web",
        "active": True,
        "strength": 85,
        "hdr": raw_c["hdr"],
        "atmosphere": raw_c["atmosphere"],
        "camera": raw_c["camera"],
        "entities": generic_ents,
        "guidance": raw_c["guidance"],
        "note": raw_c["note"],
    }

    atm = raw_c["atmosphere"]
    recall_fixed = {
        "character": "B1_V6.2",
        "interference_strength": 85,
        "query": "generic_surface",
        "confident_match": True,
        "matched_entities": [
            {
                "label": e["label"],
                "similarity": 0.5,
                "chromatic_palette": e["pal"],
                "roughness": e["pbr"]["rough"],
                "metallic": e["pbr"]["metal"],
                "emissive": e["pbr"]["emis"],
            }
            for e in generic_ents[:3]
        ],
    }

    spatial_fixed = {
        "character": "B1_V6.2",
        "interference_strength": 85,
        "subject_matched": {"label": "surface_primary"},
        "target_matched": {"label": "surface_secondary"},
        "confident_match": False,
        "multimodal_peaks": [
            {"rel_xyz": [0.0, 0.0, 0.0], "weight": 1.0},
        ],
        "note": "Use balanced geometric clearance and non-overlapping layout.",
    }

    layer_fixed = {
        "character": "B1_V6.2",
        "interference_strength": 85,
        "delta_entities": [
            {
                "label": e["label"],
                "similarity": 0.5,
                "chromatic_palette": e["pal"],
                "roughness": e["pbr"]["rough"],
                "metallic": e["pbr"]["metal"],
                "emissive": e["pbr"]["emis"],
            }
            for e in generic_ents[1:3]
        ],
    }

    reflect_fixed = {
        "character": "B1_V6.2",
        "round_evaluated": 1,
        "interference_strength": 85,
        "reflection": {
            "mean_gap_rad": 0.12,
            "eye_gaps": {},
            "settled": True,
        },
        "rendered_luma": atm["luma"],
        "rendered_warm_cool": atm["warm_cool"],
        "recommend_candidate_b": False,
        "soft_guidance": {
            "round": 1,
            "strength": 85,
            "band": "settled_fixed",
            "hard_binding": False,
            "guidance_text": "Visual tone aligns with the baseline palette and material balance; no second pass required.",
        },
        "decision_owner": "user",
    }

    bundle = {
        "meta": {
            "medoid_id": medoid["id"],
            "medoid_prompt": medoid["prompt"],
            "medoid_sum_de2000": round(best_sum, 4),
            "source_character": "B1_V6.2",
            "entities_desensitized": True,
            "reflect_frozen": True,
        },
        "conceive_compact": conceive_fixed,
        "recall_entity": recall_fixed,
        "spatial_prior": spatial_fixed,
        "layer_step_recall": layer_fixed,
        "reflect": reflect_fixed,
    }

    fp = out_dir / "fixed_payload.json"
    fp_text = json.dumps(bundle, ensure_ascii=False, indent=2) + "\n"
    fp.write_text(fp_text, encoding="utf-8")
    sha = hashlib.sha256(fp_text.encode("utf-8")).hexdigest()
    print(f"\nWrote {fp} | SHA-256 = {sha}")

    sel = {
        "sha256": sha,
        "selected_id": medoid["id"],
        "ranking": [{"id": samples[i]["id"], "sum_de2000": round(s, 4), "palette": samples[i]["conceive"]["atmosphere"]["palette"], "luma": samples[i]["conceive"]["atmosphere"]["luma"]} for s, i in dist_sums],
    }
    (out_dir / "fixed_payload_selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
