"""Build the FT-1 Phase 4 blind-review trial bank & run automated label-leakage scan.

Creates:
  - E:\\忆海\\visualocean-release\\experiments\\ft1\\blind_review\\data\\trials_public.json
      (zero arm/run_id/character hints; uses opaque hashed image IDs)
  - E:\\忆海\\visualocean-release\\experiments\\ft1\\blind_review\\data\\trials_key.json
      (sealed reveal mapping: trial_id -> arms, run_ids, expected answer for odd-one-out/attention)
  - E:\\忆海\\visualocean-release\\experiments\\ft1\\blind_review\\data\\leakage_audit.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

RUN_ROOT = Path(r"C:\Users\Samst\ft1_runs")
EXP_DIR = Path(r"E:\忆海\visualocean-release\experiments\ft1")
DATA_DIR = EXP_DIR / "blind_review" / "data"
SEED = 20261214

LEAK_PATTERNS = [
    ("visualocean", re.compile(r"visual\s*ocean", re.I)),
    ("yihai_cn", re.compile(r"忆海")),
    ("vo_tool", re.compile(r"vo_v6_[a-z_]+", re.I)),
    ("char_id", re.compile(r"\b(?:B1_V6\.2|G7_V6\.2)\b")),
    ("arm_label_tag", re.compile(r"\b(?:VINYL[_\s-]?OFF|VINYL[_\s-]?ON|ARM[_\s-]?(?:OFF|FIX|B1|G7))\b", re.I)),
    ("run_id_literal", re.compile(r"\br0(?:0[1-9]|[1-6]\d|7[0-8])\b")),
]

TASK_LABELS = {
    "T1": "专注计时器（网页 UI）",
    "T2": "家庭记账看板（网页 UI）",
    "T3": "鱼缸（2D Canvas）",
    "T4": "书房书架（SVG 插画）",
    "T5": "桌面工作台（Three.js 3D）",
    "T6": "地铁站台（Three.js 3D）",
}

STATE_LABELS = {
    "01_initial.png": "初始状态",
    "02_running_3tasks.png": "运行中 + 3 条任务",
    "02_budget_alert.png": "超支提示态",
    "01_light_on.png": "开灯态",
    "02_fed_2s.png": "投喂 2 秒后",
    "03_light_off.png": "关灯态",
    "01_day_lamp_off.png": "状态一（初始）",
    "02_night_lamp_on.png": "状态二（切换昼夜与台灯）",
    "03_book_pulled.png": "状态三（抽出书本卡片）",
    "01_default_lamp_on.png": "默认机位 · 开灯",
    "02_default_lamp_off.png": "默认机位 · 关灯",
    "03_top_lamp_on.png": "俯视机位 · 开灯",
    "01_service_stopped_train.png": "运营中 · 列车停靠",
    "02_out_of_service.png": "停运态",
}


def opaque_img_id(run_id: str, filename: str) -> str:
    h = hashlib.sha256(f"ft1-blind-salt-20261214|{run_id}|{filename}".encode("utf-8")).hexdigest()[:16]
    return f"{h}.png"


def scan_visible_text_leaks(html_path: Path) -> list[dict[str, str]]:
    if not html_path.is_file():
        return []
    txt = html_path.read_text(encoding="utf-8", errors="replace")
    # Strip <script> and <style> to inspect visible HTML text + title + comments separately
    no_script = re.sub(r"<script\b[^>]*>.*?</script>", " ", txt, flags=re.I | re.S)
    no_style = re.sub(r"<style\b[^>]*>.*?</style>", " ", no_script, flags=re.I | re.S)
    visible = re.sub(r"<[^>]+>", " ", no_style)
    hits = []
    for name, pat in LEAK_PATTERNS:
        m = pat.search(visible)
        if m:
            hits.append({"rule": name, "match": m.group(0), "where": "visible_html"})
    return hits


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    verify = json.loads((RUN_ROOT / "_meta" / "phase3_verify.json").read_text(encoding="utf-8"))
    summary = json.loads((RUN_ROOT / "_meta" / "phase2_main_summary.json").read_text(encoding="utf-8"))

    # 1. Leakage audit + build opaque image map
    leak_audit: dict[str, Any] = {"flagged_runs": [], "scanned": 0}
    img_map: dict[str, str] = {}  # opaque_id -> absolute path on disk
    run_shots: dict[str, list[dict[str, str]]] = {}

    by_task_arm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    lookup_tar: dict[tuple[str, str, int], dict[str, Any]] = {}

    for row in summary:
        rid = row["run_id"]
        tid = row["task_id"]
        arm = row["arm"]
        rep = int(row["rep"])
        if tid == "T7":
            continue
        html_p = RUN_ROOT / rid / "index.html"
        leaks = scan_visible_text_leaks(html_p)
        leak_audit["scanned"] += 1
        if leaks:
            leak_audit["flagged_runs"].append({"run_id": rid, "task_id": tid, "arm": arm, "leaks": leaks})

        v = verify.get(rid, {})
        shots = []
        for sp_str in v.get("screenshots") or []:
            sp = Path(sp_str)
            if sp.is_file():
                oid = opaque_img_id(rid, sp.name)
                img_map[oid] = str(sp)
                shots.append({"url": f"/img/{oid}", "label": STATE_LABELS.get(sp.name, sp.stem)})
        run_shots[rid] = shots
        rec = {
            "run_id": rid, "task_id": tid, "arm": arm, "rep": rep,
            "has_shots": len(shots) > 0, "func_ok": bool(v.get("ok")),
            "has_leak": len(leaks) > 0,
        }
        lookup_tar[(tid, arm, rep)] = rec
        if len(shots) > 0 and len(leaks) == 0:
            by_task_arm[(tid, arm)].append(rec)

    (DATA_DIR / "leakage_audit.json").write_text(json.dumps(leak_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Leakage scan: {leak_audit['scanned']} runs scanned, {len(leak_audit['flagged_runs'])} flagged.")

    rng = random.Random(SEED)
    public_trials: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}
    excluded_pairs: list[dict[str, Any]] = []

    # 2. Pairwise trials: 6 tasks x 3 reps x 4 pairs = 72 planned
    pair_specs = [("B1", "OFF"), ("B1", "FIX"), ("B1", "G7"), ("FIX", "OFF")]
    p_idx = 0
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        for rep in [1, 2, 3]:
            for a1, a2 in pair_specs:
                r1 = lookup_tar[(tid, a1, rep)]
                r2 = lookup_tar[(tid, a2, rep)]
                if not r1["has_shots"] or not r2["has_shots"]:
                    excluded_pairs.append({
                        "task_id": tid, "rep": rep, "pair": f"{a1}_vs_{a2}",
                        "reason": f"missing deliverable ({r1['run_id'] if not r1['has_shots'] else r2['run_id']})",
                    })
                    continue
                if r1["has_leak"] or r2["has_leak"]:
                    excluded_pairs.append({
                        "task_id": tid, "rep": rep, "pair": f"{a1}_vs_{a2}",
                        "reason": f"brand label leakage ({r1['run_id'] if r1['has_leak'] else r2['run_id']})",
                    })
                    continue
                p_idx += 1
                trial_id = f"PW{p_idx:03d}"
                # Randomize left/right
                if rng.random() < 0.5:
                    left, right = r1, r2
                else:
                    left, right = r2, r1
                public_trials.append({
                    "trial_id": trial_id,
                    "kind": "pairwise",
                    "task_id": tid,
                    "task_title": TASK_LABELS[tid],
                    "left_images": run_shots[left["run_id"]],
                    "right_images": run_shots[right["run_id"]],
                })
                key_map[trial_id] = {
                    "kind": "pairwise",
                    "task_id": tid,
                    "rep": rep,
                    "comparison": f"{a1}_vs_{a2}",
                    "left_arm": left["arm"],
                    "left_run": left["run_id"],
                    "right_arm": right["arm"],
                    "right_run": right["run_id"],
                }

    # 3. Odd-one-out triplets: 36 test (B1 vs G7) + 36 positive control (B1 vs OFF)
    def pick_triplets(tid: str, arm_a: str, arm_b: str, subgroup: str, start_idx: int) -> int:
        pool_a = sorted(by_task_arm[(tid, arm_a)], key=lambda x: x["rep"])
        pool_b = sorted(by_task_arm[(tid, arm_b)], key=lambda x: x["rep"])
        # Build 3 (A, A, B) and 3 (B, B, A) balanced draws (gracefully handles pools of size 2)
        if len(pool_a) >= 3:
            combos_aab = [(pool_a[i], pool_a[j], pool_b[k % len(pool_b)]) for k, (i, j) in enumerate([(0, 1), (1, 2), (0, 2)])]
        else:
            combos_aab = [(pool_a[0], pool_a[1], pool_b[k % len(pool_b)]) for k in range(3)]
        if len(pool_b) >= 3:
            combos_bba = [(pool_b[i], pool_b[j], pool_a[k % len(pool_a)]) for k, (i, j) in enumerate([(0, 1), (1, 2), (0, 2)])]
        else:
            combos_bba = [(pool_b[0], pool_b[1], pool_a[k % len(pool_a)]) for k in range(3)]
        cur = start_idx
        for same1, same2, odd in combos_aab + combos_bba:
            cur += 1
            trial_id = f"OO{cur:03d}"
            items = [(same1, False), (same2, False), (odd, True)]
            rng.shuffle(items)
            odd_slot = next(i for i, (_, is_odd) in enumerate(items) if is_odd)
            public_trials.append({
                "trial_id": trial_id,
                "kind": "odd_one_out",
                "task_id": tid,
                "task_title": TASK_LABELS[tid],
                "options": [
                    {"slot": chr(65 + i), "images": run_shots[rec["run_id"]]}
                    for i, (rec, _) in enumerate(items)
                ],
            })
            key_map[trial_id] = {
                "kind": "odd_one_out",
                "subgroup": subgroup,
                "task_id": tid,
                "same_arm": same1["arm"],
                "odd_arm": odd["arm"],
                "odd_slot": chr(65 + odd_slot),
                "slots": [
                    {"slot": chr(65 + i), "arm": rec["arm"], "run_id": rec["run_id"], "is_odd": is_odd}
                    for i, (rec, is_odd) in enumerate(items)
                ],
            }
        return cur

    oo_idx = 0
    for tid in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        oo_idx = pick_triplets(tid, "B1", "G7", "test_B1_G7", oo_idx)
        oo_idx = pick_triplets(tid, "B1", "OFF", "posctrl_B1_OFF", oo_idx)

    # 4. Partition into 6 balanced short packets (~24 real + 2 attention checks = 26 items each, ~10 min)
    pw_ids = [t["trial_id"] for t in public_trials if t["kind"] == "pairwise"]
    oo_test_ids = [t["trial_id"] for t in public_trials if t["kind"] == "odd_one_out" and key_map[t["trial_id"]]["subgroup"] == "test_B1_G7"]
    oo_ctrl_ids = [t["trial_id"] for t in public_trials if t["kind"] == "odd_one_out" and key_map[t["trial_id"]]["subgroup"] == "posctrl_B1_OFF"]
    rng.shuffle(pw_ids)
    rng.shuffle(oo_test_ids)
    rng.shuffle(oo_ctrl_ids)

    n_packets = 6
    packets: list[list[str]] = [[] for _ in range(n_packets)]
    for i, tid_str in enumerate(pw_ids):
        packets[i % n_packets].append(tid_str)
    for i, tid_str in enumerate(oo_test_ids):
        packets[i % n_packets].append(tid_str)
    for i, tid_str in enumerate(oo_ctrl_ids):
        packets[i % n_packets].append(tid_str)

    # Add 2 deterministic attention-check odd-one-out items per packet (2 identical works + 1 different task)
    att_pairs = [("T3", "T1"), ("T4", "T2"), ("T5", "T1"), ("T6", "T2"), ("T3", "T5"), ("T4", "T6")]
    for p_i in range(n_packets):
        for a_j in range(2):
            same_t, odd_t = att_pairs[(p_i + a_j * 3) % len(att_pairs)]
            same_rec = by_task_arm[(same_t, "OFF")][p_i % 3]
            odd_rec = by_task_arm[(odd_t, "OFF")][(p_i + 1) % 3]
            att_id = f"AC{p_i + 1}_{a_j + 1}"
            items = [(same_rec, False), (same_rec, False), (odd_rec, True)]
            rng.shuffle(items)
            odd_slot = next(i for i, (_, is_odd) in enumerate(items) if is_odd)
            public_trials.append({
                "trial_id": att_id,
                "kind": "odd_one_out",
                "task_id": same_t,
                "task_title": "页面一致性检验",
                "options": [
                    {"slot": chr(65 + i), "images": run_shots[rec["run_id"]]}
                    for i, (rec, _) in enumerate(items)
                ],
            })
            key_map[att_id] = {
                "kind": "attention_check",
                "expected_slot": chr(65 + odd_slot),
                "same_run": same_rec["run_id"],
                "odd_run": odd_rec["run_id"],
            }
            packets[p_i].append(att_id)
        # Keep pairwise block first, then odd-one-out block (clean mental context switch)
        pws = [x for x in packets[p_i] if x.startswith("PW")]
        oos = [x for x in packets[p_i] if not x.startswith("PW")]
        rng.shuffle(pws)
        rng.shuffle(oos)
        packets[p_i] = pws + oos

    pub_out = {
        "version": "ft1-phase4-v1",
        "packets": {f"P{i+1}": pk for i, pk in enumerate(packets)},
        "trials": {t["trial_id"]: t for t in public_trials},
    }
    key_out = {
        "version": "ft1-phase4-v1",
        "excluded_pairs": excluded_pairs,
        "image_map": img_map,
        "trials_key": key_map,
    }
    (DATA_DIR / "trials_public.json").write_text(json.dumps(pub_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "trials_key.json").write_text(json.dumps(key_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Built {len(pw_ids)} pairwise + {len(oo_test_ids)} test triplets + {len(oo_ctrl_ids)} pos-ctrl triplets + {n_packets*2} attention checks")
    print(f"Excluded pairs: {excluded_pairs}")
    print(f"Packet sizes: {[len(pk) for pk in packets]}")


if __name__ == "__main__":
    main()
