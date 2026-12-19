"""FT-1 Phase 5 One-Click Preregistered Statistical Analyzer & REPORT.md Generator.

Reads raw SQLite blind-review submissions + sealed trials_key.json + Phase 3 metrics,
filters failed attention checks (and reports sensitivity with all submissions & excluding r022),
runs exact Sign Test, Wilcoxon Signed-Rank Test, Stratified Within-Task Permutation Test,
and Binomial Test for Odd-One-Out (H3 + positive control), then emits JSON + REPORT.md.

Usage:
  python analyze_ft1.py --db ../blind_review/blind_review.sqlite3 --out-dir .
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parents[1]
KEY_PATH = Path(os.environ.get("DATA_DIR") or (EXP_DIR / "blind_review" / "data")) / "trials_key.json"
PHASE3_AGG_PATH = EXP_DIR / "analysis" / "phase3_aggregate_metrics.json"


def exact_sign_test_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def exact_binom_ge(successes: int, n: int, p0: float) -> float:
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) * (p0 ** k) * ((1.0 - p0) ** (n - k)) for k in range(successes, n + 1))


def wilcoxon_signed_rank_two_sided(diffs: list[float]) -> float:
    """Exact/normal-approx Wilcoxon signed-rank test on non-zero differences."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    # Average ranks for ties in |d|
    abs_vals = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[i][0]) < 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[abs_vals[k][1]] = avg_rank
        i = j + 1
    w_plus = sum(r for r, d in zip(ranks, nz) if d > 0)
    if n <= 20:
        # All average ranks are half-integers. Count exact sign patterns by sum.
        counts = [1] + [0] * (n * (n + 1))
        for rank in ranks:
            step = int(2 * rank)
            for j in range(len(counts) - 1, step - 1, -1):
                counts[j] += counts[j - step]
        observed = int(2 * w_plus)
        tail = min(sum(counts[:observed + 1]), sum(counts[observed:]))
        return min(1.0, 2.0 * tail / (1 << n))
    # Normal approximation with continuity correction
    mean = n * (n + 1) / 4.0
    sd = math.sqrt(sum(r * r for r in ranks) / 4.0)
    z = max(0.0, abs(w_plus - mean) - 0.5) / sd if sd > 0 else 0.0
    return math.erfc(z / math.sqrt(2.0))


def stratified_permutation_p(unit_diffs_by_task: dict[str, list[float]]) -> float:
    """Flip all repetitions of each FT-1 task together (at most 2^6 patterns)."""
    groups = [sum(ds) for ds in unit_diffs_by_task.values() if ds]
    observed = abs(sum(groups))
    patterns = 1 << len(groups)
    ge = 0
    for mask in range(patterns):
        permuted = sum(d if mask & (1 << i) else -d for i, d in enumerate(groups))
        ge += abs(permuted) >= observed - 1e-12
    return ge / patterns


def analyze(db_path: Path, *, exclude_devs: bool = True, require_att_pass: bool = True, exclude_runs: set[str] | None = None) -> dict[str, Any]:
    if not KEY_PATH.is_file():
        raise FileNotFoundError("Set DATA_DIR to the bank containing the matching private trials_key.json")
    key_data = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    tkey = key_data["trials_key"]
    exclude_runs = exclude_runs or set()

    with closing(sqlite3.connect(db_path)) as db:
        db.row_factory = sqlite3.Row
        subs = [dict(r) for r in db.execute("SELECT * FROM submissions")]
        ans_rows = [dict(r) for r in db.execute("SELECT * FROM answers")]

    ans_by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in ans_rows:
        if a["trial_id"] not in tkey:
            raise ValueError("Answer data does not match this trial bank. Check DATA_DIR and the database.")
        ans_by_sub[a["submission_id"]].append(a)

    # Evaluate attention checks per submission
    valid_subs = set()
    sub_audit = []
    for s in subs:
        sid = s["submission_id"]
        att_total, att_ok = 0, 0
        for a in ans_by_sub[sid]:
            info = tkey.get(a["trial_id"])
            if info and info.get("kind") == "attention_check":
                att_total += 1
                if a["q1"] == info["expected_slot"]:
                    att_ok += 1
        # v3 permits early exit. Count real responses after the check, never empty sessions.
        expected = 2 if s["packet_id"] in {"P1", "P2", "P3", "P4", "P5", "P6"} else 1
        passed_att = att_total >= expected and att_ok == att_total
        keep = len(ans_by_sub[sid]) > att_total
        if exclude_devs and s["is_dev"]:
            keep = False
        if require_att_pass and not passed_att:
            keep = False
        if keep:
            valid_subs.add(sid)
        sub_audit.append({
            "submission_id": sid, "packet_id": s["packet_id"], "role": s["role"],
            "is_dev": bool(s["is_dev"]), "duration_sec": round(s["duration_sec"], 1),
            "att_ok": att_ok, "att_total": att_total, "kept": keep,
        })

    # Aggregate pairwise answers by trial_id -> comparison
    pw_votes: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"q1": [], "q2": []})
    oo_votes: dict[str, list[int]] = defaultdict(list)

    for sid in valid_subs:
        for a in ans_by_sub[sid]:
            tid = a["trial_id"]
            info = tkey.get(tid)
            if not info or info["kind"] == "attention_check":
                continue
            if info["kind"] == "pairwise":
                if info["left_run"] in exclude_runs or info["right_run"] in exclude_runs:
                    continue
                target_arm = info["comparison"].split("_vs_")[0]
                for qk in ("q1", "q2"):
                    choice = a[qk]
                    if not choice:
                        continue
                    if choice == "tie":
                        score = 0.5
                    elif (choice == "left" and info["left_arm"] == target_arm) or (choice == "right" and info["right_arm"] == target_arm):
                        score = 1.0
                    else:
                        score = 0.0
                    pw_votes[tid][qk].append(score)
            elif info["kind"] == "odd_one_out":
                if any(sl["run_id"] in exclude_runs for sl in info["slots"]):
                    continue
                oo_votes[tid].append(1 if a["q1"] == info["odd_slot"] else 0)

    # Summarize each pairwise comparison at the preregistered unit level (task x rep)
    pw_summary = {}
    for comp in ("B1_vs_OFF", "B1_vs_FIX", "B1_vs_G7", "FIX_vs_OFF"):
        pw_summary[comp] = {}
        for qk in ("q1", "q2"):
            unit_scores = []
            unit_diffs_by_task: dict[str, list[float]] = defaultdict(list)
            maj_wins, maj_ties, maj_losses = 0, 0, 0
            raw_ratings = 0
            for tid, info in tkey.items():
                if info.get("kind") != "pairwise" or info.get("comparison") != comp:
                    continue
                vs = pw_votes.get(tid, {}).get(qk) or []
                if not vs:
                    continue
                raw_ratings += len(vs)
                mean_s = sum(vs) / len(vs)
                unit_scores.append(mean_s)
                unit_diffs_by_task[info["task_id"]].append(mean_s - 0.5)
                if mean_s > 0.5 + 1e-9:
                    maj_wins += 1
                elif mean_s < 0.5 - 1e-9:
                    maj_losses += 1
                else:
                    maj_ties += 1
            n_units = len(unit_scores)
            maj_win_rate = (maj_wins + 0.5 * maj_ties) / n_units if n_units else None
            mean_vote_share = sum(unit_scores) / n_units if n_units else None
            diffs = [s - 0.5 for s in unit_scores]
            pw_summary[comp][qk] = {
                "n_units": n_units,
                "raw_ratings": raw_ratings,
                "majority_wins": maj_wins,
                "majority_ties": maj_ties,
                "majority_losses": maj_losses,
                "majority_win_rate": maj_win_rate,
                "mean_vote_share": round(mean_vote_share, 4) if mean_vote_share is not None else None,
                "sign_test_p_two_sided": round(exact_sign_test_two_sided(maj_wins, maj_losses), 4) if n_units else None,
                "wilcoxon_p_two_sided": wilcoxon_signed_rank_two_sided(diffs) if n_units else None,
                "perm_p_two_sided": round(stratified_permutation_p(unit_diffs_by_task), 4) if n_units else None,
            }

    # Summarize odd-one-out (H3 test vs positive control)
    oo_summary = {}
    for subg in ("test_B1_G7", "posctrl_B1_OFF"):
        correct_total, n_total = 0, 0
        unit_accs = []
        by_task = defaultdict(lambda: [0, 0])
        for tid, info in tkey.items():
            if info.get("kind") != "odd_one_out" or info.get("subgroup") != subg:
                continue
            vs = oo_votes.get(tid) or []
            if not vs:
                continue
            c = sum(vs)
            correct_total += c
            n_total += len(vs)
            unit_accs.append(c / len(vs))
            by_task[info["task_id"]][0] += c
            by_task[info["task_id"]][1] += len(vs)
        acc = correct_total / n_total if n_total else None
        oo_summary[subg] = {
            "n_triplets_rated": len(unit_accs),
            "n_responses": n_total,
            "correct": correct_total,
            "accuracy": acc,
            "binom_p_gt_third": round(exact_binom_ge(correct_total, n_total, 1.0 / 3.0), 4) if n_total else None,
            "by_task": {t: round(v[0] / v[1], 3) if v[1] else None for t, v in sorted(by_task.items())},
        }

    # Preregistered decision evaluation
    h1 = pw_summary["B1_vs_OFF"]["q1"]
    h2 = pw_summary["B1_vs_FIX"]["q1"]
    h3_test = oo_summary["test_B1_G7"]
    h3_ctrl = oo_summary["posctrl_B1_OFF"]
    def passes_pairwise(result: dict[str, Any]) -> bool:
        rate, p = result["majority_win_rate"], result["wilcoxon_p_two_sided"]
        return rate is not None and rate >= 0.60 and p is not None and p < 0.10

    decisions = {
        "H1_B1_gt_OFF": passes_pairwise(h1),
        "H2_B1_gt_FIX": passes_pairwise(h2),
        "H3_B1_vs_G7_distinguishable": bool((h3_test["accuracy"] or 0) >= 0.50 and (h3_ctrl["accuracy"] or 0) >= 0.60),
        "H3_posctrl_valid": bool((h3_ctrl["accuracy"] or 0) >= 0.60),
    }

    return {
        "submissions_total": len(subs),
        "submissions_kept": len(valid_subs),
        "unique_reviewers_kept": len({s["reviewer_id"] for s in subs if s["submission_id"] in valid_subs}),
        "excluded_pairs": key_data["excluded_pairs"],
        "pairwise": pw_summary,
        "odd_one_out": oo_summary,
        "decisions": decisions,
        "submission_audit": sub_audit,
    }


def render_report_md(res: dict[str, Any], res_no_r022: dict[str, Any], phase3: dict[str, Any]) -> str:
    d = res["decisions"]
    pw = res["pairwise"]
    oo = res["odd_one_out"]
    st = phase3["main72_arm_stats"]
    sep = phase3["separation_ratios"]
    function_status = "达标" if st["B1"]["func_pass_rate"] >= st["OFF"]["func_pass_rate"] - 10 else "未达标"

    def fmt_pct(x: float | None) -> str:
        return f"{x * 100:.1f}%" if x is not None else "N/A"

    lines = [
        "# 忆海公平对照实验报告 · FT-1（探索性结论）",
        "",
        f"> 有效盲评问卷份数：{res['submissions_kept']} / {res['submissions_total']}（独立评审数：{res['unique_reviewers_kept']}）",
        "",
        "## 1. 预登记假设判定总览",
        "",
        "| 假设 | 对应对比 | 实测指标 | 检验 p 值 (Wilcoxon / 符号 / 置换) | 预登记判定 |",
        "|---|---|---|---|---|",
        f"| **H1** B1 优于 OFF | B1 vs OFF (Q1) | 单位胜率 {fmt_pct(pw['B1_vs_OFF']['q1']['majority_win_rate'])}（票率 {fmt_pct(pw['B1_vs_OFF']['q1']['mean_vote_share'])}） | {pw['B1_vs_OFF']['q1']['wilcoxon_p_two_sided']} / {pw['B1_vs_OFF']['q1']['sign_test_p_two_sided']} / {pw['B1_vs_OFF']['q1']['perm_p_two_sided']} | **{'成立' if d['H1_B1_gt_OFF'] else '不成立'}** |",
        f"| **H2** 检索优于冻结卡 | B1 vs FIX (Q1) | 单位胜率 {fmt_pct(pw['B1_vs_FIX']['q1']['majority_win_rate'])}（票率 {fmt_pct(pw['B1_vs_FIX']['q1']['mean_vote_share'])}） | {pw['B1_vs_FIX']['q1']['wilcoxon_p_two_sided']} / {pw['B1_vs_FIX']['q1']['sign_test_p_two_sided']} / {pw['B1_vs_FIX']['q1']['perm_p_two_sided']} | **{'成立' if d['H2_B1_gt_FIX'] else '不成立'}** |",
        f"| **H3** 角色可辨认 | B1 vs G7 三选一 | 正确率 {fmt_pct(oo['test_B1_G7']['accuracy'])}（阳性对照 B1/OFF: {fmt_pct(oo['posctrl_B1_OFF']['accuracy'])}） | 二项检验 p={oo['test_B1_G7']['binom_p_gt_third']}（随机 33.3%） | **{'成立' if d['H3_B1_vs_G7_distinguishable'] else '不成立'}** |",
        f"| **功能无损** | B1 vs OFF | B1 {st['B1']['func_pass_rate']}% vs OFF {st['OFF']['func_pass_rate']}% | — | **{function_status}** |",
        "",
        "## 2. 问题 2（更不像 AI 通用模板）与 FIX vs OFF 补充对照",
        "",
        f"- **B1 vs OFF (Q2)**：单位胜率 {fmt_pct(pw['B1_vs_OFF']['q2']['majority_win_rate'])}，Wilcoxon p={pw['B1_vs_OFF']['q2']['wilcoxon_p_two_sided']}",
        f"- **B1 vs FIX (Q2)**：单位胜率 {fmt_pct(pw['B1_vs_FIX']['q2']['majority_win_rate'])}，Wilcoxon p={pw['B1_vs_FIX']['q2']['wilcoxon_p_two_sided']}",
        f"- **FIX vs OFF (Q1 / Q2)**：单位胜率 {fmt_pct(pw['FIX_vs_OFF']['q1']['majority_win_rate'])} / {fmt_pct(pw['FIX_vs_OFF']['q2']['majority_win_rate'])}",
        f"- **敏感性分析（剔除 r022 MCP 冷启动超时）**：B1 vs FIX (Q1) 胜率 = {fmt_pct(res_no_r022['pairwise']['B1_vs_FIX']['q1']['majority_win_rate'])}",
        "",
        "## 3. 自动指标与机制摘要（Phase 3）",
        "",
        f"- 色板采纳率：B1 `{st['B1']['mean_palette_adoption']}%` · G7 `{st['G7']['mean_palette_adoption']}%` · FIX `{st['FIX']['mean_palette_adoption']}%`",
        f"- 截图平均光色（L* / 冷暖 a*+b*）：OFF `{st['OFF']['mean_shot_luma']} / {st['OFF']['mean_shot_warm_ab']}` · FIX `{st['FIX']['mean_shot_luma']} / {st['FIX']['mean_shot_warm_ab']}` · B1 `{st['B1']['mean_shot_luma']} / {st['B1']['mean_shot_warm_ab']}` · G7 `{st['G7']['mean_shot_luma']} / {st['G7']['mean_shot_warm_ab']}`",
        f"- 主色分离比：`B1 vs OFF = {sep['B1_vs_OFF']}` · `B1 vs FIX = {sep['B1_vs_FIX']}` · `B1 vs G7 = {sep['B1_vs_G7']}`",
        "",
        "## 4. 偏离与异常公开披露",
        "",
        "- `r022`（T6 FIX rep 1）：Step 1 发生 MCP 30 秒初始化超时未拿到固定载荷，按不重跑原则原样保留并单列敏感性分析。",
        "- `r072`（T1 G7 rep 3）：模型路径拼写失误将 `index.html` 写入 `072/index.html`，按零干预原则记为缺失，对应 1 对 `B1_vs_G7` 作废。",
        "- `r015`（T5 B1 rep 1）：页面标题出现 `Visual Ocean · Desk Study 01` 品牌泄漏，按预登记第 7.2 节作废涉及其的 3 对成对比较，且不纳入 T5 三选一测试。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out-dir", default=str(EXP_DIR / "analysis"))
    ap.add_argument("--include-devs", action="store_true")
    args = ap.parse_args()

    db_path = Path(args.db)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res_main = analyze(db_path, exclude_devs=not args.include_devs, require_att_pass=True)
    res_no_r022 = analyze(db_path, exclude_devs=not args.include_devs, require_att_pass=True, exclude_runs={"r022"})
    res_all = analyze(db_path, exclude_devs=False, require_att_pass=False)
    phase3 = json.loads(PHASE3_AGG_PATH.read_text(encoding="utf-8"))

    bundle = {
        "primary_filtered": res_main,
        "sensitivity_no_r022": res_no_r022,
        "sensitivity_unfiltered": res_all,
    }
    (out_dir / "phase5_stats.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md = render_report_md(res_main, res_no_r022, phase3)
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"Wrote {out_dir / 'phase5_stats.json'} and {out_dir / 'REPORT.md'}")
    print("Decisions:", json.dumps(res_main["decisions"], ensure_ascii=False))


if __name__ == "__main__":
    main()
