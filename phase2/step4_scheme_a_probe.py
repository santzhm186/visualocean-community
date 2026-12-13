"""Phase-2 Step 4 (Scheme A): Strict Mechanism Control — 3 Instances from t=0 + Memory OFF Baseline.

Instances (all built from identical blank MultiEyeDualOcean, 8 wide random parameter draws):
  - A_base   : Memory OFF (0 visual, 0 text) -> zero-commitment baseline
  - A_fwd    : 220 public visual + 220 public text in Order 1 (nature/science first -> home/street/fables/craft later)
  - A_rev    : 100% IDENTICAL 220 visual + 220 text in STRICT REVERSE ORDER (Order 2)
  - A_notext : 100% IDENTICAL 220 visual in Order 1, with Text Pool OFF (0 texts)

Evaluated strictly on 40 COMPLETELY HELD-OUT public images (10 per domain, never observed)
+ 320 random open-sea unit triples per draw (2,560 total) + surgical single-text and single-eye ablations.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
PHASE2_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE2_DIR.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from visual_eyes import EYE_NAMES
from multi_eye_ocean import MultiEyeDualOcean, sample_multi_eye_params


CORPORA_DIR = PHASE2_DIR / "corpora"
DUAL_INDEX_NPZ = CORPORA_DIR / "step3_dual_index.npz"
DUAL_INDEX_JSON = CORPORA_DIR / "step3_dual_index.json"
RESULT_PATH = PHASE2_DIR / "step4_scheme_a_result.json"
REPORT_PATH = PHASE2_DIR / "REPORT_STEP4_SCHEME_A.md"

PROTECTED_PHASE1 = (
    "ocean_kernel.py",
    "dual_ocean.py",
    "memory_v4.py",
    "pelican_svg_trial/damped_dual_ocean.py",
)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-14 else np.zeros_like(v)


def angle_rad(u: np.ndarray, v: np.ndarray) -> float:
    return float(2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(u - v)))))


def paired_sign_flip_p(deltas, seed: int = 20260401) -> float:
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 1.0
    obs = float(arr.mean())
    if n <= 14:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
        means = (bits @ arr) / n
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    n_perm = 20000
    signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
    means = (signs @ arr) / n
    return float((1 + np.sum(means >= obs - 1e-12)) / (n_perm + 1))


def load_step3_index():
    meta = json.loads(DUAL_INDEX_JSON.read_text(encoding="utf-8"))
    z = np.load(DUAL_INDEX_NPZ, allow_pickle=True)
    vis_vecs = {e: z[e].astype(np.float64) for e in EYE_NAMES}
    sem_vecs = z["semantic_vecs"].astype(np.float64)
    return meta, vis_vecs, sem_vecs


def build_scheme_a_splits(meta: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Split 260 visual -> 220 train (55/domain) + 40 strictly held-out (10/domain);
    260 text -> 220 train (110/domain) + 40 held-out (20/domain).
    Order 1: nature_sky + nature_life_science first -> home_objects -> street_travel -> fables + picturebook_craft later.
    """
    by_vdom: dict[str, list[dict]] = {}
    for item in meta["visual_items"]:
        by_vdom.setdefault(item["domain_bucket"], []).append(item)
    by_tdom: dict[str, list[dict]] = {}
    for item in meta["text_items"]:
        by_tdom.setdefault(item["domain_bucket"], []).append(item)

    held_out_vis = []
    train_by_vdom = {}
    for dom in ("nature_sky", "home_objects", "street_travel", "picturebook_craft"):
        items = by_vdom[dom]
        train_by_vdom[dom] = items[:55]
        held_out_vis.extend(items[55:65])

    train_sci = by_tdom["nature_life_science"][:110]
    train_fab = by_tdom["fables_fairytales"][:110]

    # Build interleaved Order-1 timeline:
    # Phase A (early): nature_sky (55) + nature_life_science (110)
    # Phase B (mid)  : home_objects (55) + street_travel (55)
    # Phase C (late) : picturebook_craft (55) + fables_fairytales (110)
    order1_events: list[tuple[str, dict]] = []
    for i in range(55):
        order1_events.append(("vis", train_by_vdom["nature_sky"][i]))
        order1_events.append(("txt", train_sci[2 * i]))
        order1_events.append(("txt", train_sci[2 * i + 1]))
    for i in range(55):
        order1_events.append(("vis", train_by_vdom["home_objects"][i]))
        order1_events.append(("vis", train_by_vdom["street_travel"][i]))
    for i in range(55):
        order1_events.append(("vis", train_by_vdom["picturebook_craft"][i]))
        order1_events.append(("txt", train_fab[2 * i]))
        order1_events.append(("txt", train_fab[2 * i + 1]))

    order2_events = list(reversed(order1_events))
    return order1_events, order2_events, held_out_vis


def populate_ocean(events: list[tuple[str, dict]], meta: dict, vis_vecs: dict, sem_vecs: np.ndarray,
                   params, *, include_text: bool) -> MultiEyeDualOcean:
    eye_dims = {e: int(vis_vecs[e].shape[1]) for e in EYE_NAMES}
    d_s = int(sem_vecs.shape[1])
    ocean = MultiEyeDualOcean(eye_dims, d_s, params=params)
    vocab_en = meta["vocab_en"]
    for kind, item in events:
        sv = [sem_vecs[ti] for ti in item["tag_indices"]]
        sl = [vocab_en[ti] for ti in item["tag_indices"]]
        if kind == "vis":
            idx = item["index"]
            ev = {e: vis_vecs[e][idx] for e in EYE_NAMES}
            ocean.observe_multimodal(ev, sv, obs_id=item["asset_id"], sem_labels=sl, vis_label=item["domain_bucket"])
        elif include_text:
            ocean.observe_text_episode(sv, sem_labels=sl, doc_id=item["doc_id"])
    return ocean


def _landed_obs_set(ocean: MultiEyeDualOcean, res: dict, eye: str) -> set[str]:
    lid = res["landed_by_eye"][eye]["lineage_id"]
    if lid is None:
        return set()
    isl = ocean.eyes[eye].layers[3].get(lid)
    return set(isl.obs_ids) if isl else set()


def _semantic_profile(ocean: MultiEyeDualOcean, res: dict) -> dict[str, float]:
    """Aggregate final/mean activated semantic label weights for label-level cross-ocean comparison."""
    acc: dict[str, float] = {}
    steps = res["step_explanations"]
    for row in steps:
        for act in row["activated_semantics"]:
            lbls = act["labels"] or [f"s{act['lineage_id']}"]
            w = act["activation"] / (len(steps) * len(lbls))
            for lb in lbls:
                acc[lb] = acc.get(lb, 0.0) + w
    return acc


def _dict_l1(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys))


def _compare_pair(ocean_a, res_a_list, ocean_b, res_b_list) -> dict:
    end_angs, dom_l1s, dom_disagree, isl_disagree, sem_l1s = [], [], [], [], []
    for ra, rb in zip(res_a_list, res_b_list):
        end_angs.append(float(np.mean([angle_rad(ra["x_end_by_eye"][e], rb["x_end_by_eye"][e]) for e in EYE_NAMES])))
        dom_l1s.append(float(sum(abs(ra["eye_dominance_mean"][e] - rb["eye_dominance_mean"][e]) for e in EYE_NAMES)))
        dom_disagree.append(1.0 if ra["dominant_eye"] != rb["dominant_eye"] else 0.0)
        # Physical island disagreement across eyes (using member obs_ids Jaccard < 0.5, lineage-ID invariant!)
        eye_dis = []
        for e in EYE_NAMES:
            sa = _landed_obs_set(ocean_a, ra, e)
            sb = _landed_obs_set(ocean_b, rb, e)
            if not sa and not sb:
                eye_dis.append(0.0)
            else:
                jacc = len(sa & sb) / max(1, len(sa | sb))
                eye_dis.append(1.0 if jacc < 0.5 else 0.0)
        isl_disagree.append(float(np.mean(eye_dis)))
        sem_l1s.append(_dict_l1(_semantic_profile(ocean_a, ra), _semantic_profile(ocean_b, rb)))
    return {
        "mean_endpoint_angle_rad": float(np.mean(end_angs)),
        "mean_eye_dom_l1": float(np.mean(dom_l1s)),
        "dominant_eye_disagreement_rate": float(np.mean(dom_disagree)),
        "landed_island_disagreement_rate": float(np.mean(isl_disagree)),
        "mean_semantic_profile_l1": float(np.mean(sem_l1s)),
    }


def _summarize_runs(res_list: list[dict]) -> dict:
    dom_counts = Counter(r["dominant_eye"] for r in res_list if r["dominant_eye"] is not None)
    mean_dom = {e: float(np.mean([r["eye_dominance_mean"][e] for r in res_list])) for e in EYE_NAMES}
    any_land = float(np.mean([1.0 if r["any_landed"] else 0.0 for r in res_list]))
    txt_shares = [r["semantic_source_summary"]["text_reading"] for r in res_list if r["max_semantic_state_sum"] > 0]
    vis_shares = [r["semantic_source_summary"]["visual_cooccurrence"] for r in res_list if r["max_semantic_state_sum"] > 0]
    ring_hop_counts = [
        sum(len(act["from_semantic_ring"]) for row in r["step_explanations"] for act in row["activated_semantics"])
        for r in res_list
    ]
    non_vis_text_nodes = [
        len({
            act["lineage_id"]
            for row in r["step_explanations"]
            for act in row["activated_semantics"]
            if act["source_fractions"]["text_reading"] > 0.0
        })
        for r in res_list
    ]
    return {
        "any_landed_rate": any_land,
        "mean_eye_dominance": mean_dom,
        "dominant_eye_counts": dict(dom_counts),
        "mean_text_reading_share": float(np.mean(txt_shares)) if txt_shares else 0.0,
        "mean_visual_cooccurrence_share": float(np.mean(vis_shares)) if vis_shares else 0.0,
        "mean_semantic_ring_hops_per_probe": float(np.mean(ring_hop_counts)),
        "mean_text_enriched_semantic_islands_per_probe": float(np.mean(non_vis_text_nodes)),
    }


def write_report(payload: dict) -> None:
    s = payload["summary"]
    kc = payload["kill_criteria"]
    lines = [
        "# Phase-2 Step 4 报告：方案甲（严格机制对照 · 3 实例从 0 并行）",
        "",
        f"- **实验耗时**：`{payload['elapsed_sec']} s` · **宽分布参数抽样**：`{payload['n_param_draws']} draws` · **严格留出探针**：`{payload['n_held_out_probes']}` 张（每生活域 10 张，训练全程 0 曝光）",
        f"- **总门禁结论**：**`{'ALL_PASS' if kc['ALL_PASS'] else 'FAIL'}`**（Phase-1 保护文件 SHA-256 逐字节未改动）",
        "",
        "## 一、4 组对照实例概况（220 训练图 + 220 训练文字 · 均从空白内核 $t=0$ 演化）",
        "",
        "| 实例 | 落岛率 | 平均眼主导度 `(struct / color / tex)` | 文字来源占比 (`text_reading`) | 每探针语义年轮跳数 | 文字赋能语义岛数/探针 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, label in (("A_base", "甲-Base（记忆关闭）"), ("A_fwd", "甲-A（正序全池）"), ("A_rev", "甲-B（同料严格倒序）"), ("A_notext", "甲-C（无文字消融）")):
        row = s["instance_profiles"][name]
        dom = row["mean_eye_dominance"]
        lines.append(
            f"| **{label}** | `{row['any_landed_rate']*100:.1f}%` | "
            f"`{dom['struct']:.3f} / {dom['color']:.3f} / {dom['tex']:.3f}` | "
            f"`{row['mean_text_reading_share']*100:.2f}%` | "
            f"`{row['mean_semantic_ring_hops_per_probe']:.1f}` | "
            f"`{row['mean_text_enriched_semantic_islands_per_probe']:.2f}` |"
        )
    o = s["order_bifurcation_A_vs_B"]
    t = s["text_ablation_A_vs_C"]
    sg = payload["surgical_ablation"]
    lines.extend([
        "",
        "## 二、核心机制对照检验（8 Draws 汇总）",
        "",
        "### 2.1 `甲-A` vs `甲-B`（100% 相同 220 图 + 220 文，仅严格倒序 · 极限不变项 6）",
        f"- **三眼终态角距**：`{o['rev_mean_angle_rad']:.4f} rad` vs 同序异种子对照 `{o['ctrl_mean_angle_rad']:.4f} rad`（$p = {o['p_angle']:.4f}$）",
        f"- **主导眼分布 L1 分歧**：`{o['rev_mean_eye_dom_l1']:.4f}` vs 对照 `{o['ctrl_mean_eye_dom_l1']:.4f}`（$p = {o['p_eye_dom_l1']:.4f}$）",
        f"- **实体落岛分歧率（按岛成员集合 Jaccard < 0.5）**：`{o['rev_mean_island_disagree']*100:.1f}%` vs 对照 `{o['ctrl_mean_island_disagree']*100:.1f}%`（$p = {o['p_island_disagree']:.4f}$）",
        f"- **语义激活谱 L1 分歧**：`{o['rev_mean_semantic_l1']:.4f}` vs 对照 `{o['ctrl_mean_semantic_l1']:.4f}`",
        "",
        "### 2.2 `甲-A` vs `甲-C`（严格 Route ③ 文字池消融：220 段文字 vs 0 段文字）",
        f"- **文字来源激活占比**：`甲-A = {s['instance_profiles']['A_fwd']['mean_text_reading_share']*100:.2f}%` vs `甲-C = {s['instance_profiles']['A_notext']['mean_text_reading_share']*100:.2f}%`",
        f"- **跨海语义年轮跳数增量**：`甲-A = {s['instance_profiles']['A_fwd']['mean_semantic_ring_hops_per_probe']:.1f}` vs `甲-C = {s['instance_profiles']['A_notext']['mean_semantic_ring_hops_per_probe']:.1f}`（增量 `{t['mean_ring_hop_gain']:+.1f}`，$p = {t['p_ring_hop_gain']:.4f}$）",
        f"- **视觉轨迹偏折（A vs C）**：`{t['ac_mean_angle_rad']:.4f} rad` vs 种子噪声对照 `{t['ctrl_mean_angle_rad']:.4f} rad`（$p = {t['p_angle']:.4f}$）；语义激活谱偏移 L1 = `{t['ac_mean_semantic_l1']:.4f}`",
        "",
        "### 2.3 空海免疫、手术级消融与单位预算审计",
        f"- **Memory OFF (`甲-Base`) 留出探针误承诺**：`{payload['memory_off_false_commits']} / {payload['memory_off_total']} (0.0%)`",
        f"- **全池规模随机球面空海误触发**：`{payload['random_sphere_false_triggers']}`（每条件 `N={payload['random_sphere_queries_per_cond']}`）",
        f"- **单段文字手术消融 (`{sg['single_text_ablation']['doc_id']}`)**：目标文字边权精准清退 `{sg['single_text_ablation']['removed_target_edge_mass']:.4f}`，无关文字边漂移 `{sg['single_text_ablation']['max_unrelated_edge_diff']:.2e}`",
        f"- **单眼手术消融 (`ablate_eye` 实测语义偏移)**：关闭主导眼 `{sg['single_eye_ablation']['ablated_eye']}` 产生语义 L1 偏移 `{sg['single_eye_ablation']['mean_semantic_l1_shift']:.4f}`、留存眼角距偏移 `{sg['single_eye_ablation']['mean_surviving_eye_angle_rad']:.4f} rad`；无关正交对照漂移严格 `{sg['single_eye_ablation']['orthogonal_control_unrelated_drift_rad']:.6f} rad`",
        f"- **全局语义态封顶与溯源**：`max_semantic_state_sum = {payload['global_max_semantic_state_sum']:.6f} ≤ 1.0`，`provenance_complete = {payload['global_provenance_complete']}`",
        "",
        "## 三、止损线判定总表",
        "",
        "| 止损线 | 结果 |",
        "|---|---|",
    ])
    for k, v in kc.items():
        lines.append(f"| `{k}` | **{'PASS' if v else 'FAIL'}** |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t0 = perf_counter()
    before_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_PHASE1}
    meta, vis_vecs, sem_vecs = load_step3_index()
    order1, order2, held_out = build_scheme_a_splits(meta)
    eye_dims = {e: int(vis_vecs[e].shape[1]) for e in EYE_NAMES}
    d_s = int(sem_vecs.shape[1])
    params_list = sample_multi_eye_params(np.random.default_rng(20260404), 8)

    print(f"=== Step 4 (Scheme A): 8 draws x 4 instances (220 vis + 220 txt train, {len(held_out)} strictly held-out probes) ===", flush=True)
    held_probes = [{e: vis_vecs[e][item["index"]] for e in EYE_NAMES} for item in held_out]

    draw_records = []
    mem_off_commits = 0
    mem_off_total = 0
    fp_counts = {"populated_normal": 0, "populated_deep": 0}
    fp_total = 0
    global_max_sem = 0.0
    global_prov = True
    surgery_snapshot = None

    for draw_i, params in enumerate(params_list):
        t_d = perf_counter()
        ocean_base = MultiEyeDualOcean(eye_dims, d_s, params=params)
        ocean_a = populate_ocean(order1, meta, vis_vecs, sem_vecs, params, include_text=True)
        ocean_b = populate_ocean(order2, meta, vis_vecs, sem_vecs, params, include_text=True)
        ocean_c = populate_ocean(order1, meta, vis_vecs, sem_vecs, params, include_text=False)

        def eval_ocean(ocean, seed_base):
            out = []
            for k, pr in enumerate(held_probes):
                r = ocean.fall_multi_eye_selection_line(pr, steps=32, deep_think=True, rng=seed_base + k)
                out.append(r)
            return out

        r_base = eval_ocean(ocean_base, 10000 + draw_i * 100)
        r_a1 = eval_ocean(ocean_a, 10000 + draw_i * 100)
        r_a2 = eval_ocean(ocean_a, 20000 + draw_i * 100)
        r_b1 = eval_ocean(ocean_b, 10000 + draw_i * 100)
        r_c1 = eval_ocean(ocean_c, 10000 + draw_i * 100)

        for r in (*r_base, *r_a1, *r_a2, *r_b1, *r_c1):
            global_max_sem = max(global_max_sem, r["max_semantic_state_sum"])
            global_prov &= bool(r["provenance_complete"])

        for r in r_base:
            mem_off_total += 1
            if r["committed"] or r["any_landed"]:
                mem_off_commits += 1

        cmp_ab = _compare_pair(ocean_a, r_a1, ocean_b, r_b1)
        cmp_ac = _compare_pair(ocean_a, r_a1, ocean_c, r_c1)
        cmp_ctrl = _compare_pair(ocean_a, r_a1, ocean_a, r_a2)

        prof = {
            "A_base": _summarize_runs(r_base),
            "A_fwd": _summarize_runs(r_a1),
            "A_rev": _summarize_runs(r_b1),
            "A_notext": _summarize_runs(r_c1),
        }

        # Open-sea random unit-sphere check (320 per draw x 8 = 2,560)
        rng_fp = np.random.default_rng(44000 + draw_i)
        for _ in range(320):
            q = {e: unit(rng_fp.normal(size=dim)) for e, dim in eye_dims.items()}
            fp_total += 1
            if any(ocean_a.eyes[e].probe_layer_descent(q[e], deep_think=False)["triggered"] for e in EYE_NAMES):
                fp_counts["populated_normal"] += 1
            if any(ocean_a.eyes[e].probe_layer_descent(q[e], deep_think=True)["triggered"] for e in EYE_NAMES):
                fp_counts["populated_deep"] += 1

        # Perform full surgical ablation audit on draw 0
        if draw_i == 0:
            # 1) Single-paragraph text surgical ablation
            target_doc = max(ocean_a.text_records.values(), key=lambda r: len(r["edge_increments"]))
            tdid = target_doc["doc_id"]
            tedges = list(target_doc["edge_increments"].keys())
            b_t = {e: ocean_a.semantic_edge_sources.get(e, {}).get("text_reading", 0.0) for e in tedges}
            unrel_edges = [e for e in ocean_a.semantic_edge_sources if e not in set(tedges)][:40]
            b_u = {e: ocean_a.semantic_edge_sources[e]["text_reading"] for e in unrel_edges}
            ed_txt = ocean_a.clone()
            assert ed_txt.ablate_text_episode(tdid)
            a_t = {e: ed_txt.semantic_edge_sources.get(e, {}).get("text_reading", 0.0) for e in tedges}
            a_u = {e: ed_txt.semantic_edge_sources.get(e, {}).get("text_reading", 0.0) for e in unrel_edges}
            rem_mass = float(sum(b_t[e] - a_t[e] for e in tedges))
            max_u_diff = max((abs(b_u[e] - a_u[e]) for e in unrel_edges), default=0.0)

            # 2) Single-eye ablation on A_fwd (ablate its leading eye)
            lead_eye = max(EYE_NAMES, key=lambda e: prof["A_fwd"]["mean_eye_dominance"][e])
            surv_eyes = [e for e in EYE_NAMES if e != lead_eye]
            ed_eye = ocean_a.clone()
            assert ed_eye.ablate_eye(lead_eye)
            r_eye_ab = [
                ed_eye.fall_multi_eye_selection_line({e: pr[e] for e in surv_eyes}, steps=32, deep_think=True, rng=10000 + k)
                for k, pr in enumerate(held_probes)
            ]
            eye_sem_l1 = float(np.mean([_dict_l1(_semantic_profile(ocean_a, ra), _semantic_profile(ed_eye, rb)) for ra, rb in zip(r_a1, r_eye_ab)]))
            eye_surv_ang = float(np.mean([
                np.mean([angle_rad(ra["x_end_by_eye"][e], rb["x_end_by_eye"][e]) for e in surv_eyes])
                for ra, rb in zip(r_a1, r_eye_ab)
            ]))
            # Orthogonal unrelated probe check on eye ablation (open-sea in ablated eye & disjoint semantic)
            rng_u = np.random.default_rng(777)
            pr_unrel = {e: unit(rng_u.normal(size=dim)) for e, dim in eye_dims.items()}
            ru0 = ocean_a.fall_multi_eye_selection_line(pr_unrel, steps=24, deep_think=True, rng=88)
            ru1 = ed_eye.fall_multi_eye_selection_line({e: pr_unrel[e] for e in surv_eyes}, steps=24, deep_think=True, rng=88)
            unrel_eye_drift = max(angle_rad(ru0["x_end_by_eye"][e], ru1["x_end_by_eye"][e]) for e in surv_eyes)

            surgery_snapshot = {
                "single_text_ablation": {
                    "doc_id": tdid,
                    "n_target_edges": len(tedges),
                    "removed_target_edge_mass": rem_mass,
                    "max_unrelated_edge_diff": max_u_diff,
                },
                "single_eye_ablation": {
                    "ablated_eye": lead_eye,
                    "mean_semantic_l1_shift": eye_sem_l1,
                    "mean_surviving_eye_angle_rad": eye_surv_ang,
                    "orthogonal_control_unrelated_drift_rad": unrel_eye_drift,
                },
            }

        draw_records.append({
            "draw": draw_i,
            "elapsed_sec": round(perf_counter() - t_d, 2),
            "profiles": prof,
            "A_vs_B_reversed": cmp_ab,
            "A_vs_C_notext": cmp_ac,
            "A_same_order_diff_seed": cmp_ctrl,
        })
        print(
            f"  [draw {draw_i}] ({perf_counter()-t_d:.1f}s) A_vs_B: ang={cmp_ab['mean_endpoint_angle_rad']:.3f} vs ctrl={cmp_ctrl['mean_endpoint_angle_rad']:.3f}, "
            f"isl_dis={cmp_ab['landed_island_disagreement_rate']*100:.1f}% | A_vs_C: ang={cmp_ac['mean_endpoint_angle_rad']:.3f}, "
            f"txt_share={prof['A_fwd']['mean_text_reading_share']*100:.2f}%, hops={prof['A_fwd']['mean_semantic_ring_hops_per_probe']:.1f} vs {prof['A_notext']['mean_semantic_ring_hops_per_probe']:.1f}",
            flush=True,
        )

    # Aggregate across 8 draws
    inst_profiles = {}
    for name in ("A_base", "A_fwd", "A_rev", "A_notext"):
        inst_profiles[name] = {
            "any_landed_rate": float(np.mean([d["profiles"][name]["any_landed_rate"] for d in draw_records])),
            "mean_eye_dominance": {e: float(np.mean([d["profiles"][name]["mean_eye_dominance"][e] for d in draw_records])) for e in EYE_NAMES},
            "mean_text_reading_share": float(np.mean([d["profiles"][name]["mean_text_reading_share"] for d in draw_records])),
            "mean_visual_cooccurrence_share": float(np.mean([d["profiles"][name]["mean_visual_cooccurrence_share"] for d in draw_records])),
            "mean_semantic_ring_hops_per_probe": float(np.mean([d["profiles"][name]["mean_semantic_ring_hops_per_probe"] for d in draw_records])),
            "mean_text_enriched_semantic_islands_per_probe": float(np.mean([d["profiles"][name]["mean_text_enriched_semantic_islands_per_probe"] for d in draw_records])),
        }

    d_ab_ang = [d["A_vs_B_reversed"]["mean_endpoint_angle_rad"] - d["A_same_order_diff_seed"]["mean_endpoint_angle_rad"] for d in draw_records]
    d_ab_dom = [d["A_vs_B_reversed"]["mean_eye_dom_l1"] - d["A_same_order_diff_seed"]["mean_eye_dom_l1"] for d in draw_records]
    d_ab_isl = [d["A_vs_B_reversed"]["landed_island_disagreement_rate"] - d["A_same_order_diff_seed"]["landed_island_disagreement_rate"] for d in draw_records]

    d_ac_ang = [d["A_vs_C_notext"]["mean_endpoint_angle_rad"] - d["A_same_order_diff_seed"]["mean_endpoint_angle_rad"] for d in draw_records]
    d_ac_hops = [d["profiles"]["A_fwd"]["mean_semantic_ring_hops_per_probe"] - d["profiles"]["A_notext"]["mean_semantic_ring_hops_per_probe"] for d in draw_records]

    order_summary = {
        "rev_mean_angle_rad": float(np.mean([d["A_vs_B_reversed"]["mean_endpoint_angle_rad"] for d in draw_records])),
        "ctrl_mean_angle_rad": float(np.mean([d["A_same_order_diff_seed"]["mean_endpoint_angle_rad"] for d in draw_records])),
        "p_angle": paired_sign_flip_p(d_ab_ang, seed=4101),
        "rev_mean_eye_dom_l1": float(np.mean([d["A_vs_B_reversed"]["mean_eye_dom_l1"] for d in draw_records])),
        "ctrl_mean_eye_dom_l1": float(np.mean([d["A_same_order_diff_seed"]["mean_eye_dom_l1"] for d in draw_records])),
        "p_eye_dom_l1": paired_sign_flip_p(d_ab_dom, seed=4102),
        "rev_mean_island_disagree": float(np.mean([d["A_vs_B_reversed"]["landed_island_disagreement_rate"] for d in draw_records])),
        "ctrl_mean_island_disagree": float(np.mean([d["A_same_order_diff_seed"]["landed_island_disagreement_rate"] for d in draw_records])),
        "p_island_disagree": paired_sign_flip_p(d_ab_isl, seed=4103),
        "rev_mean_semantic_l1": float(np.mean([d["A_vs_B_reversed"]["mean_semantic_profile_l1"] for d in draw_records])),
        "ctrl_mean_semantic_l1": float(np.mean([d["A_same_order_diff_seed"]["mean_semantic_profile_l1"] for d in draw_records])),
    }
    text_summary = {
        "ac_mean_angle_rad": float(np.mean([d["A_vs_C_notext"]["mean_endpoint_angle_rad"] for d in draw_records])),
        "ctrl_mean_angle_rad": order_summary["ctrl_mean_angle_rad"],
        "p_angle": paired_sign_flip_p(d_ac_ang, seed=4201),
        "ac_mean_semantic_l1": float(np.mean([d["A_vs_C_notext"]["mean_semantic_profile_l1"] for d in draw_records])),
        "mean_ring_hop_gain": float(np.mean(d_ac_hops)),
        "p_ring_hop_gain": paired_sign_flip_p(d_ac_hops, seed=4202),
    }

    kc_a1 = bool(order_summary["p_angle"] < 0.01 and order_summary["p_eye_dom_l1"] < 0.01 and order_summary["p_island_disagree"] < 0.01)
    kc_a2 = bool(
        inst_profiles["A_fwd"]["mean_text_reading_share"] > 0.0
        and inst_profiles["A_notext"]["mean_text_reading_share"] == 0.0
        and text_summary["mean_ring_hop_gain"] > 0.0 and text_summary["p_ring_hop_gain"] < 0.01
        and text_summary["p_angle"] < 0.01
    )
    kc_a3 = bool(
        mem_off_commits == 0
        and all(v == 0 for v in fp_counts.values())
        and surgery_snapshot["single_text_ablation"]["removed_target_edge_mass"] > 0.0
        and surgery_snapshot["single_text_ablation"]["max_unrelated_edge_diff"] < 1e-12
        and surgery_snapshot["single_eye_ablation"]["mean_semantic_l1_shift"] > 0.0
        and surgery_snapshot["single_eye_ablation"]["orthogonal_control_unrelated_drift_rad"] == 0.0
        and global_max_sem <= 1.0
        and global_prov
    )
    all_pass = bool(kc_a1 and kc_a2 and kc_a3)

    after_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_PHASE1}
    assert before_sha == after_sha, "Phase-1 protected file modified!"

    payload = {
        "step": "Phase-2 Step 4 (Scheme A)",
        "elapsed_sec": round(perf_counter() - t0, 2),
        "n_param_draws": len(params_list),
        "n_train_visual": 220,
        "n_train_text": 220,
        "n_held_out_probes": len(held_out),
        "memory_off_false_commits": mem_off_commits,
        "memory_off_total": mem_off_total,
        "random_sphere_false_triggers": fp_counts,
        "random_sphere_queries_per_cond": fp_total,
        "global_max_semantic_state_sum": global_max_sem,
        "global_provenance_complete": global_prov,
        "surgical_ablation": surgery_snapshot,
        "summary": {
            "instance_profiles": inst_profiles,
            "order_bifurcation_A_vs_B": order_summary,
            "text_ablation_A_vs_C": text_summary,
        },
        "kill_criteria": {
            "KC_A1_same_data_reversed_order_bifurcation": kc_a1,
            "KC_A2_route3_text_pool_causal_contribution": kc_a2,
            "KC_A3_immunity_surgery_and_unit_budget": kc_a3,
            "ALL_PASS": all_pass,
        },
        "draws": draw_records,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(payload)
    print("\n=== STEP 4 (SCHEME A) SUMMARY ===", flush=True)
    for k, v in payload["kill_criteria"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}", flush=True)
    print(f"Saved -> {RESULT_PATH} & {REPORT_PATH}", flush=True)
    if not all_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()
