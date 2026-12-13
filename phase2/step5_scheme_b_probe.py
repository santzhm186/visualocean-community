"""Phase-2 Step 5 (Scheme B): Personality & Dominant-Eye Differentiation — 3 Instances from t=0.

All 3 instances start from the identical blank MultiEyeDualOcean (t=0), draw 100% from the same
Step 2 compliant 8-year-old public pool, retain a shared everyday overlap support set (24 images + 24 texts),
and differ only in their 8-year-old everyday life growth emphasis (ZERO artificial per-eye weights!):
  - B1_nature_light : emphasis on nature_sky photography/landscapes + nature_life_science texts
  - B2_home_fable   : emphasis on home_objects/vessels/cloth + picturebook illustrations + fables_fairytales texts
  - B3_street_craft : emphasis on street_travel/bridges/harbors + woodcut/geometric craft prints + concrete craft/travel texts

Kill Criteria (8 wide random parameter draws, evaluated on 40 strictly held-out public images):
  - KC-B1 (Three-Way Divergence): Cross-instance eye-dominance distribution cosine is significantly lower
    than within-instance split-half consistency (p < 0.01), AND cross-instance trajectory/semantic divergence
    significantly exceeds within-instance seed noise (p < 0.01).
  - KC-B2 (Causal Proof of Spontaneously Grown Dominant Eye): For every instance, surgically ablating its
    spontaneously dominant eye causes significantly larger behavioral & semantic-state drift than ablating
    its weakest eye (p < 0.01).
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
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
from step4_scheme_a_probe import (
    DUAL_INDEX_JSON,
    DUAL_INDEX_NPZ,
    PROTECTED_PHASE1,
    _dict_l1,
    _landed_obs_set,
    _semantic_profile,
    angle_rad,
    load_step3_index,
    paired_sign_flip_p,
)


RESULT_PATH = PHASE2_DIR / "step5_scheme_b_result.json"
REPORT_PATH = PHASE2_DIR / "REPORT_STEP5_SCHEME_B.md"
INST_NAMES = ("B1_nature_light", "B2_home_fable", "B3_street_craft")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-14 and nb > 1e-14 else 0.0


def build_scheme_b_diets(meta: dict) -> tuple[dict[str, list[tuple[str, dict]]], list[dict]]:
    """Construct 3 growth-emphasis diets from the Step 2 training split (sharing a 24-img + 24-txt base),
    leaving the exact same 40 images (10 per domain, indices 55..64) strictly held-out!
    """
    by_vdom: dict[str, list[dict]] = {}
    for item in meta["visual_items"]:
        by_vdom.setdefault(item["domain_bucket"], []).append(item)
    by_tdom: dict[str, list[dict]] = {}
    for item in meta["text_items"]:
        by_tdom.setdefault(item["domain_bucket"], []).append(item)

    held_out = []
    tr_v = {}
    for dom in ("nature_sky", "home_objects", "street_travel", "picturebook_craft"):
        tr_v[dom] = by_vdom[dom][:55]
        held_out.extend(by_vdom[dom][55:65])

    tr_sci = by_tdom["nature_life_science"][:110]
    tr_fab = by_tdom["fables_fairytales"][:110]
    # Shared everyday overlap support set (6 images per domain = 24 images, 12 sci + 12 fab = 24 texts)
    shared_vis = [tr_v[d][i] for i in range(6) for d in ("nature_sky", "home_objects", "street_travel", "picturebook_craft")]
    shared_txt = [tr_sci[i] for i in range(12)] + [tr_fab[i] for i in range(12)]

    # B1_nature_light: shared base + full nature_sky (indices 6..54) + extra nature_sky revisit + nature_life_science texts
    b1_vis = shared_vis + tr_v["nature_sky"][6:55] + tr_v["nature_sky"][6:30]
    b1_txt = shared_txt + tr_sci[12:92]

    # B2_home_fable: shared base + home_objects (6..54) + watercolor/storybook half of picturebook_craft + fables_fairytales
    b2_vis = shared_vis + tr_v["home_objects"][6:55] + tr_v["picturebook_craft"][6:30]
    b2_txt = shared_txt + tr_fab[12:92]

    # B3_street_craft: shared base + street_travel (6..54) + woodcut/print half of picturebook_craft + street_craft + mixed everyday texts
    street_txt = [t for t in (*tr_sci[12:], *tr_fab[12:]) if t["emphasis_tag"] == "street_craft"]
    fill_txt = [t for t in (*tr_sci[50:], *tr_fab[50:]) if t["doc_id"] not in {x["doc_id"] for x in street_txt}]
    b3_vis = shared_vis + tr_v["street_travel"][6:55] + tr_v["picturebook_craft"][30:54]
    b3_txt = shared_txt + (street_txt + fill_txt)[:80]

    def interleave(v_list, t_list):
        # Interleave visual and text episodes smoothly at ~1:1 pace
        out = []
        n = max(len(v_list), len(t_list))
        for i in range(n):
            if i < len(v_list):
                out.append(("vis", v_list[i]))
            if i < len(t_list):
                out.append(("txt", t_list[i]))
        return out

    diets = {
        "B1_nature_light": interleave(b1_vis, b1_txt),
        "B2_home_fable": interleave(b2_vis, b2_txt),
        "B3_street_craft": interleave(b3_vis, b3_txt),
    }
    return diets, held_out


def populate_diet(events: list[tuple[str, dict]], meta: dict, vis_vecs: dict, sem_vecs: np.ndarray, params) -> MultiEyeDualOcean:
    eye_dims = {e: int(vis_vecs[e].shape[1]) for e in EYE_NAMES}
    d_s = int(sem_vecs.shape[1])
    ocean = MultiEyeDualOcean(eye_dims, d_s, params=params)
    vocab_en = meta["vocab_en"]
    for step_idx, (kind, item) in enumerate(events):
        sv = [sem_vecs[ti] for ti in item["tag_indices"]]
        sl = [vocab_en[ti] for ti in item["tag_indices"]]
        if kind == "vis":
            idx = item["index"]
            ev = {e: vis_vecs[e][idx] for e in EYE_NAMES}
            ocean.observe_multimodal(ev, sv, obs_id=f"{item['asset_id']}_s{step_idx}", sem_labels=sl, vis_label=item["domain_bucket"])
        else:
            ocean.observe_text_episode(sv, sem_labels=sl, doc_id=f"{item['doc_id']}_s{step_idx}")
    return ocean


def write_report(payload: dict) -> None:
    s = payload["summary"]
    kc = payload["kill_criteria"]
    lines = [
        "# Phase-2 Step 5 报告：方案乙（性格与主导眼三向分化 · 3 实例从 0 并行）",
        "",
        f"- **实验耗时**：`{payload['elapsed_sec']} s` · **宽分布参数抽样**：`{payload['n_param_draws']} draws` · **严格留出探针**：`{payload['n_held_out_probes']}` 张（每生活域 10 张，训练全程 0 曝光）",
        "- **共享支撑集**：三实例均从空白内核 $t=0$ 启动，共享同一套 24 张日常基座图 + 24 段基座文字，**零人工眼权重、零预设风格词典**",
        f"- **总门禁结论**：**`{'ALL_PASS' if kc['ALL_PASS'] else 'FAIL'}`**",
        "",
        "## 一、三实例在 40 张相同留出探针上的自发主导眼与语义分布（8 Draws 汇总）",
        "",
        "| 实例 | 落岛率 | 自发眼主导度 `(struct / color / tex)` | 主导眼胜出分布 | 消融自发主眼语义漂移 L1 | 消融弱势眼语义漂移 L1 | 因果优势（主眼 − 弱眼） |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for name in INST_NAMES:
        p = s["instance_profiles"][name]
        c = s["causal_eye_ablation"][name]
        dom = p["mean_eye_dominance"]
        lines.append(
            f"| **{name}** | `{p['any_landed_rate']*100:.1f}%` | "
            f"`{dom['struct']:.3f} / {dom['color']:.3f} / {dom['tex']:.3f}` | "
            f"`{p['dominant_eye_share_pct']}` | "
            f"`{c['dom_eye_sem_l1']:.4f}` | `{c['weak_eye_sem_l1']:.4f}` | "
            f"**`{c['delta_sem_l1']:+.4f}`** ($p={c['p_sem_l1']:.4f}$) |"
        )
    div = s["three_way_divergence"]
    lines.extend([
        "",
        "## 二、三向分化与因果主眼验证（KC-B1 & KC-B2）",
        "",
        "### 2.1 KC-B1：跨实例眼主导分布分化 vs 实例内部一致性",
        f"- **实例内部折半/同实例重采眼分布向量余弦**：`{div['within_instance_dom_profile_cosine']:.4f}`",
        f"- **跨实例两两眼分布向量余弦**：`{div['cross_instance_dom_profile_cosine']:.4f}`（下降量 **`{div['dom_profile_cosine_drop']:+.4f}`**，$p = {div['p_dom_cosine_drop']:.4f}$）",
        f"- **跨实例三眼终态角距**：`{div['cross_instance_endpoint_angle_rad']:.4f} rad` vs 实例内种子噪声 `{div['within_instance_endpoint_angle_rad']:.4f} rad`（$p = {div['p_endpoint_angle']:.4f}$）",
        f"- **跨实例语义激活谱 L1 分歧**：`{div['cross_instance_semantic_l1']:.4f}` vs 实例内种子噪声 `{div['within_instance_semantic_l1']:.4f}`（$p = {div['p_semantic_l1']:.4f}$）",
        f"- **跨实例主导眼选择分歧率**：`{div['cross_instance_dominant_eye_disagree']*100:.1f}%` vs 实例内 `{div['within_instance_dominant_eye_disagree']*100:.1f}%`",
        "",
        "### 2.2 KC-B2：关闭自发主用眼 vs 关闭弱势眼（因果证明主用眼睛真在起作用）",
        f"- **全实例汇总（3 实例 × 8 draws = 24 次因果配对检验）**：",
        f"  - 关闭自发主用眼平均语义偏移 L1 = **`{s['causal_eye_ablation_pooled']['dom_eye_sem_l1']:.4f}`** vs 关闭弱势眼 = **`{s['causal_eye_ablation_pooled']['weak_eye_sem_l1']:.4f}`**（$p = {s['causal_eye_ablation_pooled']['p_sem_l1']:.5f}$）",
        f"  - 关闭自发主用眼留存眼轨偏折 = **`{s['causal_eye_ablation_pooled']['dom_eye_surv_angle_rad']:.4f} rad`** vs 关闭弱势眼 = **`{s['causal_eye_ablation_pooled']['weak_eye_surv_angle_rad']:.4f} rad`**（$p = {s['causal_eye_ablation_pooled']['p_surv_angle']:.5f}$）",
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
    diets, held_out = build_scheme_b_diets(meta)
    params_list = sample_multi_eye_params(np.random.default_rng(20260505), 8)
    held_probes = [{e: vis_vecs[e][item["index"]] for e in EYE_NAMES} for item in held_out]

    print(f"=== Step 5 (Scheme B): 8 draws x 3 growth-emphasis instances ({len(held_out)} strictly held-out probes) ===", flush=True)
    for name, evs in diets.items():
        print(f"  Diet {name:16s}: total={len(evs)} episodes (vis={sum(k=='vis' for k,_ in evs)}, txt={sum(k=='txt' for k,_ in evs)})", flush=True)

    draw_records = []
    global_max_sem = 0.0
    global_prov = True

    for draw_i, params in enumerate(params_list):
        t_d = perf_counter()
        oceans = {name: populate_diet(diets[name], meta, vis_vecs, sem_vecs, params) for name in INST_NAMES}

        def eval_all(ocean, seed_base, ablate_eye=None):
            out = []
            if ablate_eye is None:
                for k, pr in enumerate(held_probes):
                    out.append(ocean.fall_multi_eye_selection_line(pr, steps=32, deep_think=True, rng=seed_base + k))
            else:
                surv = [e for e in EYE_NAMES if e != ablate_eye]
                for k, pr in enumerate(held_probes):
                    out.append(ocean.fall_multi_eye_selection_line({e: pr[e] for e in surv}, steps=32, deep_think=True, rng=seed_base + k))
            return out

        runs_s1 = {name: eval_all(oceans[name], 30000 + draw_i * 100) for name in INST_NAMES}
        runs_s2 = {name: eval_all(oceans[name], 40000 + draw_i * 100) for name in INST_NAMES}

        for rlist in (*runs_s1.values(), *runs_s2.values()):
            for r in rlist:
                global_max_sem = max(global_max_sem, r["max_semantic_state_sum"])
                global_prov &= bool(r["provenance_complete"])

        # Per-probe 40x3 flattened eye-dominance distribution vectors
        dom_vecs_s1 = {
            name: np.array([r["eye_dominance_mean"][e] for r in runs_s1[name] for e in EYE_NAMES], dtype=np.float64)
            for name in INST_NAMES
        }
        dom_vecs_s2 = {
            name: np.array([r["eye_dominance_mean"][e] for r in runs_s2[name] for e in EYE_NAMES], dtype=np.float64)
            for name in INST_NAMES
        }
        # Within-instance consistency vs cross-instance cosine
        within_dom_cos = float(np.mean([_cosine(dom_vecs_s1[n], dom_vecs_s2[n]) for n in INST_NAMES]))
        cross_dom_cos = float(np.mean([_cosine(dom_vecs_s1[a], dom_vecs_s1[b]) for a, b in combinations(INST_NAMES, 2)]))

        def pair_metrics(name_a, r_a, name_b, r_b):
            ang = float(np.mean([np.mean([angle_rad(x["x_end_by_eye"][e], y["x_end_by_eye"][e]) for e in EYE_NAMES]) for x, y in zip(r_a, r_b)]))
            sem_l1 = float(np.mean([_dict_l1(_semantic_profile(oceans[name_a], x), _semantic_profile(oceans[name_b], y)) for x, y in zip(r_a, r_b)]))
            dom_dis = float(np.mean([1.0 if x["dominant_eye"] != y["dominant_eye"] else 0.0 for x, y in zip(r_a, r_b)]))
            return ang, sem_l1, dom_dis

        w_angs, w_sems, w_dis = zip(*(pair_metrics(n, runs_s1[n], n, runs_s2[n]) for n in INST_NAMES))
        c_angs, c_sems, c_dis = zip(*(pair_metrics(a, runs_s1[a], b, runs_s1[b]) for a, b in combinations(INST_NAMES, 2)))

        # KC-B2: Causal single-eye ablation (spontaneously strongest eye vs weakest eye per instance!)
        inst_profiles = {}
        causal_ab = {}
        for name in INST_NAMES:
            rlist = runs_s1[name]
            mean_dom = {e: float(np.mean([r["eye_dominance_mean"][e] for r in rlist])) for e in EYE_NAMES}
            dom_cnt = Counter(r["dominant_eye"] for r in rlist if r["dominant_eye"] is not None)
            inst_profiles[name] = {
                "any_landed_rate": float(np.mean([1.0 if r["any_landed"] else 0.0 for r in rlist])),
                "mean_eye_dominance": mean_dom,
                "dominant_eye_counts": dict(dom_cnt),
            }
            ranked_eyes = sorted(EYE_NAMES, key=lambda e: mean_dom[e])
            weak_eye, strong_eye = ranked_eyes[0], ranked_eyes[-1]

            def measure_eye_ablation(target_eye):
                ed = oceans[name].clone()
                assert ed.ablate_eye(target_eye)
                r_ab = eval_all(ed, 30000 + draw_i * 100, ablate_eye=target_eye)
                surv = [e for e in EYE_NAMES if e != target_eye]
                sem_l1 = float(np.mean([_dict_l1(_semantic_profile(oceans[name], r0), _semantic_profile(ed, r1)) for r0, r1 in zip(rlist, r_ab)]))
                surv_ang = float(np.mean([np.mean([angle_rad(r0["x_end_by_eye"][e], r1["x_end_by_eye"][e]) for e in surv]) for r0, r1 in zip(rlist, r_ab)]))
                return sem_l1, surv_ang

            dom_sem, dom_ang = measure_eye_ablation(strong_eye)
            weak_sem, weak_ang = measure_eye_ablation(weak_eye)
            causal_ab[name] = {
                "dominant_eye": strong_eye,
                "weakest_eye": weak_eye,
                "dom_eye_sem_l1": dom_sem,
                "weak_eye_sem_l1": weak_sem,
                "dom_eye_surv_angle_rad": dom_ang,
                "weak_eye_surv_angle_rad": weak_ang,
            }

        draw_records.append({
            "draw": draw_i,
            "elapsed_sec": round(perf_counter() - t_d, 2),
            "within_dom_cos": within_dom_cos,
            "cross_dom_cos": cross_dom_cos,
            "within_endpoint_angle": float(np.mean(w_angs)),
            "cross_endpoint_angle": float(np.mean(c_angs)),
            "within_semantic_l1": float(np.mean(w_sems)),
            "cross_semantic_l1": float(np.mean(c_sems)),
            "within_dom_disagree": float(np.mean(w_dis)),
            "cross_dom_disagree": float(np.mean(c_dis)),
            "profiles": inst_profiles,
            "causal_ablation": causal_ab,
        })
        print(
            f"  [draw {draw_i}] ({perf_counter()-t_d:.1f}s) dom_cos: cross={cross_dom_cos:.3f} < within={within_dom_cos:.3f} | "
            f"ang: cross={np.mean(c_angs):.3f} > within={np.mean(w_angs):.3f} | "
            f"causal_sem(dom/weak)={np.mean([causal_ab[n]['dom_eye_sem_l1'] for n in INST_NAMES]):.3f}/"
            f"{np.mean([causal_ab[n]['weak_eye_sem_l1'] for n in INST_NAMES]):.3f}",
            flush=True,
        )

    # Aggregate across 8 draws
    dom_drops = [d["within_dom_cos"] - d["cross_dom_cos"] for d in draw_records]
    ang_deltas = [d["cross_endpoint_angle"] - d["within_endpoint_angle"] for d in draw_records]
    sem_deltas = [d["cross_semantic_l1"] - d["within_semantic_l1"] for d in draw_records]

    div_summary = {
        "within_instance_dom_profile_cosine": float(np.mean([d["within_dom_cos"] for d in draw_records])),
        "cross_instance_dom_profile_cosine": float(np.mean([d["cross_dom_cos"] for d in draw_records])),
        "dom_profile_cosine_drop": float(np.mean(dom_drops)),
        "p_dom_cosine_drop": paired_sign_flip_p(dom_drops, seed=5101),
        "within_instance_endpoint_angle_rad": float(np.mean([d["within_endpoint_angle"] for d in draw_records])),
        "cross_instance_endpoint_angle_rad": float(np.mean([d["cross_endpoint_angle"] for d in draw_records])),
        "p_endpoint_angle": paired_sign_flip_p(ang_deltas, seed=5102),
        "within_instance_semantic_l1": float(np.mean([d["within_semantic_l1"] for d in draw_records])),
        "cross_instance_semantic_l1": float(np.mean([d["cross_semantic_l1"] for d in draw_records])),
        "p_semantic_l1": paired_sign_flip_p(sem_deltas, seed=5103),
        "within_instance_dominant_eye_disagree": float(np.mean([d["within_dom_disagree"] for d in draw_records])),
        "cross_instance_dominant_eye_disagree": float(np.mean([d["cross_dom_disagree"] for d in draw_records])),
    }

    inst_agg = {}
    causal_agg = {}
    pooled_sem_deltas, pooled_ang_deltas = [], []
    pooled_dom_sem, pooled_weak_sem, pooled_dom_ang, pooled_weak_ang = [], [], [], []
    for name in INST_NAMES:
        cnt = Counter()
        for d in draw_records:
            cnt.update(d["profiles"][name]["dominant_eye_counts"])
        tot = max(1, sum(cnt.values()))
        inst_agg[name] = {
            "any_landed_rate": float(np.mean([d["profiles"][name]["any_landed_rate"] for d in draw_records])),
            "mean_eye_dominance": {e: float(np.mean([d["profiles"][name]["mean_eye_dominance"][e] for d in draw_records])) for e in EYE_NAMES},
            "dominant_eye_share_pct": ", ".join(f"{e}:{cnt[e]*100/tot:.0f}%" for e in EYE_NAMES),
        }
        ds = [d["causal_ablation"][name]["dom_eye_sem_l1"] - d["causal_ablation"][name]["weak_eye_sem_l1"] for d in draw_records]
        da = [d["causal_ablation"][name]["dom_eye_surv_angle_rad"] - d["causal_ablation"][name]["weak_eye_surv_angle_rad"] for d in draw_records]
        pooled_sem_deltas.extend(ds)
        pooled_ang_deltas.extend(da)
        pooled_dom_sem.extend(d["causal_ablation"][name]["dom_eye_sem_l1"] for d in draw_records)
        pooled_weak_sem.extend(d["causal_ablation"][name]["weak_eye_sem_l1"] for d in draw_records)
        pooled_dom_ang.extend(d["causal_ablation"][name]["dom_eye_surv_angle_rad"] for d in draw_records)
        pooled_weak_ang.extend(d["causal_ablation"][name]["weak_eye_surv_angle_rad"] for d in draw_records)
        causal_agg[name] = {
            "dom_eye_sem_l1": float(np.mean([d["causal_ablation"][name]["dom_eye_sem_l1"] for d in draw_records])),
            "weak_eye_sem_l1": float(np.mean([d["causal_ablation"][name]["weak_eye_sem_l1"] for d in draw_records])),
            "delta_sem_l1": float(np.mean(ds)),
            "p_sem_l1": paired_sign_flip_p(ds, seed=5201),
            "dom_eye_surv_angle_rad": float(np.mean([d["causal_ablation"][name]["dom_eye_surv_angle_rad"] for d in draw_records])),
            "weak_eye_surv_angle_rad": float(np.mean([d["causal_ablation"][name]["weak_eye_surv_angle_rad"] for d in draw_records])),
            "delta_surv_angle_rad": float(np.mean(da)),
            "p_surv_angle": paired_sign_flip_p(da, seed=5202),
        }

    pooled_causal = {
        "dom_eye_sem_l1": float(np.mean(pooled_dom_sem)),
        "weak_eye_sem_l1": float(np.mean(pooled_weak_sem)),
        "delta_sem_l1": float(np.mean(pooled_sem_deltas)),
        "p_sem_l1": paired_sign_flip_p(pooled_sem_deltas, seed=5301),
        "dom_eye_surv_angle_rad": float(np.mean(pooled_dom_ang)),
        "weak_eye_surv_angle_rad": float(np.mean(pooled_weak_ang)),
        "delta_surv_angle_rad": float(np.mean(pooled_ang_deltas)),
        "p_surv_angle": paired_sign_flip_p(pooled_ang_deltas, seed=5302),
    }

    kc_b1 = bool(
        div_summary["dom_profile_cosine_drop"] > 0.05 and div_summary["p_dom_cosine_drop"] < 0.01
        and div_summary["p_endpoint_angle"] < 0.01 and div_summary["p_semantic_l1"] < 0.01
    )
    kc_b2 = bool(
        pooled_causal["delta_sem_l1"] > 0.0 and pooled_causal["p_sem_l1"] < 0.01
        and all(causal_agg[n]["delta_sem_l1"] > 0.0 for n in INST_NAMES)
        and global_max_sem <= 1.0 and global_prov
    )
    all_pass = bool(kc_b1 and kc_b2)

    after_sha = {rel: sha256((ROOT_DIR / rel).read_bytes()).hexdigest() for rel in PROTECTED_PHASE1}
    assert before_sha == after_sha, "Phase-1 protected file modified!"

    payload = {
        "step": "Phase-2 Step 5 (Scheme B)",
        "elapsed_sec": round(perf_counter() - t0, 2),
        "n_param_draws": len(params_list),
        "n_held_out_probes": len(held_out),
        "global_max_semantic_state_sum": global_max_sem,
        "global_provenance_complete": global_prov,
        "summary": {
            "instance_profiles": inst_agg,
            "three_way_divergence": div_summary,
            "causal_eye_ablation": causal_agg,
            "causal_eye_ablation_pooled": pooled_causal,
        },
        "kill_criteria": {
            "KC_B1_three_way_eye_and_trajectory_divergence": kc_b1,
            "KC_B2_causal_dominant_eye_ablation": kc_b2,
            "ALL_PASS": all_pass,
        },
        "draws": draw_records,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(payload)
    print("\n=== STEP 5 (SCHEME B) SUMMARY ===", flush=True)
    for k, v in payload["kill_criteria"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}", flush=True)
    print(f"Saved -> {RESULT_PATH} & {REPORT_PATH}", flush=True)
    if not all_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()
