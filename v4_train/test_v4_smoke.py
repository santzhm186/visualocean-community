"""Self-contained Smoke & Invariant Test Suite for VisualOcean V4.0 Wake-Sleep Engine."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.dont_write_bytecode = True
V4_TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = V4_TRAIN_DIR.parent
for _p in (ROOT_DIR, ROOT_DIR / "phase4", ROOT_DIR / "phase2", V4_TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v4_dream_trainer import ProductCharacterAgent, V4DreamConfig, V4DreamTrainer, extract_v4_memory_bank
from v4_object_skin import V4ObjectSkin
from v4_ocean_engine import (
    EYE_DIMS_V7,
    EYE_NAMES_V7,
    FeatureCache,
    V4DevelopmentalOcean,
    calibrate_v4_ocean_params,
    verify_frozen_hashes,
)


def _rand_unit(rng: np.random.Generator, dim: int, center: np.ndarray | None = None, spread: float = 0.25) -> np.ndarray:
    v = rng.normal(size=dim)
    if center is not None:
        v = center + spread * (v / max(float(np.linalg.norm(v)), 1e-12))
    return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float64)


def run_all_tests() -> None:
    rng = np.random.default_rng(20261205)

    # 1. Verify 5/5 frozen Phase-1/Phase-2 SHA-256 hashes unchanged
    fh = verify_frozen_hashes()
    assert fh["ok"], f"Frozen Phase-1/2 file modified: {fh['mismatches']}"
    print("[PASS 1/7] 5/5 Frozen Phase-1/2 SHA-256 hashes verified intact.")

    # 2. Verify B-chain param count in V4-D7 12M-20M band (~15M)
    cfg = V4DreamConfig()
    trainer = V4DreamTrainer(cfg, device="cuda" if torch.cuda.is_available() else "cpu")
    n_params = trainer.n_params
    assert 12_000_000 <= n_params <= 20_000_000, f"B-chain params {n_params} out of [12M, 20M]"
    print(f"[PASS 2/7] V4 B-chain params = {n_params/1e6:.2f}M (fp16 ~{n_params*2/1e6:.1f} MB) within [12M, 20M].")

    # 3. Verify 4-stage neuro-developmental dream schedule (V4-D4 + user-approved defaults)
    assert not trainer.should_dream(1, 1)[0] and not trainer.should_dream(3, 12)[0]
    assert not trainer.should_dream(4, 1)[0] and not trainer.should_dream(5, 12)[0]
    sh_odd = trainer.should_dream(6, 1)
    sh_even = trainer.should_dream(6, 2)
    assert not sh_odd[0] and sh_even[0]
    assert abs(sh_even[2] - cfg.base_lr * 0.25) < 1e-9
    assert sh_even[3] == max(8, int(round(cfg.full_dream_steps * 0.30)))
    full_m = trainer.should_dream(8, 1)
    assert full_m[0] and full_m[3] == cfg.full_dream_steps
    print("[PASS 3/7] 4-stage Sleep Replay schedule verified (S1-5=0, S6-7=every 2mo LR=0.25x steps=0.3x, S8-10=full).")

    # 4. Build tiny synthetic 7-eye corpus with 4 tight clusters -> test Stage 1-3 L3 cold-pool sealing & compaction
    cluster_centers = {e: [_rand_unit(rng, EYE_DIMS_V7[e]) for _ in range(4)] for e in EYE_NAMES_V7}
    syn_vis = {}
    syn_rich = {}
    frame_lookup = {}
    tags_lookup = {}

    for i in range(120):
        aid = f"syn_v_{i:03d}"
        c = i % 4
        syn_vis[aid] = {e: _rand_unit(rng, EYE_DIMS_V7[e], cluster_centers[e][c], spread=0.18) for e in EYE_NAMES_V7}
        syn_rich[aid] = 0.55
        frame_lookup[aid] = 0 if i < 90 else 1
        # Construct deliberate 1-hop vs 2-hop test graph in object tags:
        # Cluster 0: forest + campfire + tent + lantern + skewers + sky (ubiquitous!)
        # Cluster 1: forest + server_rack + gpu_card + sky (2-hop decoy via 'forest' only, NEVER with campfire/tent!)
        # Cluster 2: desk + lamp + notebook + sky
        # Cluster 3: flower + leaf + watering_can + sky
        if c == 0:
            tags_lookup[aid] = ["forest", "campfire", "tent", "lantern", "skewers", "sky"]
        elif c == 1:
            tags_lookup[aid] = ["server_rack", "gpu_card", "monitor", "sky"]
        elif c == 2:
            tags_lookup[aid] = ["desk", "lamp", "notebook", "sky"]
        else:
            tags_lookup[aid] = ["flower", "leaf", "watering_can", "sky"]

    # Add ONE bridge doc connecting lantern <-> gpu_card so gpu_card is strictly 2 hops from campfire/tent!
    tags_lookup["syn_v_001"] = ["lantern", "gpu_card", "sky"]

    syn_lit = {"syn_t_000": [_rand_unit(rng, 768) for _ in range(2)]}
    cache = FeatureCache(cache_dir=None, synthetic_visuals=syn_vis, synthetic_literary=syn_lit, synthetic_richness=syn_rich)

    s_eye_vecs = {e: np.stack([syn_vis[f"syn_v_{i:03d}"][e] for i in range(60)]) for e in EYE_NAMES_V7}
    cal = calibrate_v4_ocean_params(s_eye_vecs, s_eye_vecs["semantic_eye"], total_vis_per_char=500, total_lit_per_char=50)
    v4_oc = V4DevelopmentalOcean.create_fresh(cal[0], cal[1], cal[2], branch_id="ROOT_COLD")

    # Feed synthetic cold-pool month
    ep_cold = [{"episode_id": "S01M01_EP01", "asset_pool_id": "P_COLD", "branch_id": "ROOT_COLD", "global_month": 1, "stage": 1, "month_in_stage": 1, "stage_month": "1-1"}]
    pool_map = {
        "P_COLD": [(f"syn_v_{i:03d}", "lived_reality") for i in range(40)],
        "P_WAKE": [(f"syn_v_{i:03d}", "lived_reality" if i < 90 else "print_art_magazine") for i in range(40, 120)] + [("syn_t_000", "literary_imagined")],
    }
    v4_oc.feed_month(ep_cold, pool_map, cache, frame_lookup, is_cold_stage=True)
    sealed = v4_oc.seal_cold_pool_l3()
    h_seal = v4_oc.get_health_stats(check_open_sea=True)
    for e in EYE_NAMES_V7:
        l0, l1, l2, l3 = h_seal["layers_L0_L1_L2_L3"][e]
        assert l0 == 0 and l1 == 0 and l2 == 0 and l3 > 0, f"Cold pool seal invariant failed for {e}: {(l0,l1,l2,l3)}"
        assert h_seal["open_sea_hits_of_64"][e] == 0, f"Open-sea immunity breached for {e}: {h_seal['open_sea_hits_of_64'][e]}"
    print(f"[PASS 4/7] Stage 1-3 direct-to-L3 sealing verified (L0=L1=L2=0, L3={sealed['subject']}+ islands, open-sea=0/64).")

    # 5. Feed Stage 8 month + run B-chain Sleep Replay + verify compaction & L3 KV ballast
    ep_wake = [{"episode_id": "S08M01_EP01", "asset_pool_id": "M_TRUNK_P", "branch_id": "M_TRUNK", "global_month": 85, "stage": 8, "month_in_stage": 1, "stage_month": "8-1"}]
    pool_map["M_TRUNK_P"] = pool_map["P_WAKE"]
    v4_oc.feed_month(ep_wake, pool_map, cache, frame_lookup, is_cold_stage=False, advance_rest=True)
    v4_oc.compact_ocean(max_archive_points=12)
    bank = extract_v4_memory_bank(v4_oc.ocean, frame_lookup=frame_lookup, include_l3_ballast=True)
    assert bank["tier_counts"]["L3"] > 0, f"Expected L3 ballast tokens in KV bank, got {bank['tier_counts']}"

    sleep_res = trainer.sleep_replay(v4_oc, cache, frame_lookup, lr=5e-4, steps=6, tag="smoke_sleep")
    assert sleep_res["steps"] == 6 and np.isfinite(sleep_res["loss_end"]), f"Sleep replay invalid: {sleep_res}"
    h_after = v4_oc.get_health_stats(check_open_sea=True)
    assert min(h_after["cold_pool_retention"].values()) == 1.0, f"Cold pool retention dropped: {h_after['cold_pool_retention']}"
    print(f"[PASS 5/7] Wake->Rest->Sleep Replay verified (KV={bank['tier_counts']}, loss={sleep_res['loss_start']}->{sleep_res['loss_end']}, L3_ret=1.0).")

    # 6. Verify V4-D10 strict 1-hop object skin: 2-hop decoy NEVER appears, ubiquitous 'sky' suppressed, 1..6 budget obeyed
    skin = V4ObjectSkin.build_from_ocean(v4_oc, tags_lookup, frame_lookup, char_id="SMOKE")
    sugs = skin.suggest_complementary_objects(["forest", "campfire", "tent"], entropy_gap=0.5, reality_frame="first_person_world")
    sug_tags = [x["tag"] for x in sugs]
    assert 1 <= len(sug_tags) <= 6, f"Budget violated: {len(sug_tags)}"
    assert "gpu_card" not in sug_tags and "server_rack" not in sug_tags, f"2-HOP LEAKAGE DETECTED: {sug_tags}"
    assert "lantern" in sug_tags or "skewers" in sug_tags, f"Expected 1-hop campfire neighbors in {sug_tags}"
    assert sug_tags[0] != "sky", f"Ubiquitous 'sky' was not suppressed by IDF: {sugs}"
    print(f"[PASS 6/7] V4-D10 1-hop object skin verified (suggested={sug_tags}, 0 2-hop leakage, 'sky' suppressed).")

    # 7. Verify ProductCharacterAgent: 0 new input = 0 decay, ΔN=5 triggers light sleep cleanly (testing with threshold=5)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        v4_oc.save(tdir / "ocean.pkl")
        trainer.export_fp16_weights(tdir / "bchain_fp16.pt")
        skin.save(tdir / "object_skin.json")
        import json
        (tdir / "manifest.json").write_text(json.dumps({"char_id": "SMOKE", "frame_lookup_subset": frame_lookup}), encoding="utf-8")
        agent = ProductCharacterAgent.load_bundle(tdir, device="cuda" if torch.cuda.is_available() else "cpu")
        agent.delta_n_threshold = 5
        step_before = int(agent.v4_ocean.ocean.step)
        assert agent.pending_delta_n == 0 and int(agent.v4_ocean.ocean.step) == step_before
        zero_res = agent.run_light_sleep()
        assert zero_res.get("skipped") and int(agent.v4_ocean.ocean.step) == step_before, f"Zero-input light sleep mutated ocean: {zero_res}"
        triggered = None
        for k in range(5):
            triggered = agent.record_experience(syn_vis[f"syn_v_{k:03d}"], f"live_smoke_{k}")
        assert triggered is not None and agent.light_sleeps_run == 1 and agent.pending_delta_n == 0
    print("[PASS 7/7] ProductCharacterAgent bundle round-trip + cryogenic rest + ΔN light-sleep verified.")
    print("=== ALL 7/7 V4.0 SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    run_all_tests()
