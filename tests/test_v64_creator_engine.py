"""Automated contract & regression tests for the VisualOcean V6.4 6-Step Creator Engine.

Covers all architectural invariants and every external-review regression case:
  1. Alpha 1.0 frozen core 5/5 SHA-256 intact.
  2. Resumable disk buffer pool, duplicate-critique rejection, revision authorization
     (blocks unauthorized `01_theme` mutation), atomic freeze, empty-manifest rejection,
     and tamper detection.
  3. Policy-consistent lossless V6.4 indexing (first raw load === disk cache hit === no-cache
     under both `full` and `consolidated_l1_plus`, preserving exact F32 dtypes & all peaks).
  4. Exact 3D spatial unit decoding (`kind=2` absolute delta vs `kind=0` subject-normalized;
     `kind=1` excluded from Step 4 scene placement; ascending-hop lookup beats distant ancestors).
  5. Pro critique decoupling conflict detection from fixability, cumulative color overrides
     (Round-2 never reverts Round-1), mandatory bound final audit (`critique_final.json`),
     and `scope_lens.checks` gating.
  6. True 6-step causal data dependencies: Step 3 camera invariance to color/HDR, Step 2
     zero-confidence fallback actually routing Step 3 & Step 6A, Step 4 camera 2D projection,
     Step 6B lighting-conditioned apparent Lab changes when Step 6A switches lighting.
  7. Zero weak-label blacklist interception & clean neutral visual cue extraction.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import numpy as np
try:
    import pytest
except ImportError:  # Allow standalone execution / audit scripts in venvs without pytest
    class _RaisesCtx:
        def __init__(self, exc_type):
            self._exc_type = exc_type

        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"Expected {self._exc_type} to be raised")
            return issubclass(et, self._exc_type)

    class _PytestFallback:
        @staticmethod
        def raises(exc_type):
            return _RaisesCtx(exc_type)

    pytest = _PytestFallback()  # type: ignore[assignment]
from safetensors.numpy import save_file as st_save_file

from v5.contracts import assert_frozen_core_intact
from v6.buffer_pool import (
    CREATOR_STEP_ORDER,
    FrozenBufferError,
    StepOrderError,
    ThinkingBufferPool,
    UnauthorizedRevisionError,
    verify_frozen_session,
)
from v6.creator_critique import ScopeCritiqueEngine
from v6.creator_engine_v64 import (
    VisualOceanV64CreatorEngine,
    decode_spatial_peak_position,
    extract_neutral_visual_cues,
    project_3d_to_camera_2d,
)
from v6.v64_ocean_loader import (
    SEVEN_EYE_NAMES,
    SpontaneousMediumField,
    V64SceneExtensions,
    V64SevenEyeIndex,
    apply_lighting_to_albedo_lab,
    hex_to_lab,
    lab_to_hex,
)


def _make_synthetic_v64_bundle(bundle_dir: Path) -> Path:
    """Create a tiny pickle-free V6.4 bundle with F32 compact eyes & F16 high-dim eyes."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    sem_weapon = np.zeros(768, dtype=np.float32)
    sem_weapon[0] = 1.0
    sem_noise_l0 = np.zeros(768, dtype=np.float32)
    sem_noise_l0[1] = 1.0

    def _row(nid, pid, depth, tier, l3s, mass, cnt, ch=None, lc=None, s_idx=-1):
        return [
            nid, pid, depth, tier, l3s, 0, 0, 0.1, mass, 1.0, cnt,
            240, 320, 4, ch or [], lc or {}, s_idx, 1.0 if s_idx >= 0 else 0.0,
            0, 0, [], [], None,
        ]

    eyes_payload = {}
    tensors: dict[str, np.ndarray] = {}

    eyes_payload["semantic_eye"] = {
        "next_nid": 20,
        "root_ids": [10],
        "total_grains": 35,
        "rows": [
            _row(10, 0, 0, 3, 1, 28.123456, 34, ch=[11], lc={"ceiling": 3.5}),
            _row(11, 10, 1, 0, 0, 0.5, 1, ch=[], lc={}),
        ],
    }
    tensors["eye.semantic_eye.centers"] = np.stack([sem_weapon, sem_noise_l0], axis=0).astype(np.float16)

    dims = {"subject": 384, "color": 8, "material": 7, "space": 10, "comp": 54, "entropy": 6}
    for eye, d in dims.items():
        if eye == "color":
            c0 = np.array([50.0, 0.0, 0.0, 4.0, 5.0, 6.0, 1.0, 0.0], dtype=np.float32)
            c1 = np.array([42.1234, -2.5432, -5.5678, 4.0, 5.0, 6.0, 1.0, -1.0], dtype=np.float32)
            c2 = np.array([78.0, 5.0, 18.0, 7.0, 8.0, 9.0, 2.0, 2.0], dtype=np.float32)
            eyes_payload[eye] = {
                "next_nid": 110,
                "root_ids": [100],
                "total_grains": 50,
                "rows": [
                    _row(100, 0, 0, 3, 1, 40.0, 40, ch=[101, 102]),
                    _row(101, 100, 1, 3, 0, 20.0, 20),
                    _row(102, 100, 1, 3, 0, 15.0, 15),
                ],
            }
            # Preserve real F32 dtype on compact physical eyes!
            tensors[f"eye.{eye}.centers"] = np.stack([c0, c1, c2], axis=0).astype(np.float32)
        elif eye == "space":
            sp_v = np.array([0.05, 0.1, 0.4, 0.3, 0.25, 0.4, 0.86, 0.2, 0.0, 0.0], dtype=np.float32)
            eyes_payload[eye] = {"next_nid": 205, "root_ids": [200], "total_grains": 20, "rows": [_row(200, 0, 0, 3, 1, 20.0, 20)]}
            tensors[f"eye.{eye}.centers"] = sp_v[None, :].astype(np.float32)
        elif eye == "material":
            mv1 = np.array([0.48, 0.651234, 0.01, 0.05, 0.0, 0.3, 0.0], dtype=np.float32)
            mv2 = np.array([0.70, 0.301234, 0.00, 0.02, 0.0, 0.3, 0.0], dtype=np.float32)
            eyes_payload[eye] = {
                "next_nid": 305,
                "root_ids": [300, 301],
                "total_grains": 30,
                "rows": [_row(300, 0, 0, 3, 1, 20.0, 20), _row(301, 0, 0, 3, 0, 10.0, 10)],
            }
            tensors[f"eye.{eye}.centers"] = np.stack([mv1, mv2], axis=0).astype(np.float32)
        elif eye == "comp":
            cv = np.zeros(54, dtype=np.float32)
            cv[4] = 0.25
            cv[5] = 0.4
            eyes_payload[eye] = {"next_nid": 405, "root_ids": [400], "total_grains": 20, "rows": [_row(400, 0, 0, 3, 1, 20.0, 20, s_idx=0)]}
            tensors[f"eye.{eye}.centers"] = cv[None, :].astype(np.float32)
        elif eye == "entropy":
            ev = np.array([0.36, 0.20, 0.1, 0.2, 0.5, 0.3], dtype=np.float32)
            eyes_payload[eye] = {"next_nid": 505, "root_ids": [500], "total_grains": 20, "rows": [_row(500, 0, 0, 3, 1, 20.0, 20)]}
            tensors[f"eye.{eye}.centers"] = ev[None, :].astype(np.float32)
        else:
            sv = rng.normal(size=(1, d)).astype(np.float32)
            sv /= np.linalg.norm(sv, axis=-1, keepdims=True) + 1e-8
            eyes_payload[eye] = {"next_nid": 605, "root_ids": [600], "total_grains": 20, "rows": [_row(600, 0, 0, 3, 1, 20.0, 20)]}
            tensors[f"eye.{eye}.centers"] = sv.astype(np.float16)

    sl = np.zeros((1, 6, 8), dtype=np.float32)
    sl[0, :, 2] = [0.7, 0.8, 0.75, 0.65, 0.5, 0.35]
    sl[0, :, 3] = [0.7, 0.8, 0.75, 0.65, 0.5, 0.35]
    tensors["comp.anatomy_slices"] = sl
    tensors["comp.anatomy_blobs"] = np.zeros((0, 9), dtype=np.float32)
    # 4 peaks to confirm zero peak truncation in disk cache!
    tensors["sp.delta_xyz"] = np.array([[0.0, -0.25, -0.20], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.5, 0.1, 2.0]], dtype=np.float32)
    tensors["sp.m2_xyz"] = np.full((4, 3), 0.01, dtype=np.float32)
    tensors["sp.scale_xyz"] = np.full((4, 3), 0.3, dtype=np.float32)
    tensors["sp.wc"] = np.array([[5.0, 4.0, 320.0], [4.0, 3.0, 320.0], [3.0, 2.0, 320.0], [2.0, 1.0, 320.0]], dtype=np.float32)

    eye_i = {e: i for i, e in enumerate(SEVEN_EYE_NAMES)}
    payload = {
        "schema": "visualocean_v64_seven_eye_entities_v1",
        "stats": {"total_scenes_fed": 10},
        "eyes": eyes_payload,
        "overlay": {
            "max_neighbors_per_eye": 24,
            "total_links": 6,
            "rows": [
                [eye_i["semantic_eye"], 10, eye_i["subject"], [[600, 10.0]]],
                [eye_i["semantic_eye"], 10, eye_i["color"], [[101, 10.0]]],
                [eye_i["semantic_eye"], 10, eye_i["space"], [[200, 10.0]]],
                [eye_i["semantic_eye"], 10, eye_i["material"], [[300, 10.0]]],
                [eye_i["semantic_eye"], 10, eye_i["comp"], [[400, 10.0]]],
                [eye_i["semantic_eye"], 10, eye_i["entropy"], [[500, 10.0]]],
            ],
        },
        "spatial": {
            "max_peaks_per_pair": 4,
            "merge_dist": 0.55,
            "total_observations": 10,
            "kind_counts": {"1": 10},
            "keys": [[10, 10, 1, 0, 4]],
        },
    }
    st_save_file(tensors, str(bundle_dir / "v64_seven_eye_entities.safetensors"))
    with gzip.open(bundle_dir / "v64_seven_eye_entities.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    (bundle_dir / "v6_manifest.json").write_text(json.dumps({"char_id": bundle_dir.name}), encoding="utf-8")
    return bundle_dir


def test_frozen_core_intact() -> None:
    res = assert_frozen_core_intact()
    assert res["ok"] is True


def test_buffer_pool_resume_authorization_strict_verify_and_empty_manifest(tmp_path: Path) -> None:
    # 1. Empty `{"frozen": true}` manifest MUST FAIL strict verification
    empty_dir = tmp_path / "empty_manifest"
    (empty_dir / "frozen").mkdir(parents=True)
    (empty_dir / "frozen" / "freeze_manifest.json").write_text('{"frozen": true}', encoding="utf-8")
    v_empty = verify_frozen_session(empty_dir)
    assert v_empty["ok"] is False
    assert any("invalid_schema" in v for v in v_empty["violations"])
    assert any("missing_step" in v for v in v_empty["violations"])

    # 2. Strict step order + process-resumable pool reconstruction from disk
    sdir = tmp_path / "resumable_session"
    pool1 = ThinkingBufferPool(sdir)
    with pytest.raises(StepOrderError):
        pool1.write_step("06b_color", {"val": 1})

    for step in CREATOR_STEP_ORDER[:4]:
        pool1.write_step(step, {"step": step, "v": 1})

    # Reopen in a fresh ThinkingBufferPool instance (simulating process restart!)
    pool2 = ThinkingBufferPool(sdir, allow_existing_unfrozen=True)
    assert pool2.read_latest("01_theme")["v"] == 1
    assert pool2.latest_revision_number("04_objects") == 1
    for step in CREATOR_STEP_ORDER[4:]:
        pool2.write_step(step, {"step": step, "v": 1})

    # 3. Duplicate critique round MUST be rejected
    pool2.write_critique(1, {"all_clear": False, "target_steps": ["06a_lighting"], "issues": [{"target_step": "06a_lighting", "fixable": True}]})
    with pytest.raises(ValueError):
        pool2.write_critique(1, {"all_clear": True, "target_steps": [], "issues": []})

    # 4. Unauthorized revision (`01_theme` when critique only targeted `06a_lighting`) MUST FAIL CLOSED
    with pytest.raises(UnauthorizedRevisionError):
        pool2.write_step("01_theme", {"step": "01_theme", "v": 2}, critique_round=1, reason="unrequested")

    # Authorized direct target (`06a_lighting`) + authorized downstream cascade (`06b_color`) succeed
    pool2.write_step("06a_lighting", {"step": "06a_lighting", "v": 2}, critique_round=1, reason="clearer_peak")
    pool2.write_step("06b_color", {"step": "06b_color", "v": 2}, critique_round=1, reason="recondition")

    # Pro mode without final critique MUST fail freeze
    with pytest.raises(StepOrderError):
        pool2.freeze(character="B1_27yr_V6.4", mode="pro", raw_prompt="fps")

    pool2.write_final_critique({"all_clear": True, "target_steps": [], "issues": []})
    out = pool2.freeze(character="B1_27yr_V6.4", mode="pro", raw_prompt="fps")
    ver = verify_frozen_session(sdir)
    assert ver["ok"] is True
    assert ver["quality_status"] == "passed"
    assert ver["revised_steps"] == ["06a_lighting", "06b_color"]

    # Post-freeze mutation blocked by pool API
    with pytest.raises(FrozenBufferError):
        pool2.write_step("06b_color", {"v": 3}, critique_round=1)

    # Tampering caught by SHA-256 verification
    fp = out["impression_json"]
    os.chmod(fp, stat.S_IWRITE | stat.S_IREAD)
    fp.write_text(fp.read_text(encoding="utf-8") + " ", encoding="utf-8")
    ver_bad = verify_frozen_session(sdir)
    assert ver_bad["ok"] is False
    assert any("sha256_mismatch:frozen/impression_final.json" in v for v in ver_bad["violations"])


def test_policy_consistent_lossless_cache_and_zero_weak_label_interception(tmp_path: Path) -> None:
    bdir = _make_synthetic_v64_bundle(tmp_path / "Synth_V6.4")
    croot = tmp_path / "cache"
    q_l0 = np.zeros(768, dtype=np.float32)
    q_l0[1] = 1.0  # targets L0 leaf 11
    q_w = np.zeros(768, dtype=np.float32)
    q_w[0] = 1.0   # targets L3 emergent node 10

    # 1. Under `index_policy="full"`, raw first load === disk cache hit (zero drift, exact F32, all 4 peaks!)
    idx_f1 = V64SevenEyeIndex.load(bdir, index_policy="full", cache_root=croot, use_disk_cache=True)
    idx_f2 = V64SevenEyeIndex.load(bdir, index_policy="full", cache_root=croot, use_disk_cache=True)
    assert idx_f1.from_disk_cache is False
    assert idx_f2.from_disk_cache is True
    assert idx_f1.query_semantic_beam(q_l0)[0]["leaf_id"] == 11
    assert idx_f2.query_semantic_beam(q_l0)[0]["leaf_id"] == 11
    assert np.allclose(idx_f1.centers["color"], idx_f2.centers["color"], atol=1e-6)
    assert len(idx_f2.spatial_pairs[(10, 10, 1)]) == 4  # zero peak truncation

    # Zero weak-label interception: node 10 ("ceiling" 3.5/34) kept as `emergent` foreground object!
    hit_w = idx_f2.query_semantic_beam(q_w)[0]
    assert hit_w["leaf_id"] == 10
    assert hit_w["display_label"] == "emergent"
    assert hit_w["physical_space"]["physical_role"] == "independent_object"
    assert idx_f2.recall_subject_form(hit_w["path"])["subject_node_id"] == 600

    # 2. Under `index_policy="consolidated_l1_plus"`, cold load AND cache hit BOTH prune L0 leaf 11 identically!
    idx_c1 = V64SevenEyeIndex.load(bdir, index_policy="consolidated_l1_plus", cache_root=croot, use_disk_cache=True)
    idx_c2 = V64SevenEyeIndex.load(bdir, index_policy="consolidated_l1_plus", cache_root=croot, use_disk_cache=True)
    assert idx_c1.from_disk_cache is False
    assert idx_c2.from_disk_cache is True
    assert idx_c1.query_semantic_beam(q_l0)[0]["leaf_id"] == 10
    assert idx_c2.query_semantic_beam(q_l0)[0]["leaf_id"] == 10


def test_spatial_coordinate_units_and_kind_isolation() -> None:
    anchor_pos = [0.0, 0.0, 3.0]
    anchor_size = [1.0, 3.0, 1.0]  # anchor_scale = max(1.0, 3.0) = 3.0
    # kind=0 (subject_normalized) -> [0+3, 0+3, 3+3] = [3, 3, 6]
    p0 = decode_spatial_peak_position(anchor_pos, anchor_size, {"delta_xyz": [1, 1, 1], "coord_frame": "subject_normalized", "rel_kind": 0})
    assert p0 == [3.0, 3.0, 6.0]
    # kind=2 (world_absolute_delta) -> [0+1, 0+1, 3+1] = [1, 1, 4]
    p2 = decode_spatial_peak_position(anchor_pos, anchor_size, {"delta_xyz": [1, 1, 1], "coord_frame": "world_absolute_delta", "rel_kind": 2})
    assert p2 == [1.0, 1.0, 4.0]

    # Step 4 default `rel_kinds=(2, 0)` MUST exclude `kind=1` AND exact hop=0 kind=0 beats ancestor hop=1 kind=2!
    idx = V64SevenEyeIndex()
    idx.available = True
    idx.spatial_pairs = {
        (100, 200, 2): [{"delta_xyz": [9, 9, 9], "coord_frame": "world_absolute_delta", "rel_kind": 2, "weight": 10.0}],  # ancestor hop=2
        (101, 201, 0): [{"delta_xyz": [1, 0, 1], "coord_frame": "subject_normalized", "rel_kind": 0, "weight": 2.0}],    # exact hop=0
        (101, 201, 1): [{"delta_xyz": [0, 0, 0], "coord_frame": "parent_part_normalized", "rel_kind": 1, "weight": 99.0}],
    }
    res = idx.query_spatial_relation([100, 101], [200, 201])
    assert res["found"] is True
    assert res["rel_kind"] == 0
    assert res["inherited_hops"] == 0

    # If ONLY kind=1 exists, default `(2, 0)` returns found=False (never places scene object via part attachment!)
    idx.spatial_pairs = {(101, 201, 1): [{"delta_xyz": [0, 0, 0], "rel_kind": 1, "weight": 10.0}]}
    assert idx.query_spatial_relation([101], [201])["found"] is False


def test_pro_critique_unfixable_reporting_cumulative_color_and_checks_gating(tmp_path: Path) -> None:
    critic = ScopeCritiqueEngine()
    # 1. Zero alternatives MUST STILL set all_clear=False with fixable=False!
    sw_gray = {"hex": "#808080", "lab": hex_to_lab("#808080").tolist(), "color_node_id": 1, "source": "fixture"}
    steps = {
        "02_scope": {
            "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"},
            "scope_lens": {"checks": ["unrequested_low_key_visibility", "fg_bg_color_merge"]},
        },
        "06a_lighting": {"selected_lighting_mode": {"mean_luma": 1.0, "ground_palette": ["#202020"]}},
        "06b_color": {"object_colors": [{"cue": "A", "physical_role": "independent_object", "selected_swatch": sw_gray, "alternative_swatches": []}]},
    }
    no_alt = critic.evaluate(SimpleNamespace(read_latest=lambda k: steps.get(k, {})))
    assert no_alt["all_clear"] is False
    assert no_alt["has_fixable_issues"] is False
    assert all(iss["fixable"] is False for iss in no_alt["issues"])

    # 2. `scope_lens.checks` strictly gates which checks run
    steps_gated = dict(steps)
    steps_gated["02_scope"] = {"spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"}, "scope_lens": {"checks": []}}
    assert critic.evaluate(SimpleNamespace(read_latest=lambda k: steps_gated.get(k, {})))["all_clear"] is True

    # 3. Cumulative color overrides (Round 1 fixes A, Round 2 fixes B -> A stays fixed, final audit passes!)
    def _sw(hx):
        return {"hex": hx, "lab": hex_to_lab(hx).tolist(), "color_node_id": int(hx[1:], 16), "source": "fixture"}

    class _CumulativeEngine(VisualOceanV64CreatorEngine):
        def __init__(self):
            self.character = "synthetic"
            self.index_policy = "full"
            self.timing_init = {}
            self.scene_ext = SimpleNamespace(available=True, source_format="v64_scene_only")
            self.seven_eye = SimpleNamespace(
                available=True,
                from_disk_cache=False,
                source_fingerprint="fp",
                cache_warnings=[],
                recall_color_branches=lambda path, **kw: [_sw(path[0]), _sw("#f5f5f5")],
            )

        def encode_text(self, text):
            return np.zeros(768, dtype=np.float32)

        def _run_step_01_theme(self, *args, **kwargs):
            return {"extracted_cues": ["A", "B"]}

        def _run_step_02_scope(self, *args):
            return {
                "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"},
                "scope_lens": {"checks": ["unrequested_low_key_visibility", "fg_bg_color_merge"]},
            }

        def _run_step_03_composition(self, *args):
            return {"space_3d": {}, "plane_2d": {}}

        def _run_step_04_objects(self, *args, **kwargs):
            return {
                "entities": [
                    {"cue": "A", "display_label": "A", "semantic_path": ["#808080"], "physical_role": "independent_object", "pos_3d": [0, 0, 3], "size_3d": [0.4, 0.4, 0.4]},
                    {"cue": "B", "display_label": "B", "semantic_path": ["#888888"], "physical_role": "independent_object", "pos_3d": [2, 0, 3], "size_3d": [0.4, 0.4, 0.4]},
                ],
                "spatial_3d_relations": [],
            }

        def _run_step_05_forms_details(self, *args, **kwargs):
            return {"entity_forms": []}

        def _run_step_06a_lighting(self, *args, selected_mode_index=0):
            lights = [
                {"mean_luma": 10.0, "weight": 200.0, "ground_palette": ["#505050"], "scene_palette": ["#505050"]},
                {"mean_luma": 40.0, "weight": 200.0, "ground_palette": ["#787878"], "scene_palette": ["#787878"]},
            ]
            return {
                "selected_mode_index": selected_mode_index,
                "selected_lighting_mode": lights[selected_mode_index],
                "alternative_lighting_modes": [lights[1 - selected_mode_index]],
            }

    sdir = tmp_path / "cum_toggle"
    res = _CumulativeEngine().run_session(raw_prompt="A, B", session_dir=sdir, mode="pro", max_critique_rounds=2)
    assert res["verify"]["ok"] is True
    assert res["quality_status"] == "passed"
    fin = json.loads((sdir / "frozen" / "impression_final.json").read_text(encoding="utf-8"))
    # Both A and B must end up on #f5f5f5 (neither reverted!)
    hexes = {c["cue"]: c["selected_swatch"]["hex"] for c in fin["steps"]["06b_color"]["object_colors"]}
    assert hexes == {"A": "#f5f5f5", "B": "#f5f5f5"}


def test_confidence_fallback_routing_and_lighting_conditioned_lab() -> None:
    # Confidence routing: primary lid=52 with p7_conf=0.0 MUST route 100% weight to fallback lid=13!
    mf = object.__new__(SpontaneousMediumField)
    ranked = [
        {"lid": 52, "combined_score": 0.20, "p7_confidence": 0.0, "p9_confidence": 0.0, "medium_distribution": {"lived_reality": 0.0, "game_virtual": 1.0}},
        {"lid": 13, "combined_score": 0.18, "p7_confidence": 0.99, "p9_confidence": 0.99, "medium_distribution": {"lived_reality": 0.82, "game_virtual": 0.14}},
    ]
    routing = mf.build_confidence_fallback_weights(ranked, channel="p7")
    assert routing["primary_lid"] == 52
    assert routing["fallback_lids"] == [13]
    assert routing["effective_weights"] == {"13": 1.0}

    # Lighting-conditioned Lab genuinely shifts when lighting switches from dark (16.6) to day (35.5)
    albedo = [70.0, 2.0, 8.0]
    dark_lit = apply_lighting_to_albedo_lab(albedo, {"mean_luma": 16.6, "warm_cool_index": 0.0, "sky_palette": ["#0c2424"]})
    day_lit = apply_lighting_to_albedo_lab(albedo, {"mean_luma": 35.5, "warm_cool_index": 0.06, "sky_palette": ["#9cb4cc"]})
    assert day_lit[0] > dark_lit[0] + 15.0

    # Camera 2D projection changes when camera FOV/pitch changes (Step 4 genuinely depends on Step 3!)
    p_a = project_3d_to_camera_2d([1.0, 0.5, 4.0], [1.0, 1.0, 1.0], {"fov_x_deg": 50.0, "pitch_deg": -10.0, "horizon_y_norm": 0.4})
    p_b = project_3d_to_camera_2d([1.0, 0.5, 4.0], [1.0, 1.0, 1.0], {"fov_x_deg": 85.0, "pitch_deg": 5.0, "horizon_y_norm": 0.5})
    assert p_a["projected_2d_center"] != p_b["projected_2d_center"]


def test_v63_combined_extensions_loader(tmp_path: Path) -> None:
    bdir = tmp_path / "B1_V6.3"
    bdir.mkdir()
    st_save_file({"illum_sem_ctx": np.zeros((1, 32), dtype=np.float16)}, str(bdir / "v63_extensions.safetensors"))
    with gzip.open(bdir / "v63_extensions.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({
            "illum": {"13": [{"sem_idx": 0, "light_vec": [0.4, 0.5, 0.05, 0.02], "luma_bounds": [8, 16, 40, 68, 82], "sky_bins": {}, "ground_bins": {}, "scene_bins": {}, "weight": 500.0, "count": 500}]},
            "layout": {"13": {"weight": 500.0, "horizon_y": 0.3, "sky_y1": 0.45, "ground_y0": 0.55, "stuff_strips": {}}},
        }, fh)
    ext = V64SceneExtensions.load(bdir)
    assert ext.available is True
    assert ext.source_format == "v63_combined"
    assert len(ext.illum_modes) == 1 and len(ext.layouts) == 1


def test_neutral_cue_extraction_clean_for_engineering_fps_prompt() -> None:
    prompt = (
        '在当前目录创建一个完整的 Godot 4 3D 第一人称射击（FPS）游戏工程（project.godot；"C:\\Program Files\\Godot\\Godot.exe"，版本 4.7.2）。'
        "1. 单个完整 3D 关卡：在包含地面、墙体掩体与高低结构的 3D 关卡场地中移动与交战。"
        "2. 主武器常规射击：连发步枪；副武器：霰弹枪或榴弹武器。3. 近战追击型与远程攻击型敌人。"
    )
    cues = extract_neutral_visual_cues(prompt)
    assert any("地面" in c for c in cues)
    assert any("掩体" in c for c in cues)
    assert any("步枪" in c for c in cues)
    assert all("Godot" not in c and "4.7.2" not in c and "FPS" != c and "游戏工程" not in c for c in cues)


def test_lab_hex_roundtrip_consistency() -> None:
    for hx in ("#5a656d", "#b0a195", "#e6e2e8", "#24240c"):
        rt = lab_to_hex(hex_to_lab(hx))
        assert rt.startswith("#") and len(rt) == 7


def test_mcp_v64_modes_off_standard_pro_and_double_blind_parity(tmp_path: Path) -> None:
    """Verify MCP V6.4 bundle metrics, off/standard/pro mode control, and double-blind A/B parity."""
    from unittest.mock import patch
    from v6 import visualocean_v6_mcp as mcp

    chars = tmp_path / "chars"
    state = tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    bdir.mkdir(parents=True)
    for fn in mcp._BUNDLE_FILES:
        (bdir / fn).write_bytes(b"placeholder")
    # Also create synthetic V6.4 seven-eye + scene extension files & manifest
    _make_synthetic_v64_bundle(bdir)
    (bdir / "v6_manifest.json").write_text(json.dumps({
        "version": "v6.4_seven_eye_hierarchical_ocean",
        "v64_seven_eye": {"total_nodes": 1689567, "spatial_pairs": 212500},
        "reload_audit_v62": {"level2_entity_audit": {"total_prototypes": 16000}, "spatial_pairs": 21487},
    }), encoding="utf-8")

    with patch.multiple(
        mcp,
        SHARED_STATE_DIR=state,
        SETTINGS_PATH=state / "runtime_settings.json",
        EVENTS_PATH=state / "live_events.jsonl",
        V64_SESSIONS_DIR=state / "v64_sessions",
    ):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)
        listing = svc.list_characters()
        row = listing["characters"][0]
        assert row["character"] == "B1_27yr_V6.4"
        assert row["has_v64_seven_eye"] is True
        assert row["num_entities"] == 16000
        assert row["v64_total_nodes"] == 1689567

        # 1. OFF mode must return active=False without ever instantiating any engine
        svc.app_control(action="set_character", character="B1_27yr_V6.4")
        svc.app_control(action="set_strength", strength=80)
        svc.app_control(action="set_creator_mode", creator_mode="off")
        with patch.object(svc, "_get_v64_engine", side_effect=AssertionError("off mode must not load V6.4 engine")):
            r_off = svc.conceive(task_prompt="海边第三人称冲浪游戏")
        assert r_off["active"] is False
        assert r_off["creator_mode"] == "off"

        # 2. Fake V6.4 creator engine to verify exact isomorphic double-blind payloads for standard vs pro
        class _FakeV64Engine:
            def run_session(self, *, raw_prompt, session_dir, mode="pro", max_critique_rounds=2):
                sdir = Path(session_dir)
                (sdir / "frozen").mkdir(parents=True, exist_ok=True)
                doc = {
                    "mode": mode,
                    "quality_status": "not_critiqued" if mode == "standard" else "passed",
                    "unresolved_issues": [],
                    "steps": {
                        "02_scope": {
                            "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual", "emergent_weights": {"game_virtual": 0.6}},
                            "confidence_routing": {"primary_lid": 13, "fallback_lids": [], "summary": "ok"},
                        },
                        "03_composition": {
                            "space_3d": {"camera": {"fov_x_deg": 56.0, "horizon_y_norm": 0.35, "pitch_deg": -8.0}},
                            "plane_2d": {"horizon_y": 0.35, "sky_band_y": [0.0, 0.35], "ground_band_y": [0.35, 1.0]},
                        },
                        "04_objects": {
                            "entities": [
                                {"cue": "海浪", "display_label": "sea", "physical_role": "ground_shell", "pos_3d": [0.0, -0.2, 4.0], "projected_2d_center": [0.5, 0.6], "z_order": 2},
                                {"cue": "帆船", "display_label": "boat", "physical_role": "independent_object", "pos_3d": [1.0, 0.0, 6.0], "projected_2d_center": [0.65, 0.35], "z_order": 1},
                            ]
                        },
                        "05_forms_details": {
                            "entity_forms": [
                                {"cue": "海浪", "pbr_material": {"roughness": 0.25, "metallic_calibrated": 0.05, "emissive": 0.01}, "silhouette_geometry": {"aspect_wh": 2.4}, "texture_entropy": {"detail_density": "medium"}},
                                {"cue": "帆船", "pbr_material": {"roughness": 0.45, "metallic_calibrated": 0.10, "emissive": 0.02}, "silhouette_geometry": {"aspect_wh": 0.8}, "texture_entropy": {"detail_density": "medium"}},
                            ]
                        },
                        "06a_lighting": {
                            "greybox_form_profile": {"mean_roughness": 0.35, "max_emissive": 0.02},
                            "selected_lighting_mode": {
                                "source_island_lid": 13,
                                "mean_luma": 48.0 if mode == "standard" else 52.0,
                                "warm_cool_index": 0.08,
                                "emissive_share": 0.03,
                                "luma_p02_p10_p50_p90_p99": [10.0, 20.0, 48.0, 80.0, 94.0],
                                "sky_palette": ["#9ccce4"],
                                "ground_palette": ["#3c546c"],
                                "scene_palette": ["#9ccce4", "#3c546c", "#e4dcc8"],
                            },
                            "hdr_reference": {"active": False, "trigger_reason": "sdr", "key_fill_ratio": 2.5},
                        },
                        "06b_color": {
                            "scene_color_range_hexes": ["#9ccce4", "#3c546c", "#e4dcc8"],
                            "object_colors": [
                                {"cue": "海浪", "selected_swatch": {"hex": "#3c546c"}, "apparent_lit_hex": "#4c6884", "alternative_swatches": []},
                                {"cue": "帆船", "selected_swatch": {"hex": "#e4dcc8"}, "apparent_lit_hex": "#f0e8d4", "alternative_swatches": []},
                            ],
                        },
                    },
                }
                fj = sdir / "frozen" / "impression_final.json"
                fm = sdir / "frozen" / "impression_final.md"
                fj.write_text(json.dumps(doc), encoding="utf-8")
                fm.write_text("# frozen\n", encoding="utf-8")
                return {
                    "mode": mode,
                    "quality_status": doc["quality_status"],
                    "frozen_paths": {"impression_json": str(fj), "impression_md": str(fm)},
                    "verify": {"ok": True},
                }

        with patch.object(svc, "_get_v64_engine", return_value=_FakeV64Engine()):
            svc.app_control(action="set_creator_mode", creator_mode="standard")
            r_std = svc.conceive(task_prompt="海边第三人称冲浪游戏", compact=False)
            std_console = svc.open_console()
            svc.app_control(action="set_creator_mode", creator_mode="pro")
            r_pro = svc.conceive(task_prompt="海边第三人称冲浪游戏", compact=False)
            pro_console = svc.open_console()
            limited = svc.conceive(task_prompt="海边第三人称冲浪游戏", max_entities=1, session_dir=str(state / 'handoff'))
            assert len(limited['entities']) == 1
            assert Path(limited['v64_creator']['frozen_session_dir']) == state / 'handoff'

        # Strict double-blind A/B variable control: identical keys, identical neutral note, no mode leak in LLM payload!
        assert set(r_std.keys()) == set(r_pro.keys())
        assert set(r_std["v64_creator"].keys()) == set(r_pro["v64_creator"].keys())
        assert r_std["note"] == r_pro["note"]
        assert std_console == pro_console
        assert std_console["settings"]["creator_mode"] == "v64_creator"
        assert "recent_events" not in std_console
        for result in (r_std, r_pro, limited):
            handoff = Path(result["v64_creator"]["frozen_session_dir"])
            files = [p.relative_to(handoff).as_posix() for p in handoff.rglob('*') if p.is_file()]
            assert files == ["frozen/impression_final.md"]
            card = (handoff / files[0]).read_text(encoding="utf-8")
            assert all(word not in card.lower() for word in ("standard", "pro mode", "critique", "not_critiqued"))
            assert "quality_status" not in json.dumps(result)
        assert len(list((state / 'v64_sessions').glob('*/frozen/impression_final.json'))) == 3
        assert r_std["atmosphere"]["luma"] == 48.0
        assert r_pro["atmosphere"]["luma"] == 52.0
        assert r_std["v64_creator"]["verified"] is True
        assert r_pro["v64_creator"]["verified"] is True
        assert "alternative_peaks" in r_std["v64_creator"]["lighting_p7"]


def test_v64_official_rules_zero_keyword_lighting_weakest_link_veto_and_multi_round_reflect(tmp_path: Path) -> None:
    """Verify the 4 official V6.4 closed-loop rules:
      1. Zero-keyword physics back-propagation: dark lighting that causes unfixable merges triggers
         switch to clearer P7 memory peak EVEN WHEN `physical_lighting_cues.has_low_key` is True.
      2. Outer `vo_v6_reflect` weakest-link veto: a single bad eye (`entropy=0.91`) fails even if
         `mean_gap_rad=0.50 < 0.52`, and recommends revision up to `max_rounds=3` (not capped at 1!).
      3. Per-worker isolated env overrides (`VISUALOCEAN_CREATOR_MODE`, `VISUALOCEAN_STRENGTH`, `VISUALOCEAN_SCOPE`).
    """
    from unittest.mock import MagicMock, patch
    from PIL import Image
    from v6 import visualocean_v6_mcp as mcp

    # 1. Zero-keyword physics back-propagation in inner Pro critique
    critic = ScopeCritiqueEngine()
    dark_mode = {"mean_luma": 16.6, "weight": 5000.0, "sky_palette": ["#0c2424"], "ground_palette": ["#242424"]}
    clear_mode = {"mean_luma": 35.5, "weight": 5159.0, "sky_palette": ["#9cb4cc"], "ground_palette": ["#9c9c84"]}
    steps_dark = {
        "02_scope": {
            "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"},
            "physical_lighting_cues": {"has_low_key": True, "cues": ["low_key:黄昏"]},
            "scope_lens": {"checks": ["unrequested_low_key_visibility", "fg_bg_color_merge"]},
        },
        "06a_lighting": {
            "selected_lighting_mode": dark_mode,
            "alternative_lighting_modes": [clear_mode],
        },
        "06b_color": {
            "object_colors": [
                {"cue": "海浪", "physical_role": "independent_object", "selected_swatch": {"hex": "#545454", "lab": hex_to_lab("#545454").tolist()}, "alternative_swatches": []},
                {"cue": "帆船", "physical_role": "independent_object", "selected_swatch": {"hex": "#4c4c4c", "lab": hex_to_lab("#4c4c4c").tolist()}, "alternative_swatches": []},
            ]
        },
    }
    rep = critic.evaluate(SimpleNamespace(read_latest=lambda k: steps_dark.get(k, {})))
    assert "06a_lighting" in rep["target_steps"], f"Expected zero-keyword lighting back-propagation, got {rep}"

    # 2. Outer `vo_v6_reflect` weakest-link veto + multi-round loop (rounds 1 -> 2 -> 3)
    chars = tmp_path / "chars"
    state = tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    bdir.mkdir(parents=True)
    for fn in mcp._BUNDLE_FILES:
        (bdir / fn).write_bytes(b"placeholder")
    shot = tmp_path / "render.png"
    Image.new("RGB", (64, 64), (45, 75, 95)).save(shot)

    fake_engine = MagicMock()
    fake_engine.reflect_3d.return_value = {
        "settled": True,  # Old V6.2 single-average logic would falsely pass 0.5038 < 0.52!
        "mean_gap_rad": 0.5038,
        "eye_gaps": {"comp": 0.46, "color": 0.50, "material": 0.32, "space": 0.32, "entropy": 0.9124},
        "spatial_valley_alerts": [],
    }

    with patch.multiple(
        mcp,
        SHARED_STATE_DIR=state,
        SETTINGS_PATH=state / "runtime_settings.json",
        EVENTS_PATH=state / "live_events.jsonl",
    ), patch.dict(os.environ, {"VISUALOCEAN_WORKSPACE_DIR": str(tmp_path)}, clear=False):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)
        svc._scope_states["surf_arm"] = {
            "scope": "surf_arm", "rev": "abcd1234", "character": "B1_27yr_V6.4",
            "strength": 100, "hdr_mode": "auto", "palette": ["#3c2424", "#9cb4cc"],
            "entity_palettes": [], "design_tokens": {}, "blueprint": {},
            "v64_frozen": {"lighting_luma": 35.5, "frozen_session_dir": str(tmp_path)},
        }
        with patch.object(svc, "_get_engine", return_value=fake_engine), \
                patch.object(svc, "_encode_text_cached", return_value=np.zeros(768, dtype=np.float32)), \
                patch.object(svc.eyes, "encode_image_7eyes_and_layered", return_value=({}, {"luminance": {"mean": 42.0}, "warm_cool_index": 0.05})):
            r1 = svc.reflect(character="B1_27yr_V6.4", scope="surf_arm", strength=100, image_path=str(shot), task_prompt="surf", round_idx=1, max_rounds=3)
            r2 = svc.reflect(character="B1_27yr_V6.4", scope="surf_arm", strength=100, image_path=str(shot), task_prompt="surf", round_idx=2, max_rounds=3)
            r3 = svc.reflect(character="B1_27yr_V6.4", scope="surf_arm", strength=100, image_path=str(shot), task_prompt="surf", round_idx=3, max_rounds=3)

        assert r1["settled"] is False and r1["needs_revision"] is True and r1["next_round"] == 2
        assert r2["settled"] is False and r2["needs_revision"] is True and r2["next_round"] == 3
        assert r3["settled"] is False and r3["needs_revision"] is False and r3["next_round"] == 3
        assert any(d["dimension"] == "entropy" for d in r1["v64_craft_audit"]["failed_dimensions"])
        assert r1["v64_craft_audit"]["regression_brake"]["regressed"] is False

        # 2b. Pure-score Regression Brake: if R2 degrades vs R1 (0.48 -> 0.56), trigger revert warning;
        # if R3 still degraded at max_rounds, set recommend_revert_to_best=True pointing to R1!
        svc._scope_states["brake_arm"] = {
            "scope": "brake_arm", "rev": "bbbb1234", "character": "B1_27yr_V6.4",
            "strength": 80, "hdr_mode": "auto", "palette": ["#3c2424", "#9cb4cc"],
            "entity_palettes": [], "design_tokens": {}, "blueprint": {},
            "reflect_count": 0, "reflect_history": [],
            "v64_frozen": {"lighting_luma": 35.5, "frozen_session_dir": str(tmp_path)},
        }
        seq_refl = [
            {"settled": False, "mean_gap_rad": 0.483, "eye_gaps": {"comp": 0.45, "color": 0.34, "material": 0.25, "space": 0.58, "entropy": 0.76}, "spatial_valley_alerts": []},
            {"settled": False, "mean_gap_rad": 0.560, "eye_gaps": {"comp": 0.72, "color": 0.40, "material": 0.26, "space": 0.50, "entropy": 0.80}, "spatial_valley_alerts": []},
            {"settled": False, "mean_gap_rad": 0.620, "eye_gaps": {"comp": 0.88, "color": 0.38, "material": 0.28, "space": 0.55, "entropy": 1.02}, "spatial_valley_alerts": []},
        ]
        fake_engine.reflect_3d.side_effect = seq_refl
        with patch.object(svc, "_get_engine", return_value=fake_engine), \
                patch.object(svc, "_encode_text_cached", return_value=np.zeros(768, dtype=np.float32)), \
                patch.object(svc.eyes, "encode_image_7eyes_and_layered", return_value=({}, {"luminance": {"mean": 45.0}, "warm_cool_index": 0.0})):
            b1 = svc.reflect(character="B1_27yr_V6.4", scope="brake_arm", strength=80, image_path=str(shot), task_prompt="fps", round_idx=1, max_rounds=3)
            b2 = svc.reflect(character="B1_27yr_V6.4", scope="brake_arm", strength=80, image_path=str(shot), task_prompt="fps", round_idx=2, max_rounds=3)
            b3 = svc.reflect(character="B1_27yr_V6.4", scope="brake_arm", strength=80, image_path=str(shot), task_prompt="fps", round_idx=3, max_rounds=3)
        assert b1["v64_craft_audit"]["regression_brake"]["regressed"] is False
        assert b2["v64_craft_audit"]["regression_brake"]["regressed"] is True
        assert b2["v64_craft_audit"]["regression_brake"]["best_round"] == 1
        assert "REGRESSION BRAKE" in b2["soft_guidance"]["guidance_text"]
        assert "REVERT" in b2["soft_guidance"]["guidance_text"]
        assert b3["v64_craft_audit"]["regression_brake"]["regressed"] is True
        assert b3["v64_craft_audit"]["regression_brake"]["recommend_revert_to_best"] is True
        assert "RESTORE" in b3["soft_guidance"]["guidance_text"]

        # 3. Worker override isolation without mutating global settings
        eff_args = mcp._apply_worker_overrides_to_args(
            "vo_v6_conceive",
            {"task_prompt": "surf"},
            {"VISUALOCEAN_CREATOR_MODE": "pro", "VISUALOCEAN_STRENGTH": "100", "VISUALOCEAN_SCOPE": "arm_high"},
        )
        assert eff_args["creator_mode"] == "pro"
        assert eff_args["strength"] == 100
        assert eff_args["scope"] == "arm_high"


def test_promax_four_pillars_blueprint_stage_gate_hud_and_complexity_audit(tmp_path: Path) -> None:
    """Verify all 4 ProMAX pillars end-to-end (zero hardcoded neon/style words):
      1. Structural Blueprint (`promax_blueprint.structural_blueprints` + `vo_v6_decompose_archetype`)
      2. 4-Stage Progressive Construction Gate (`vo_v6_layer_step_recall` audits & unlocks Stages 1..4)
      3. Data-Driven 2D HUD Layout Schema (`conceive` + `spatial_prior`)
      4. Pure-CPU Visual Complexity Audit (`vo_v6_reflect` flags flat untextured box frame and passes rich textured frame)
    """
    from unittest.mock import MagicMock, patch
    from PIL import Image, ImageDraw
    from v6 import visualocean_v6_mcp as mcp
    from v6.promax_blueprint import audit_visual_complexity

    # Pillar 4: CPU Visual Complexity Audit cleanly separates flat solid blocks vs rich architectural detail
    flat_img = tmp_path / "flat_lowpoly.png"
    im_flat = Image.new("RGB", (640, 360), (180, 192, 188))
    dr_f = ImageDraw.Draw(im_flat)
    dr_f.rectangle([40, 160, 220, 320], fill=(132, 146, 138))
    dr_f.rectangle([280, 140, 560, 260], fill=(210, 206, 192))
    im_flat.save(flat_img)
    c_flat = audit_visual_complexity(flat_img, expected_detail_share=0.50)
    assert c_flat["is_visually_sparse"] is True
    assert c_flat["midground_flat_patch_ratio"] > c_flat["flat_patch_threshold"]
    assert len(c_flat["barren_zones"]) >= 1

    rich_img = tmp_path / "rich_scene.png"
    rng = np.random.default_rng(7)
    arr_r = np.zeros((360, 640, 3), dtype=np.uint8)
    for y in range(0, 360, 8):
        for x in range(0, 640, 10):
            base = int(rng.integers(55, 205))
            arr_r[y:y+6, x:x+8, 0] = base
            arr_r[y:y+6, x:x+8, 1] = min(255, int(base * 0.92))
            arr_r[y:y+6, x:x+8, 2] = max(0, int(base * 0.80))
    Image.fromarray(arr_r).save(rich_img)
    c_rich = audit_visual_complexity(rich_img, expected_detail_share=0.50)
    assert c_rich["is_visually_sparse"] is False

    # Pillars 1, 2, 3, 4 wired through MCP service in `promax` mode
    chars = tmp_path / "chars"
    state = tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    bdir.mkdir(parents=True)
    for fn in mcp._BUNDLE_FILES:
        (bdir / fn).write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.safetensors").write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.json.gz").write_bytes(b"placeholder")

    fake_v64 = MagicMock()
    fake_v64.index = MagicMock(available=False)
    def _fake_run_session(raw_prompt, session_dir, mode="pro", max_critique_rounds=2):
        sd = Path(session_dir)
        (sd / "frozen").mkdir(parents=True, exist_ok=True)
        fp_json = sd / "frozen" / "impression_final.json"
        fp_md = sd / "frozen" / "impression_final.md"
        doc = {
            "steps": {
                "02_scope": {"interactive_scope": True, "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"}, "confidence_routing": {"primary_lid": 13, "fallback_lids": []}},
                "03_composition": {"space_3d": {"camera": {"fov_x_deg": 75.0, "horizon_y_norm": 0.48, "pitch_deg": -2.0}}, "plane_2d": {"horizon_y": 0.48, "sky_band_y": [0.0, 0.48], "ground_band_y": [0.48, 1.0]}},
                "04_objects": {"entities": [{"cue": "掩体墙体", "display_label": "wall", "physical_role": "independent_object", "pos_3d": [0, 0, 5], "projected_2d_center": [0.5, 0.55], "z_order": 1}]},
                "05_forms_details": {"entity_forms": [{"cue": "掩体墙体", "pbr_material": {"roughness": 0.62, "metallic_calibrated": 0.14, "emissive": 0.02}, "silhouette_geometry": {"aspect_wh": 1.6, "has_sam2_anatomy": True, "vertical_6slices": [{"zone": "bottom", "width_ratio": 0.9, "fill_ratio": 0.85, "rel_luma_profile": 0.35}, {"zone": "center", "width_ratio": 0.7, "fill_ratio": 0.78, "rel_luma_profile": 0.52}, {"zone": "top", "width_ratio": 0.5, "fill_ratio": 0.42, "rel_luma_profile": 0.68}], "sub_blobs": [{"uv_center": [0.5, 0.4], "uv_span": [0.3, 0.2], "rel_luma_contrast": -0.18, "area_ratio": 0.14}]}, "texture_entropy": {"detail_density": "high"}}]},
                "06a_lighting": {"selected_lighting_mode": {"source_island_lid": 13, "mean_luma": 54.1, "warm_cool_index": 0.09, "sky_palette": ["#cce4e4"], "ground_palette": ["#8c8478"], "scene_palette": ["#3c2424", "#543c3c", "#c7bf94"]}, "alternative_lighting_modes": [], "greybox_form_profile": {"mean_roughness": 0.58, "high_detail_share": 0.55}, "hdr_reference": {"active": False, "key_fill_ratio": 2.0}},
                "06b_color": {"scene_color_range_hexes": ["#3c2424", "#242424", "#543c3c", "#c7bf94", "#f5f3ef"], "object_colors": [{"cue": "掩体墙体", "selected_swatch": {"hex": "#543c3c"}, "apparent_lit_hex": "#6a5252", "alternative_swatches": []}]},
            },
            "unresolved_issues": [],
        }
        fp_json.write_text(json.dumps(doc), encoding="utf-8")
        fp_md.write_text("# frozen\n", encoding="utf-8")
        return {"frozen_paths": {"impression_json": str(fp_json), "impression_md": str(fp_md)}, "verify": {"ok": True}, "quality_status": "passed"}
    fake_v64.run_session.side_effect = _fake_run_session

    fake_eng = MagicMock()
    fake_eng.query_spatial_prior.return_value = {"subject_matched": {"label": "wall"}, "target_matched": {"label": "crate"}, "multimodal_peaks": []}
    fake_eng.incremental_layer_recall.return_value = {"delta_entities": []}
    fake_eng.reflect_3d.return_value = {"settled": True, "mean_gap_rad": 0.38, "eye_gaps": {"comp": 0.35, "color": 0.28, "material": 0.22, "space": 0.30, "entropy": 0.42}, "spatial_valley_alerts": []}

    with patch.multiple(mcp, SHARED_STATE_DIR=state, SETTINGS_PATH=state / "runtime_settings.json", EVENTS_PATH=state / "live_events.jsonl"), \
            patch.dict(os.environ, {"VISUALOCEAN_WORKSPACE_DIR": str(tmp_path)}, clear=False):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)
        with patch.object(svc, "_get_v64_engine", return_value=fake_v64), \
                patch.object(svc, "_get_engine", return_value=fake_eng), \
                patch.object(svc, "_encode_text_cached", return_value=np.zeros(768, dtype=np.float32)), \
                patch.object(svc.eyes, "encode_image_7eyes_and_layered", return_value=({}, {"luminance": {"mean": 52.0}, "warm_cool_index": 0.05})):
            res_c = svc.conceive(task_prompt="Godot 4 3D FPS", creator_mode="promax", scope="pm_test", strength=100)
            assert "promax_blueprint" in res_c
            assert res_c["promax_blueprint"]["recommended_strength"] == 100
            assert len(res_c["promax_blueprint"]["structural_blueprints"]) == 1
            assert res_c["promax_blueprint"]["structural_blueprints"][0]["target_submesh_count"] >= 6
            assert res_c["promax_blueprint"]["construction_plan"]["stage_gate"]["total_stages"] == 4
            assert res_c["promax_blueprint"]["emergent_hud_recall"]["hud_emergent"] is True
            assert len(res_c["promax_blueprint"]["emergent_hud_recall"]["peripheral_zones"]) >= 4

            # Non-game pure photo scene must NOT invent synthetic HUD overlays!
            from v6.promax_blueprint import recall_emergent_hud_from_memory
            no_hud = recall_emergent_hud_from_memory(
                v64_engine=None,
                spontaneous_medium={"dominant_spontaneous_medium": "photo_real", "emergent_weights": {"photo_real": 0.9, "game_virtual": 0.05}},
                plane_2d={"horizon_y": 0.5},
                design_tokens={},
                interactive_scope=False,
            )
            assert no_hud["hud_emergent"] is False

            res_dec = svc.decompose_archetype(phrase="industrial guard tower", scope="pm_test", strength=100)
            assert res_dec["structural_blueprint"]["target_submesh_count"] >= 6

            res_sp = svc.spatial_prior(subject_phrase="wall", target_phrase="crate", scope="pm_test")
            assert "emergent_hud_recall" in res_sp

            # Stage 1 gate rejects empty 1-line stub and passes rich procedural output
            st_fail = svc.layer_step_recall(completed_role="stage_1", next_role="stage_2", completed_layer_output="BoxMesh()", scope="pm_test")
            assert st_fail["promax_stage_audit"]["passed"] is False
            rich_code = "\n".join(["MeshInstance3D BoxMesh CylinderMesh StandardMaterial3D DirectionalLight3D OmniLight3D"] * 4)
            st_ok = svc.layer_step_recall(completed_role="stage_1", next_role="stage_2", completed_layer_output=rich_code, scope="pm_test")
            assert st_ok["promax_stage_audit"]["passed"] is True
            assert 1 in st_ok["promax_stage_audit"]["completed_stages"]

            # Reflect in ProMAX mode flags flat_lowpoly.png via visual_complexity_gap even when 7-eye mean_gap=0.38!
            r_flat = svc.reflect(image_path=str(flat_img), task_prompt="fps", scope="pm_test", round_idx=1)
            assert r_flat["settled"] is False
            assert any(d["dimension"] == "visual_complexity" for d in r_flat["v64_craft_audit"]["failed_dimensions"])
            assert r_flat["v64_craft_audit"]["visual_complexity_audit"]["is_visually_sparse"] is True


def test_promaaaaaax_foveated_recall_and_multiscale_frequency_spectrum(tmp_path: Path) -> None:
    """Verify ProMAAAAAAX pure-memory additions on top of ProMAX:
      1. Multi-Scale Spatial Frequency Spectrum (Low / Mid / High 3-band DoG) derived purely from Entropy Eye
         (relaxes automatically for low-entropy minimalist memories, catches untextured flat plastic on rich memories).
      2. Foveated Multi-Scale Recall (3 visual-saliency local crops + real local 7-eye micro-reflection on center fovea).
      3. `frozen_impression_anchor` exposed in `vo_v6_reflect` so models can cross-check their frozen cache.
    """
    from unittest.mock import MagicMock, patch
    from PIL import Image, ImageDraw
    from v6 import visualocean_v6_mcp as mcp
    from v6.promax_blueprint import (
        audit_foveated_multiscale,
        derive_entropy_reference_spectrum,
    )

    # 1. Pure memory scaling: minimalist (<0.28) vs high-entropy character memory
    ref_min = derive_entropy_reference_spectrum([{"entropy_eye": {"edge_sharpness": 0.02, "fine_grain_rms": 0.008, "entropy_demand": 0.20}}])
    ref_rich = derive_entropy_reference_spectrum([{"entropy_eye": {"edge_sharpness": 0.11, "fine_grain_rms": 0.042, "entropy_demand": 0.80}}])
    assert ref_min["min_high_micro_texture_coverage"] <= 0.08
    assert ref_rich["min_high_micro_texture_coverage"] >= 0.28
    assert ref_rich["min_mid_structure_coverage"] >= 0.42

    # 2. Untextured flat boxes fail micro-texture & foveated audit; richly grained texture passes
    flat_img = tmp_path / "plastic_boxes.png"
    im_flat = Image.new("RGB", (640, 360), (150, 158, 162))
    dr = ImageDraw.Draw(im_flat)
    for bx in range(40, 560, 85):
        dr.rectangle([bx, 130, bx + 55, 290], fill=(108, 102, 96))
    im_flat.save(flat_img)

    a_flat = audit_foveated_multiscale(flat_img, ref_spectrum=ref_rich, horizon_y=0.48)
    assert a_flat["passed"] is False
    codes_flat = {i["code"] for i in a_flat["issues"]}
    assert "high_freq_micro_texture_deficit" in codes_flat
    assert "foveated_local_detail_gap" in codes_flat
    assert len(a_flat["fovea_crops"]) == 3

    rich_img = tmp_path / "textured_scene.png"
    rng = np.random.default_rng(42)
    base = np.zeros((360, 640, 3), dtype=np.float32)
    # Macro + mid structural ribs + fine micro surface grain
    for y in range(0, 360, 12):
        for x in range(0, 640, 16):
            v = float(rng.integers(60, 195))
            base[y:y+10, x:x+14, :] = [v, v * 0.94, v * 0.86]
    grain = rng.normal(0.0, 16.0, size=(360, 640, 1))
    arr_rich = np.clip(base + grain, 0, 255).astype(np.uint8)
    Image.fromarray(arr_rich).save(rich_img)

    a_rich = audit_foveated_multiscale(rich_img, ref_spectrum=ref_rich, horizon_y=0.48)
    assert a_rich["passed"] is True, f"Expected textured scene to pass, got {a_rich['issues']}"

    # 3. Full MCP service wiring in `promaaaaaax` mode (including local 7-eye center fovea + frozen_impression_anchor)
    chars = tmp_path / "chars"
    state = tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    bdir.mkdir(parents=True)
    for fn in mcp._BUNDLE_FILES:
        (bdir / fn).write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.safetensors").write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.json.gz").write_bytes(b"placeholder")

    fake_v64 = MagicMock()
    fake_v64.index = MagicMock(available=False)
    def _fake_run(raw_prompt, session_dir, mode="pro", max_critique_rounds=2):
        sd = Path(session_dir)
        (sd / "frozen").mkdir(parents=True, exist_ok=True)
        fp_json = sd / "frozen" / "impression_final.json"
        fp_md = sd / "frozen" / "impression_final.md"
        doc = {
            "steps": {
                "02_scope": {"interactive_scope": True, "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"}, "confidence_routing": {"primary_lid": 13, "fallback_lids": []}},
                "03_composition": {"space_3d": {"camera": {"fov_x_deg": 75.0, "horizon_y_norm": 0.48, "pitch_deg": -2.0}}, "plane_2d": {"horizon_y": 0.48, "sky_band_y": [0.0, 0.48], "ground_band_y": [0.48, 1.0]}},
                "04_objects": {"entities": [{"cue": "掩体墙体", "display_label": "wall", "physical_role": "independent_object", "pos_3d": [0, 0, 5], "projected_2d_center": [0.5, 0.55], "z_order": 1}]},
                "05_forms_details": {"entity_forms": [{"cue": "掩体墙体", "pbr_material": {"roughness": 0.62, "metallic_calibrated": 0.14, "emissive": 0.02}, "silhouette_geometry": {"aspect_wh": 1.6}, "texture_entropy": {"detail_density": "high", "edge_sharpness": 0.11, "fine_grain_rms": 0.042}}]},
                "06a_lighting": {"selected_lighting_mode": {"source_island_lid": 13, "mean_luma": 54.1, "warm_cool_index": 0.09, "sky_palette": ["#cce4e4"], "ground_palette": ["#8c8478"], "scene_palette": ["#3c2424", "#543c3c", "#c7bf94"]}, "alternative_lighting_modes": [], "greybox_form_profile": {"mean_roughness": 0.58, "high_detail_share": 0.60}, "hdr_reference": {"active": False, "key_fill_ratio": 2.0}},
                "06b_color": {"scene_color_range_hexes": ["#3c2424", "#242424", "#543c3c", "#c7bf94", "#f5f3ef"], "object_colors": [{"cue": "掩体墙体", "selected_swatch": {"hex": "#543c3c"}, "apparent_lit_hex": "#6a5252", "alternative_swatches": []}]},
            },
            "unresolved_issues": [],
        }
        fp_json.write_text(json.dumps(doc), encoding="utf-8")
        fp_md.write_text("# frozen\n", encoding="utf-8")
        return {"frozen_paths": {"impression_json": str(fp_json), "impression_md": str(fp_md)}, "verify": {"ok": True}, "quality_status": "passed"}
    fake_v64.run_session.side_effect = _fake_run

    fake_eng = MagicMock()
    fake_eng.reflect_3d.return_value = {"settled": True, "mean_gap_rad": 0.36, "eye_gaps": {"comp": 0.32, "color": 0.25, "material": 0.24, "space": 0.28, "entropy": 0.38}, "spatial_valley_alerts": []}

    with patch.multiple(mcp, SHARED_STATE_DIR=state, SETTINGS_PATH=state / "runtime_settings.json", EVENTS_PATH=state / "live_events.jsonl"), \
            patch.dict(os.environ, {"VISUALOCEAN_WORKSPACE_DIR": str(tmp_path)}, clear=False):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)
        assert mcp._normalize_creator_mode("ProMAAAAAAX") == "promaaaaaax"
        assert mcp._normalize_creator_mode("promax_ultra") == "promaaaaaax"
        with patch.object(svc, "_get_v64_engine", return_value=fake_v64), \
                patch.object(svc, "_get_engine", return_value=fake_eng), \
                patch.object(svc, "_encode_text_cached", return_value=np.zeros(768, dtype=np.float32)), \
                patch.object(svc.eyes, "encode_image_7eyes_and_layered", return_value=({}, {"luminance": {"mean": 52.0}, "warm_cool_index": 0.05})):
            rc = svc.conceive(task_prompt="Godot 4 3D FPS", creator_mode="promaaaaaax", scope="pmax_ultra", strength=100)
            assert rc["promax_blueprint"]["mode"] == "promaaaaaax"
            assert "foveated_multiscale_prior" in rc["promax_blueprint"]
            assert rc["promax_blueprint"]["foveated_multiscale_prior"]["foveated_recall_active"] is True

            rr = svc.reflect(image_path=str(flat_img), task_prompt="fps", scope="pmax_ultra", round_idx=1)
            assert rr["settled"] is False
            assert rr["max_rounds"] == 5
            assert rr["gate_status"] == "REVISION_REQUIRED"
            assert "foveated_multiscale_audit" in rr["v64_craft_audit"]
            assert rr["v64_craft_audit"]["foveated_multiscale_audit"]["passed"] is False
            # Local 7-eye neural micro-reflection ran on center_focal_fovea (so reflect_3d called twice: global + center fovea!)
            assert fake_eng.reflect_3d.call_count == 2
            assert isinstance(rr["v64_craft_audit"]["foveated_multiscale_audit"]["local_center_7eye"], dict)
            assert rr["frozen_impression_anchor"]["impression_md"].endswith("impression_final.md")
            assert rr["frozen_impression_anchor"]["target_lighting_luma"] == 54.1

            # A silent audit validates paths but must not spend the next round.
            silent = svc.reflect(image_path=str(flat_img), scope="pmax_ultra", strength=0, round_idx=5)
            assert not silent["active"] and silent["round_evaluated"] == 1
            # Round 2 & 3 with same flat image must trigger STAGNATION DETECTED and NOT get a Round-3 free pass!
            rr2 = svc.reflect(image_path=str(flat_img), task_prompt="fps", scope="pmax_ultra", round_idx=1)
            assert rr2["round_evaluated"] == 2
            assert rr2["v64_craft_audit"]["elastic_gate"]["stagnation_detected"] is True
            assert "STAGNATION DETECTED" in rr2["soft_guidance"]["guidance_text"]
            rr3 = svc.reflect(image_path=str(flat_img), task_prompt="fps", scope="pmax_ultra", round_idx=3)
            assert rr3["needs_revision"] is True and rr3["next_round"] == 4
            assert rr3["gate_status"] == "REVISION_REQUIRED"

            # As soon as Round 4 genuinely improves to rich textured image, elastic gate immediately PASSES!
            rr4 = svc.reflect(image_path=str(rich_img), task_prompt="fps", scope="pmax_ultra", round_idx=4)
            assert rr4["gate_status"] == "PASSED"
            assert rr4["needs_revision"] is False
            assert rr4["v64_craft_audit"]["hud_zones_masked_for_3d_eval"] is True

            for hint in (5, 1, 6):
                capped = svc.reflect(image_path=str(flat_img), scope="pmax_ultra", round_idx=hint, max_rounds=6)
                assert capped["gate_status"] == "UNRESOLVED_AT_CAP"
                assert not capped["needs_revision"] and not capped["soft_guidance"]["hard_binding"]
                assert capped["round_evaluated"] == capped["max_rounds"] == 5
            assert fake_eng.reflect_3d.call_count == 10  # two evaluations per active round, exactly five rounds
            svc.app_control(action="set_creator_mode", creator_mode="pro")
            normal = svc.reflect(image_path=str(flat_img), scope="pmax_ultra")
            assert "gate_status" not in normal and normal["max_rounds"] == 3 and normal["round_evaluated"] == 1

    # 4. Verify the 4 universal MCP pipeline fixes directly:
    # (a) Godot Color("RRGGBB") without '#' is now recognized by code color lexer
    from v6.design_tokens import extract_color_literals_from_text
    lits = extract_color_literals_from_text('var a = Color("ffbfa3")\nvar b = Color.html("543c3c")\nvar c = Color("#3c2424")')
    hexes = [x["hex"] for x in lits]
    assert "#ffbfa3" in hexes and "#543c3c" in hexes and "#3c2424" in hexes and len(hexes) == 3

    # (b) English UI/control boilerplate never steals physical entity slots
    en_cues = extract_neutral_visual_cues(
        "Godot 4 3D first-person shooter game with WASD movement, mouse look, space jump, ground, wall cover, height structures, "
        "win and lose conditions, main menu, assault rifle, shotgun, melee enemy"
    )
    assert any("ground" in c for c in en_cues) and any("wall cover" in c for c in en_cues) and any("assault rifle" in c for c in en_cues)
    assert all(bad not in " ".join(en_cues).lower() for bad in ("mouse look", "space jump", "main menu", "win and lose"))

    # (c) Code density audit counts factory/loop mesh instances & procedural texture generators (including MeshKit!)
    from v6.promax_blueprint import audit_project_code_density, extract_foveated_crops
    gd_sample = tmp_path / "sample.gd"
    gd_sample.write_text(
        'var fn = FastNoiseLite.new()\nvar nt = NoiseTexture2D.new()\n'
        'for i in range(10):\n    MeshKit.add_box(root, Vector3.ONE, MeshKit.mat("wall"))\n',
        encoding="utf-8",
    )
    cd = audit_project_code_density([gd_sample])
    assert cd["estimated_mesh_instances"] >= 10
    assert cd["effective_material_setups"] >= 1
    assert cd["procedural_texture_setups"] >= 2

    # (d) Sky-clamped fovea crops stay below the empty sky band
    fcrops = extract_foveated_crops(rich_img, horizon_y=0.48)
    for fc in fcrops:
        if fc["fovea_id"] != "center_focal_fovea":
            assert fc["norm_box_xyxy"][1] >= 0.25


def test_game_subject_alone_cannot_authorize_an_overlay() -> None:
    from v6 import promax_blueprint as pm

    # Simulate the same strong character prior across different output media.
    # The encoder is deliberately independent of subject keywords.
    queries = {s: [1., 0.] for s in pm._PLAYABLE_OUTPUT}
    queries.update({s: [0., 1.] for s in pm._NON_OVERLAY_OUTPUT})
    engine = SimpleNamespace(encode_text=queries.__getitem__)
    cases = [
        ('Photograph of an arcade machine', [0.4, 0.9], False),
        ('a photo of a handheld video game console on a desk', [0.5, 0.8], False),
        ('a screenshot of a dashboard for a finance app', [0.65, 0.75], False),
        ('ambiguous output', [1., 1.], False),
        ('Game interface with menus', [0.95, 0.5], True),
    ]
    for prompt, vector, expected in cases:
        queries[prompt.casefold()] = vector
        result = pm.recall_emergent_hud_from_memory(
            v64_engine=engine, raw_prompt=prompt, plane_2d={}, design_tokens={},
            spontaneous_medium={'dominant_spontaneous_medium': 'game_virtual',
                                'emergent_weights': {'game_virtual': 0.89, 'lived_reality': 0.11}},
            interactive_scope=not expected,  # contrary semantic evidence wins
        )
        assert result['hud_emergent'] is expected, prompt


def test_code_density_only_counts_source_evidence(tmp_path: Path) -> None:
    from v6.promax_blueprint import audit_project_code_density, audit_stage_output
    from v6.design_tokens import extract_color_literals_from_text
    from v6.source_scan import source_evidence

    bait = 'instance_count = 500; new THREE.Mesh(); MeshKit.mat(); FastNoiseLite.new(); NoiseTexture2D.new()'
    page, gd, raw = tmp_path / 'demo.html', tmp_path / 'scene.gd', tmp_path / 'sample.json'
    page.write_text(
        f'<!-- {bait} --><p>{bait}</p><script type="application/json">{bait}</script>'
        f'<template><script>{bait}</script></template><script src="x">{bait}</script>'
        f'<script type="module">/*{bait}*/ const hint=`{bait}`; // {bait}\n</script>', encoding='utf-8')
    gd.write_text(f'# {bait}\nvar doc = """{bait}"""\n', encoding='utf-8')
    raw.write_text(json.dumps({'notes': bait}), encoding='utf-8')
    inert = audit_project_code_density([page, gd, raw])
    for key in ('estimated_mesh_instances', 'effective_material_setups', 'procedural_texture_setups'):
        assert inert[key] == 0, key
    assert not audit_stage_output(2, f'<!-- {bait} -->', 3)['passed']

    page.write_text(f'<script>const link = "https://test.invalid/"; new THREE.Mesh(); /* {bait} */</script>', encoding='utf-8')
    live = 'var paint = Color("#abc123") # Color("000000")\nvar other = Color("ffbfa3")\n'
    gd.write_text(live + 'var mat = StandardMaterial3D.new()\nvar n = FastNoiseLite.new()', encoding='utf-8')
    resource = tmp_path / 'demo.tscn'
    resource.write_text('[node name="body" type="MeshInstance3D"]\n; [node type="BoxMesh"]', encoding='utf-8')
    active = audit_project_code_density([page, gd, resource])
    assert active['estimated_mesh_instances'] == 2
    assert active['effective_material_setups'] >= 1 and active['procedural_texture_setups'] == 1
    colors = extract_color_literals_from_text(source_evidence(live, '.gd', colors=True))
    assert [c['hex'] for c in colors] == ['#abc123', '#ffbfa3']


def test_no_mercy_hard_rules_strict_blocking_and_zero_convergence_shortcut(tmp_path: Path) -> None:
    """Verify PRO MAAAAAAAAAAX No Mercy mode:
      - Normalizes aliases ('PRO MAAAAAAAAAAX No Mercy', 'no_mercy', 'promaaaaaaaaaax_no_mercy').
      - Conceive injects `no_mercy_hard_rules` + `frozen_impression_digest` + hard-rule note.
      - Reflect sets `max_rounds=6`, `hard_binding=True`, blocks with `NO_MERCY_BLOCKED_DO_NOT_DELIVER`
        through Round 5 (ZERO convergence shortcut!), rejects cosmetic edits with `NO MERCY VIOLATION`,
        and immediately approves (`NO_MERCY_PASSED_APPROVED`) once all hard rules pass.
    """
    from unittest.mock import MagicMock, patch
    from PIL import Image, ImageDraw
    from v6 import visualocean_v6_mcp as mcp

    assert mcp._normalize_creator_mode("PRO MAAAAAAAAAAX No Mercy") == "promaaaaaaaaaax_no_mercy"
    assert mcp._normalize_creator_mode("no_mercy") == "promaaaaaaaaaax_no_mercy"

    flat_img = tmp_path / "flat.png"
    im_f = Image.new("RGB", (640, 360), (150, 158, 162))
    ImageDraw.Draw(im_f).rectangle([60, 160, 560, 310], fill=(104, 98, 92))
    im_f.save(flat_img)

    # Multi-scale structured architectural render (macro massing + mid panels/windows + micro surface grain)
    rich_img = tmp_path / "rich.png"
    rng = np.random.default_rng(99)
    im_r = Image.new("RGB", (640, 360), (170, 185, 195))
    dr_r = ImageDraw.Draw(im_r)
    dr_r.rectangle([0, 170, 640, 360], fill=(95, 86, 78))
    dr_r.rectangle([40, 90, 220, 340], fill=(72, 54, 48))
    dr_r.rectangle([250, 110, 460, 330], fill=(125, 110, 95))
    dr_r.rectangle([490, 75, 620, 350], fill=(58, 52, 50))
    for bx, by, bw, bh in [(40, 90, 180, 250), (250, 110, 210, 220), (490, 75, 130, 275)]:
        for wy in range(by + 16, by + bh - 20, 32):
            for wx in range(bx + 14, bx + bw - 20, 28):
                dr_r.rectangle([wx, wy, wx + 16, wy + 20], fill=(165, 155, 135), outline=(40, 32, 28))
        for ry in range(by, by + bh, 48):
            dr_r.line([bx, ry, bx + bw, ry], fill=(45, 38, 34), width=3)
    yy_r, xx_r = np.mgrid[0:360, 0:640].astype(np.float32)
    shade_r = (0.75 + 0.50 * (xx_r / 640.0))[:, :, None]
    arr_r = np.clip(np.asarray(im_r, dtype=np.float32) * shade_r + rng.normal(0.0, 6.5, size=(360, 640, 1)), 0, 255).astype(np.uint8)
    Image.fromarray(arr_r).save(rich_img)

    # Pure random noise image (must be REJECTED by 3-band balance even with compliant code!)
    noise_img = tmp_path / "noise.png"
    Image.fromarray(rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)).save(noise_img)

    chars, state = tmp_path / "chars", tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    bdir.mkdir(parents=True)
    for fn in mcp._BUNDLE_FILES:
        (bdir / fn).write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.safetensors").write_bytes(b"placeholder")
    (bdir / "v64_seven_eye_entities.json.gz").write_bytes(b"placeholder")

    fake_v64 = MagicMock()
    fake_v64.seven_eye = MagicMock(available=False)
    fake_v64.index = MagicMock(available=False)
    def _fake_run(raw_prompt, session_dir, mode="pro", max_critique_rounds=2):
        sd = Path(session_dir)
        (sd / "frozen").mkdir(parents=True, exist_ok=True)
        fj, fm = sd / "frozen" / "impression_final.json", sd / "frozen" / "impression_final.md"
        fj.write_text(json.dumps({
            "steps": {
                "02_scope": {"interactive_scope": True, "spontaneous_medium": {"dominant_spontaneous_medium": "game_virtual"}, "confidence_routing": {"primary_lid": 13, "fallback_lids": []}},
                "03_composition": {"space_3d": {"camera": {"fov_x_deg": 75.0, "horizon_y_norm": 0.48, "pitch_deg": -2.0}}, "plane_2d": {"horizon_y": 0.48, "sky_band_y": [0.0, 0.48], "ground_band_y": [0.48, 1.0]}},
                "04_objects": {"entities": [{"cue": "掩体墙体", "display_label": "wall", "physical_role": "independent_object", "pos_3d": [0, 0, 5], "projected_2d_center": [0.5, 0.55], "z_order": 1}]},
                "05_forms_details": {"entity_forms": [{"cue": "掩体墙体", "pbr_material": {"roughness": 0.62, "metallic_calibrated": 0.14, "emissive": 0.02}, "silhouette_geometry": {"aspect_wh": 1.6}, "texture_entropy": {"detail_density": "high", "edge_sharpness": 0.11, "fine_grain_rms": 0.042}}]},
                "06a_lighting": {"selected_lighting_mode": {"source_island_lid": 13, "mean_luma": 54.1, "warm_cool_index": 0.09, "sky_palette": ["#cce4e4"], "ground_palette": ["#8c8478"], "scene_palette": ["#3c2424", "#543c3c", "#c7bf94"]}, "alternative_lighting_modes": [], "greybox_form_profile": {"mean_roughness": 0.58, "high_detail_share": 0.60}, "hdr_reference": {"active": False, "key_fill_ratio": 2.0}},
                "06b_color": {"scene_color_range_hexes": ["#3c2424", "#242424", "#543c3c", "#c7bf94", "#f5f3ef"], "object_colors": [{"cue": "掩体墙体", "selected_swatch": {"hex": "#543c3c"}, "apparent_lit_hex": "#6a5252", "alternative_swatches": []}]},
            },
            "unresolved_issues": [],
        }), encoding="utf-8")
        fm.write_text("# frozen\n", encoding="utf-8")
        return {"frozen_paths": {"impression_json": str(fj), "impression_md": str(fm)}, "verify": {"ok": True}, "quality_status": "passed"}
    fake_v64.run_session.side_effect = _fake_run
    fake_eng = MagicMock()
    fake_eng.reflect_3d.return_value = {"settled": True, "mean_gap_rad": 0.35, "eye_gaps": {"comp": 0.32, "color": 0.25, "material": 0.22, "space": 0.28, "entropy": 0.36}, "spatial_valley_alerts": []}

    with patch.multiple(mcp, SHARED_STATE_DIR=state, SETTINGS_PATH=state / "runtime_settings.json", EVENTS_PATH=state / "live_events.jsonl"), \
            patch.dict(os.environ, {"VISUALOCEAN_WORKSPACE_DIR": str(tmp_path)}, clear=False):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)
        # P0-3: Model-callable conceive MUST NOT authorize No Mercy while shared setting is standard/auto
        with pytest.raises(PermissionError):
            svc.conceive(task_prompt="Godot 4 3D FPS", creator_mode="promaaaaaaaaaax_no_mercy", scope="nm_unauth", strength=100)

        # Explicitly authorize No Mercy via user control plane (`app_control`)
        snap_nm = svc.app_control(action="set_creator_mode", creator_mode="promaaaaaaaaaax_no_mercy", strength=100)
        assert snap_nm["settings"]["creator_mode"] == "promaaaaaaaaaax_no_mercy"
        assert snap_nm["settings"]["interference_strength"] == 100

        # Prepare compliant source code (OKLab >= 90%, 0 off-palette, >= 2 procedural texture generators, rich geometry)
        good_code = tmp_path / "scene_good.gd"
        good_code.write_text(
            'const PAL_A = Color("#3c2424")\nconst PAL_B = Color("#543c3c")\nconst PAL_C = Color("#c7bf94")\n'
            'var n1 = FastNoiseLite.new()\nvar n2 = NoiseTexture2D.new()\nvar n3 = ImageTexture.new()\n'
            'var m1 = StandardMaterial3D.new()\nvar m2 = StandardMaterial3D.new()\nvar m3 = ShaderMaterial.new()\n'
            'var m4 = StandardMaterial3D.new()\n'
            'for i in range(40):\n    MeshKit.add_box(root, Vector3.ONE, MeshKit.mat("wall"))\n'
            '    MeshKit.add_cyl(root, Vector3.ONE, MeshKit.mat("trim"))\n',
            encoding="utf-8",
        )

        with patch.object(svc, "_get_v64_engine", return_value=fake_v64), \
                patch.object(svc, "_get_engine", return_value=fake_eng), \
                patch.object(svc, "_encode_text_cached", return_value=np.zeros(768, dtype=np.float32)), \
                patch.object(svc.eyes, "encode_image_7eyes_and_layered", return_value=({}, {"luminance": {"mean_luminance": 52.0}, "warm_cool_index": 0.05})):
            rc = svc.conceive(task_prompt="Godot 4 3D FPS", scope="nm_arm", strength=100)
            assert rc["promax_blueprint"]["mode"] == "promaaaaaaaaaax_no_mercy"
            assert rc["promax_blueprint"]["no_mercy_hard_rules"]["user_authorized_hard_enforcement"] is True
            assert "NO MERCY HARD-RULE MODE" in rc["note"]
            assert "weapon" not in rc["note"].lower() and "enemy" not in rc["note"].lower()

            # No scope cache (including after restart) may bypass the live control.
            for fresh in (svc, mcp.VisualOceanV62Service(chars_dir=chars)):
                for cold in ('default', 'module-a'):
                    missing = fresh.reflect(code_paths=[str(good_code)], scope=cold)
                    assert missing["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
                    assert not missing["settled"] and not missing["delivery_approved"]
                    assert missing["max_rounds"] == 6
                    dims = {d['dimension'] for d in missing['v64_craft_audit']['failed_dimensions']}
                    assert 'frozen_impression_anchor' in dims
                    assert fresh.reflect(image_path=str(rich_img), scope=cold)["round_evaluated"] == 2

            # P0-4: Code-only reflect MUST BE BLOCKED in No Mercy (cannot return settled=True!)
            r_code_only = svc.reflect(code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=1)
            assert r_code_only["settled"] is False
            assert r_code_only["max_rounds"] == 6
            assert r_code_only["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
            assert r_code_only["delivery_approved"] is False

            # P0-4: Image-only reflect without code_paths MUST BE BLOCKED in No Mercy
            r_img_only = svc.reflect(image_path=str(rich_img), task_prompt="fps", scope="nm_arm", round_idx=1)
            assert r_img_only["settled"] is False
            assert r_img_only["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
            assert r_img_only["delivery_approved"] is False

            assert r_img_only['round_evaluated'] == 2
            # New conception starts a new six-round audit. Deliberately repeated
            # hints within it below must never reset or reuse a consumed round.
            svc.conceive(task_prompt="Godot 4 3D FPS", creator_mode="standard", scope="nm_arm", strength=100)
            r1 = svc.reflect(image_path=str(flat_img), code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=1)
            assert r1['round_evaluated'] == 1
            assert r1["max_rounds"] == 6
            assert r1["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
            assert r1["soft_guidance"]["hard_binding"] is True
            assert r1["needs_revision"] is True

            r2 = svc.reflect(image_path=str(flat_img), code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=2)
            assert "NO MERCY VIOLATION: COSMETIC EDIT REJECTED" in r2["soft_guidance"]["guidance_text"]
            assert r2["needs_revision"] is True

            # P0-7: Unstructured pure random noise MUST BE BLOCKED (3-band balance catches noise!)
            r_noise = svc.reflect(image_path=str(noise_img), code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=2)
            assert r_noise["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
            assert r_noise["settled"] is False

            r3 = svc.reflect(image_path=str(rich_img), code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=3)
            assert r3["gate_status"] == "NO_MERCY_PASSED_APPROVED"
            assert r3["settled"] is True
            assert r3["delivery_approved"] is True
            assert r3["needs_revision"] is False

            # P0-4: Failing 7-eye dims MUST block No Mercy approval even on rich image + good code
            fake_eng.reflect_3d.return_value = {"settled": False, "mean_gap_rad": 0.62, "eye_gaps": {"comp": 0.72, "color": 0.68, "material": 0.22, "space": 0.65, "entropy": 0.36}, "spatial_valley_alerts": []}
            r_bad_eye = svc.reflect(image_path=str(rich_img), code_paths=[str(good_code)], task_prompt="fps", scope="nm_arm", round_idx=4)
            assert r_bad_eye["settled"] is False
            assert r_bad_eye["gate_status"] == "NO_MERCY_BLOCKED_DO_NOT_DELIVER"
            assert r_bad_eye["delivery_approved"] is False

            # P0-4: Explicit v6_blueprint MUST NOT erase frozen target_lighting_luma
            r_exp_bp = svc.reflect(
                image_path=str(rich_img),
                code_paths=[str(good_code)],
                v6_blueprint={"scene_atmosphere": {"chromatic_palette": ["#3c2424", "#543c3c", "#c7bf94"]}},
                task_prompt="fps",
                scope="nm_arm",
                round_idx=5,
            )
            assert r_exp_bp["v64_craft_audit"]["target_lighting_luma"] == 54.1
            assert r_exp_bp["round_evaluated"] == 6
            assert r_exp_bp["gate_status"] == "NO_MERCY_FAILED_AT_CAP"
            for hint in (1, 6, 99):
                stopped = svc.reflect(code_paths=[str(good_code)], scope='nm_arm', round_idx=hint, max_rounds=99)
                assert stopped["gate_status"] == "NO_MERCY_FAILED_AT_CAP" and stopped["round_evaluated"] == 6
                assert not stopped["needs_revision"] and not stopped["delivery_approved"]

            # Passive 2D mediums retain color, image, and frozen checks, not 3D source quotas.
            plain = tmp_path / 'plain.html'
            plain.write_text('<canvas style="background:#3c2424"></canvas>', encoding='utf-8')
            for medium in ('canvas', 'svg', 'pixel', 'web'):
                planar = svc.conceive(task_prompt='flat drawing', modality=medium, scope=medium)
                plan = planar['promax_blueprint']['construction_plan']
                assert plan['source_geometry_applicable'] is False
                assert 'entropy_derived_min_3d_meshes' not in plan['entropy_eye_governance']
                assert 'target_submesh_count' not in planar['promax_blueprint']['structural_blueprints'][0]
                report = svc.reflect(image_path=str(flat_img), code_paths=[str(plain)], scope=medium)
                assert not report['delivery_approved'] and 'code_color_audit' in report
                audit = report['v64_craft_audit']
                assert not audit['source_geometry_applicable'] and 'code_density_audit' not in audit
                assert not {'geometry_density', 'procedural_micro_texture'} & {f['dimension'] for f in audit['failed_dimensions']}

            # P0-3: Revoking No Mercy back to standard immediately removes No Mercy hard block and round cap=6!
            svc.app_control(action="set_creator_mode", creator_mode="standard")
            r_after_revoke = svc.reflect(image_path=str(rich_img), task_prompt="fps", scope="nm_arm", round_idx=1)
            assert r_after_revoke["max_rounds"] == 3
            assert "gate_status" not in r_after_revoke
            # The old hard anchor is not reusable, even if this worker missed both switches.
            svc.app_control(action='set_creator_mode', creator_mode='promaaaaaaaaaax_no_mercy')
            svc.app_control(action='set_creator_mode', creator_mode='standard')
            svc.app_control(action='set_creator_mode', creator_mode='promaaaaaaaaaax_no_mercy')
            stale = svc.reflect(image_path=str(rich_img), code_paths=[str(good_code)], scope='canvas')
            assert stale['gate_status'] == 'NO_MERCY_BLOCKED_DO_NOT_DELIVER'
            assert 'frozen_impression_anchor' in {f['dimension'] for f in stale['v64_craft_audit']['failed_dimensions']}


def test_p0_p1_audit_regressions_complete(tmp_path: Path) -> None:
    """Regression suite covering all V6.4.0 pre-release audit P0-1..P0-11 & P1-1..P1-11 fixes."""
    from unittest.mock import MagicMock, patch
    from PIL import Image, ImageDraw
    from v6 import visualocean_v6_mcp as mcp
    from v6.assembler_v6 import assemble_v62_2d_html, assemble_v62_three_html
    from v6.design_tokens import contrast_ratio, derive_semantic_tokens, hex_to_rgb01, rgb01_to_oklch
    from v6.promax_blueprint import (
        _find_attached_children_v64,
        audit_foveated_multiscale,
        audit_visual_complexity,
        derive_entropy_reference_spectrum,
        extract_foveated_crops,
        mask_hud_peripheral_zones,
        recall_emergent_hud_from_memory,
    )
    from v6.security import open_image_rgb_safe, validate_read_image_path, validate_write_html_path, validate_write_tokens_path
    from v5.contracts import ModuleContract
    from v5.multiscale_planner import MacroBlueprint

    chars, state = tmp_path / "chars", tmp_path / "state"
    bdir = chars / "B1_27yr_V6.4"
    _make_synthetic_v64_bundle(bdir)
    for fn in mcp._BUNDLE_FILES:
        if not (bdir / fn).exists():
            (bdir / fn).write_bytes(b"placeholder")

    with patch.multiple(
        mcp,
        SHARED_STATE_DIR=state,
        SETTINGS_PATH=state / "runtime_settings.json",
        EVENTS_PATH=state / "live_events.jsonl",
        V64_SESSIONS_DIR=state / "v64_sessions",
    ), patch.dict(os.environ, {"VISUALOCEAN_WORKSPACE_DIR": str(tmp_path)}, clear=False):
        svc = mcp.VisualOceanV62Service(chars_dir=chars)

        # P0-1: All 7 creator modes switch cleanly via real MCP dispatch; invalid mode raises before mutating settings
        for m in ("auto", "off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy"):
            res_m = mcp._execute_service_tool(
                svc, "vo_v6_app_control",
                {"action": "set_creator_mode", "creator_mode": m, **({"strength": 100} if m.startswith("proma") else {})},
            )
            assert res_m["settings"]["creator_mode"] == m
        with pytest.raises(ValueError):
            mcp._execute_service_tool(svc, "vo_v6_app_control", {"action": "set_creator_mode", "creator_mode": "not_no_mercy"})
        assert mcp.load_shared_settings()["creator_mode"] == "promaaaaaaaaaax_no_mercy"

        # P0-3: Strict mode normalization never matches fuzzy substrings
        for bad_mode in ("not_no_mercy", "strict", "hard", "hardgate", "ultra"):
            assert mcp._normalize_creator_mode(bad_mode) == "auto"
            with pytest.raises(ValueError):
                mcp._normalize_creator_mode(bad_mode, strict=True)

        # P0-8: Double-blind isolation in vo_v6_list_characters vs human dashboard snapshot
        svc.app_control(action="set_creator_mode", creator_mode="standard", strength=60)
        list_std = svc.list_characters()
        dash_std = svc.get_dashboard_snapshot()
        svc.app_control(action="set_creator_mode", creator_mode="pro", strength=60)
        list_pro = svc.list_characters()
        dash_pro = svc.get_dashboard_snapshot()
        assert list_std["settings"]["creator_mode"] == list_pro["settings"]["creator_mode"] == "v64_creator"
        assert dash_std["settings"]["creator_mode"] == "standard"
        assert dash_pro["settings"]["creator_mode"] == "pro"

        # P0-2: Unified silence across explicit strength=0 on default scope AND shared creator_mode="off"
        svc.app_control(action="set_creator_mode", creator_mode="pro", strength=60)
        with patch.object(svc, "_get_engine", side_effect=AssertionError("silent call must not load engine")), \
                patch.object(svc, "_get_v64_engine", side_effect=AssertionError("silent call must not load v64 engine")):
            assert svc.conceive(task_prompt="still life", strength=0)["active"] is False
            svc.app_control(action="set_creator_mode", creator_mode="off")
            assert svc.conceive(task_prompt="still life", creator_mode="pro")["active"] is False
            assert svc.recall_entity(phrase="cup")["active"] is False
            assert svc.decompose_archetype(phrase="cup")["active"] is False
            assert svc.spatial_prior(subject_phrase="cup", target_phrase="table")["active"] is False
            assert svc.layer_step_recall(completed_role="a", next_role="b", completed_layer_output="x")["active"] is False
            for disabled in ({'creator_mode': 'off'}, {'creator_mode': 'pro', 'interference_strength': 0},
                             {'creator_mode': 'pro', 'interference_strength': 60, 'enabled': False}):
                mcp.save_shared_settings(disabled)
                for lock in ('0', '1'):
                    overrides = {'VISUALOCEAN_STRENGTH': '100', 'VISUALOCEAN_CREATOR_MODE': 'pro', 'VISUALOCEAN_LOCK_OVERRIDES': lock}
                    assert mcp._execute_service_tool(svc, 'vo_v6_conceive', {'task_prompt': 'cold', 'scope': 'x'}, overrides)['active'] is False
                    assert mcp._execute_service_tool(svc, 'vo_v6_list_characters', {}, overrides)['standby_notice']

        # P0-5: Real mean_luminance reading (black=0.0, white=100.0, missing=None — NEVER 50.0!)
        black_img = tmp_path / "black.png"
        white_img = tmp_path / "white.png"
        Image.new("RGB", (64, 64), (0, 0, 0)).save(black_img)
        Image.new("RGB", (64, 64), (255, 255, 255)).save(white_img)
        from v4_train.v4_blackbox import compute_luminance_stats
        assert mcp._extract_rendered_luminance({"luminance": compute_luminance_stats(Image.open(black_img))}) == 0.0
        assert mcp._extract_rendered_luminance({"luminance": compute_luminance_stats(Image.open(white_img))}) == 100.0
        assert mcp._extract_rendered_luminance({"luminance": {}}) is None
        assert mcp._extract_rendered_luminance({}) is None

    # P0-6: Pure photography & neutral uniform prior MUST keep hud_emergent=False
    neutral_hud = recall_emergent_hud_from_memory(
        v64_engine=None,
        spontaneous_medium={"dominant_spontaneous_medium": "neutral_unified", "is_neutral": True, "emergent_weights": {"lived_reality": 0.25, "print_art_magazine": 0.25, "film_tv": 0.25, "game_virtual": 0.25}},
        plane_2d={"horizon_y": 0.48},
        design_tokens={},
        interactive_scope=False,
    )
    assert neutral_hud["hud_emergent"] is False
    photo_hud = recall_emergent_hud_from_memory(
        v64_engine=None,
        spontaneous_medium={"dominant_spontaneous_medium": "lived_reality", "is_neutral": False, "emergent_weights": {"lived_reality": 0.356, "print_art_magazine": 0.053, "film_tv": 0.338, "game_virtual": 0.253}},
        plane_2d={"horizon_y": 0.48},
        design_tokens={},
        interactive_scope=False,
    )
    assert photo_hud["hud_emergent"] is False
    game_hud = recall_emergent_hud_from_memory(
        v64_engine=None,
        spontaneous_medium={"dominant_spontaneous_medium": "game_virtual", "is_neutral": False, "emergent_weights": {"lived_reality": 0.025, "print_art_magazine": 0.128, "film_tv": 0.006, "game_virtual": 0.841}},
        plane_2d={"horizon_y": 0.48},
        design_tokens={},
        interactive_scope=True,
    )
    assert game_hud["hud_emergent"] is True
    # Strong game memory alone is no longer a positive control: the requested
    # deliverable also has to be interactive.
    assert not recall_emergent_hud_from_memory(
        v64_engine=None, spontaneous_medium={'dominant_spontaneous_medium': 'game_virtual',
        'emergent_weights': {'game_virtual': 0.841}}, plane_2d={}, design_tokens={}, interactive_scope=False,
    )['hud_emergent']

    # P0-7: Minimalist zero high_detail_share preserved (not coerced to 0.45) + 3-band rejects pure random noise!
    assert mcp._float_or_default(0.0, 0.45) == 0.0
    assert mcp._float_or_default(None, 0.45) == 0.45
    flat_min = tmp_path / "minimalist.png"
    Image.new("RGB", (320, 180), (140, 140, 140)).save(flat_min)
    comp_min = audit_visual_complexity(flat_min, expected_detail_share=0.0)
    assert comp_min["edge_density_threshold"] == 0.03
    assert comp_min["flat_patch_threshold"] == 0.88

    noise_img = tmp_path / "pure_noise.png"
    rng_n = np.random.default_rng(123)
    Image.fromarray(rng_n.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)).save(noise_img)
    ref_b1 = derive_entropy_reference_spectrum([{"entropy_eye": {"edge_sharpness": 0.10, "fine_grain_rms": 0.038, "entropy_demand": 0.72}}])
    a_noise = audit_foveated_multiscale(noise_img, ref_spectrum=ref_b1, horizon_y=0.48)
    assert a_noise["passed"] is False
    assert any(iss["code"] == "spatial_frequency_band_imbalance" for iss in a_noise["issues"])

    # P0-9: Visual cues no longer killed by engineering substrings + grayscale character stays achromatic!
    assert extract_neutral_visual_cues("field mouse, medieval armor, oak tree") == ["field mouse", "medieval armor", "oak tree"]
    assert extract_neutral_visual_cues("with aircraft") == ["aircraft"]
    assert extract_neutral_visual_cues("a mouse, a button, a pearl") == ["mouse", "button", "pearl"]

    gray_tokens = derive_semantic_tokens(["#101010", "#303030", "#808080", "#d0d0d0"], mean_luma=35.0, warm_cool=0.0)
    surf_g = hex_to_rgb01(gray_tokens["bg_surface"])
    for tk in ("text_primary", "text_muted", "accent_primary", "accent_secondary", "signal_ok", "signal_warn", "signal_danger"):
        rgb_t = hex_to_rgb01(gray_tokens[tk])
        assert rgb01_to_oklch(rgb_t)[1] < 0.005, f"Achromatic token {tk}={gray_tokens[tk]} injected unwanted chroma!"
        assert contrast_ratio(rgb_t, surf_g) >= 4.5

    # P0-10: Built-in assemblers emit ZERO VisualOcean brand leakage in HTML
    bp_m = MacroBlueprint(task_prompt="Calm Still Life Study", domain="canvas", width=640, height=400, outer_skin_cues="", layered_target={}, scene_params={}, subdomains=[])
    mod_2d = [ModuleContract(id="m0", role="world_stage", domain="canvas", units="pixel", bounds=[0, 0, 640, 400, 0], origin=[0, 0, 0], pivot=[0, 0, 0], mount="canvas", layer=0, code="function(ctx){}")]
    out_2d = tmp_path / "study2d.html"
    out_3d = tmp_path / "study3d.html"
    with patch.dict(os.environ, {"VISUALOCEAN_ALLOWED_IO_DIR": str(tmp_path)}, clear=False):
        assert assemble_v62_2d_html(bp_m, mod_2d, {"state_schema": {}}, out_html=out_2d)["ok"] is True
        assert assemble_v62_three_html(bp_m, mod_2d, {"state_schema": {}}, out_html=out_3d)["ok"] is True
    for hp in (out_2d, out_3d):
        txt = hp.read_text(encoding="utf-8")
        assert "VisualOcean" not in txt and "忆海" not in txt
        assert 'Calm Still Life Study' not in txt
        assert '<title>Interactive ' in txt

    # P1-3: HUD masking + exclusion produces 0% diff across the entire audit chain when only HUD zones change!
    pzones = game_hud["peripheral_zones"]
    rng_s = np.random.default_rng(77)
    scene_arr = np.clip(rng_s.normal(120, 35, size=(360, 640, 3)), 0, 255).astype(np.uint8)
    img_hud_a = tmp_path / "hud_a.png"
    img_hud_b = tmp_path / "hud_b.png"
    im_a = Image.fromarray(scene_arr.copy())
    im_b = Image.fromarray(scene_arr.copy())
    dr_a, dr_b = ImageDraw.Draw(im_a), ImageDraw.Draw(im_b)
    for z in pzones:
        x0, y0, x1, y1 = [int(z["norm_rect_xyxy"][0]*640)+2, int(z["norm_rect_xyxy"][1]*360)+2, int(z["norm_rect_xyxy"][2]*640)-2, int(z["norm_rect_xyxy"][3]*360)-2]
        dr_a.rectangle([x0, y0, x1, y1], fill=(10, 20, 30))
        dr_b.rectangle([x0, y0, x1, y1], fill=(240, 220, 40))
    im_a.save(img_hud_a)
    im_b.save(img_hud_b)
    m_a = np.asarray(mask_hud_peripheral_zones(img_hud_a, pzones))
    m_b = np.asarray(mask_hud_peripheral_zones(img_hud_b, pzones))
    assert np.array_equal(m_a, m_b), "HUD-only edits must produce 0% pixel difference after masking"
    m_a_p, m_b_p = tmp_path / "ma.png", tmp_path / "mb.png"
    Image.fromarray(m_a).save(m_a_p)
    Image.fromarray(m_b).save(m_b_p)
    assert audit_visual_complexity(m_a_p, exclude_zones=pzones)["midground_edge_density"] == audit_visual_complexity(m_b_p, exclude_zones=pzones)["midground_edge_density"]
    assert audit_foveated_multiscale(m_a_p, ref_spectrum=ref_b1, horizon_y=0.48, exclude_zones=pzones)["global_spectrum"] == audit_foveated_multiscale(m_b_p, ref_spectrum=ref_b1, horizon_y=0.48, exclude_zones=pzones)["global_spectrum"]

    # P1-4: Sky-clamped fovea crops stay strictly below horizon_y=0.70!
    crops_70 = extract_foveated_crops(img_hud_a, horizon_y=0.70)
    assert len(crops_70) == 3
    for fc in crops_70:
        assert fc["norm_box_xyxy"][1] >= 0.699, f"Crop {fc['fovea_id']} leaked into sky: {fc['norm_box_xyxy']}"

    crops_90 = extract_foveated_crops(img_hud_a, horizon_y=0.90)
    assert len(crops_90) == 3
    for crop in crops_90:
        assert crop['norm_box_xyxy'][1] >= 0.9 and crop['image'].height <= 36
    assert extract_foveated_crops(img_hud_a, horizon_y=1.0) == []
    no_ground = audit_foveated_multiscale(img_hud_a, ref_spectrum=ref_b1, horizon_y=1.0)
    assert not no_ground['passed'] and any(i['code'] == 'no_visible_fovea' for i in no_ground['issues'])

    # P1-5: _find_attached_children_v64 populates scale_xyz and size_ratio from real V6.4 peaks
    idx_syn = V64SevenEyeIndex.load(bdir)
    idx_syn.spatial_pairs[(10, 11, 1)] = [{"delta_xyz": [0.1, 0.2, 0.3], "scale_xyz": [0.4, 0.5, 0.6], "weight": 8.0}]
    children = _find_attached_children_v64(idx_syn, [10])
    assert len(children) == 1
    assert children[0]["scale_xyz"] == [0.4, 0.5, 0.6]
    assert children[0]["size_ratio"] == [0.4, 0.5, 0.6]

    # P1-10: Godot app_userdata is read-only (readable for screenshots, NOT writable for HTML or JSON tokens!)
    fake_appdata = tmp_path / "appdata"
    godot_ud = fake_appdata / "Godot" / "app_userdata" / "demo"
    godot_ud.mkdir(parents=True)
    gd_shot = godot_ud / "shot.png"
    Image.new("RGB", (32, 32), (80, 90, 100)).save(gd_shot)
    ws_clean = tmp_path / "clean_ws"
    ws_clean.mkdir()
    with patch.dict(os.environ, {"APPDATA": str(fake_appdata), "VISUALOCEAN_WORKSPACE_DIR": str(ws_clean)}, clear=False):
        os.environ.pop("VISUALOCEAN_ALLOWED_IO_DIR", None)
        with patch("pathlib.Path.cwd", return_value=ws_clean), patch("tempfile.gettempdir", return_value=str(ws_clean)):
            assert validate_read_image_path(gd_shot) == gd_shot.resolve()
            with pytest.raises(ValueError):
                validate_write_html_path(godot_ud / "evil.html")
            with pytest.raises(ValueError):
                validate_write_tokens_path(godot_ud / "evil.json")

    # P1-11: Disguised TIFF renamed as .png is rejected by container format whitelist!
    spoof_png = tmp_path / "spoofed_tiff.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(spoof_png, format="TIFF")
    with patch.dict(os.environ, {"VISUALOCEAN_ALLOWED_IO_DIR": str(tmp_path)}, clear=False):
        with pytest.raises(ValueError):
            validate_read_image_path(spoof_png)
        with pytest.raises(ValueError):
            open_image_rgb_safe(spoof_png)

    # P0-11 & P1-9: Safe atomic UTF-8 no-BOM JSON merger (preserves Chinese, other servers, fails closed on bad JSON)
    import importlib.util
    merge_spec = importlib.util.spec_from_file_location("merge_mcp_config", Path("packaging/windows/scripts/merge_mcp_config.py").resolve())
    merge_mod = importlib.util.module_from_spec(merge_spec)
    merge_spec.loader.exec_module(merge_mod)

    cursor_cfg = tmp_path / "cursor_mcp.json"
    orig_doc = {
        "customTopField": "保留中文字段",
        "nested": {"a": {"b": [1, "中文"]}},
        "mcpServers": {
            "otherServer": {"command": "node", "args": ["srv.js"], "env": {"LABEL": "保留服务"}},
        },
    }
    cursor_cfg.write_text(json.dumps(orig_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    res_mg = merge_mod.merge_mcp_config(
        target=cursor_cfg,
        server_name="visualocean",
        server_entry={"command": "C:/py/python.exe", "args": ["-u", "-m", "v6.visualocean_v6_mcp"], "env": {"VISUALOCEAN_HIDE_APP_TOOLS": "1"}},
        backup_id="test1234",
    )
    assert res_mg["ok"] is True
    assert not cursor_cfg.read_bytes().startswith(b"\xef\xbb\xbf")
    merged_doc = json.loads(cursor_cfg.read_text(encoding="utf-8"))
    assert merged_doc["customTopField"] == "保留中文字段"
    assert merged_doc["nested"] == orig_doc["nested"]
    assert merged_doc["mcpServers"]["otherServer"] == orig_doc["mcpServers"]["otherServer"]
    assert "visualocean" in merged_doc["mcpServers"]
    assert (tmp_path / "cursor_mcp.json.test1234.bak").is_file()

    # Malformed JSON MUST fail closed and NEVER overwrite original!
    bad_cfg = tmp_path / "broken_mcp.json"
    bad_cfg.write_text("{ broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        merge_mod.merge_mcp_config(target=bad_cfg, server_name="visualocean", server_entry={"command": "py"}, backup_id="fail1")
    assert bad_cfg.read_text(encoding="utf-8") == "{ broken json"

    # P1-9: merge_runtime_settings preserves user preferences on reinstall unless explicitly updated
    rt_path = tmp_path / "runtime_settings.json"
    rt_path.write_text(json.dumps({"enabled": False, "active_character": "G6_V6.2", "interference_strength": 35, "creator_mode": "standard", "hdr_mode": "on"}), encoding="utf-8")
    res_rt = merge_mod.merge_runtime_settings(
        target=rt_path,
        defaults={"enabled": True, "active_character": "B1_27yr_V6.4", "interference_strength": 60, "creator_mode": "auto", "hdr_mode": "auto"},
        explicit_updates={},
        backup_id="reinst1",
    )
    assert res_rt["settings"]["enabled"] is False
    assert res_rt["settings"]["active_character"] == "G6_V6.2"
    assert res_rt["settings"]["interference_strength"] == 35
    assert res_rt["settings"]["creator_mode"] == "standard"
    assert res_rt["settings"]["hdr_mode"] == "on"
