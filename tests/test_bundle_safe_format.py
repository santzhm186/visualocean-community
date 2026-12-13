"""Offline tests for the pickle-free V6.2.2 safetensors + json.gz bundle format and converter."""

from __future__ import annotations

import gzip
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from v5.contracts import V5_EYE_DIMS as EYE_DIMS_V7, assert_frozen_core_intact, bootstrap_alpha10_paths
from v5.export_lightweight import pack_lightweight_ocean

bootstrap_alpha10_paths()

from five_eye_ocean_v5 import EYE_NAMES_V7
from v4_ocean_engine import V4DevelopmentalOcean, calibrate_v4_ocean_params
from v6.bchain_v6 import V6UnifiedMemoryTransformer
from v6.bundle_io import SAFE_BCHAIN_TENSORS, SAFE_BUNDLE_FILES, has_safe_bundle
from v6.convert_bundle import convert_bundle, verify_v6_equivalence
from v6.ocean_v6 import VisualOceanV6


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _make_synthetic_v6_bundle() -> tuple[VisualOceanV6, V6UnifiedMemoryTransformer, dict]:
    rng = np.random.default_rng(42)
    samples = {
        e: np.stack([_unit(rng, EYE_DIMS_V7[e]) for _ in range(16)], axis=0)
        for e in EYE_NAMES_V7
    }
    mp, eye_kps, sem_kp, _ = calibrate_v4_ocean_params(samples, samples["semantic_eye"], total_vis_per_char=64)
    v4 = V4DevelopmentalOcean.create_fresh(mp, eye_kps, sem_kp, branch_id="SYNTH_TEST")
    v6 = VisualOceanV6(v4)

    for i in range(6):
        vecs = {e: _unit(rng, EYE_DIMS_V7[e]) for e in EYE_NAMES_V7}
        pkt = {
            "camera": {"fov_x_deg": 52.0, "horizon_y_norm": 0.48, "pitch_deg": -2.0, "roll_deg": 0.0, "z_confidence": 0.8},
            "scene_summary": {
                "mean_luminance": 42.0, "luma_p10_p50_p90": [15.0, 42.0, 78.0], "luma_p02_p99": [4.0, 92.0],
                "mean_chroma": 18.0, "warm_cool_index": 0.15, "roughness_mean": 0.55, "metallic_mean": 0.1,
                "emissive_share": 0.05, "edge_sharpness": 0.04, "fine_grain_rms": 0.02,
            },
            "subject_pos_3d": [0.0, 1.0, 3.0],
            "subject_size_3d": [1.0, 1.5, 1.0],
            "entities": [
                {
                    "entity_id": 0, "tier": "tier_h", "confidence": 0.9, "is_subject": True, "is_stuff": False,
                    "parent_entity_id": None, "panoptic_label": "lamp", "size_3d": [0.4, 1.2, 0.4],
                    "albedo_rgb": [0.7, 0.6, 0.4], "roughness": 0.3, "metallic": 0.6, "emissive": 0.8,
                    "translucent": 0.1, "luma_p10_p50_p90": [30.0, 65.0, 92.0], "mean_chroma": 22.0,
                    "warm_cool_index": 0.4, "contact_state": "on_ground", "chromatic_palette": ["#f5c27a", "#334455"],
                    "rel_to_subject": [0.0, 0.0, 0.0], "scale_to_subject": [1.0, 1.0, 1.0],
                },
                {
                    "entity_id": 1, "tier": "tier_h", "confidence": 0.85, "is_subject": False, "is_stuff": False,
                    "parent_entity_id": 0, "panoptic_label": "bench", "size_3d": [1.2, 0.6, 0.5],
                    "albedo_rgb": [0.4, 0.3, 0.2], "roughness": 0.7, "metallic": 0.05, "emissive": 0.0,
                    "translucent": 0.0, "luma_p10_p50_p90": [12.0, 34.0, 58.0], "mean_chroma": 10.0,
                    "warm_cool_index": 0.1, "contact_state": "on_ground", "chromatic_palette": ["#554433"],
                    "rel_to_subject": [1.2, 0.0, 0.3], "scale_to_subject": [1.1, 0.5, 0.8],
                    "rel_to_parent": [1.2, -0.3, 0.3], "scale_to_parent": [1.1, 0.5, 0.8],
                },
            ],
            "entity_sem_fp16": np.stack([_unit(rng, 768), _unit(rng, 768)], axis=0).astype(np.float16),
            "entity_shape_fp16": np.stack([_unit(rng, 384), _unit(rng, 384)], axis=0).astype(np.float16),
            "entity_optical_fp16": rng.uniform(0.0, 1.0, size=(2, 24)).astype(np.float16),
        }
        v6.observe_v6_experience(f"obs_{i}", vecs, pkt, medium_idx=0, month=1, is_cold_stage=(i < 3))

    v6.scene_ocean.seal_cold_pool_l3()
    v6.entity_ocean.seal_cold_pool()
    v6.scene_ocean.global_month = 2
    v6.scene_ocean.ocean.advance()
    v6.entity_ocean.end_of_month_consolidate(2)

    cfg = {"d_model": 64, "n_heads": 4, "n_layers": 2, "n_modes": 2, "spatial_modes": 2, "dropout": 0.0}
    model = V6UnifiedMemoryTransformer(**cfg)
    return v6, model, cfg


class SafeBundleFormatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_safe_roundtrip_and_continued_feeding_preserve_all_state(self):
        self.assertTrue(assert_frozen_core_intact()["ok"])
        v6, model, cfg = _make_synthetic_v6_bundle()
        bdir = self.root / "safe_char"

        v6.save_portable_bundle(bdir)
        model.export_v6_fp16(bdir / SAFE_BCHAIN_TENSORS, cfg)

        self.assertTrue(has_safe_bundle(bdir))
        self.assertEqual(sorted(p.name for p in bdir.iterdir()), sorted(SAFE_BUNDLE_FILES))
        self.assertFalse(list(bdir.glob("*.pkl*")))
        self.assertFalse(list(bdir.glob("*.pt")))

        reloaded = VisualOceanV6.load_portable_bundle(bdir, allow_legacy_pickle=False)
        eq = verify_v6_equivalence(v6, reloaded)
        self.assertTrue(eq["ok"])

        reloaded_model = V6UnifiedMemoryTransformer.load_v6_checkpoint(bdir / SAFE_BCHAIN_TENSORS, device="cpu")
        self.assertEqual(reloaded_model.d_model, 64)

        # Verify continued incremental feeding works cleanly after pure-data reload
        rng = np.random.default_rng(99)
        vecs_new = {e: _unit(rng, EYE_DIMS_V7[e]) for e in EYE_NAMES_V7}
        pkt_new = {
            "camera": {"fov_x_deg": 48.0, "horizon_y_norm": 0.5, "pitch_deg": 0.0, "roll_deg": 0.0, "z_confidence": 0.75},
            "scene_summary": {
                "mean_luminance": 50.0, "luma_p10_p50_p90": [20.0, 50.0, 80.0], "luma_p02_p99": [5.0, 95.0],
                "mean_chroma": 15.0, "warm_cool_index": 0.0, "roughness_mean": 0.5, "metallic_mean": 0.1,
                "emissive_share": 0.02, "edge_sharpness": 0.05, "fine_grain_rms": 0.02,
            },
            "subject_pos_3d": [0.0, 0.8, 2.8],
            "subject_size_3d": [0.9, 1.2, 0.9],
            "entities": [
                {
                    "entity_id": 0, "tier": "tier_h", "confidence": 0.9, "is_subject": True, "is_stuff": False,
                    "parent_entity_id": None, "panoptic_label": "lantern", "size_3d": [0.3, 0.5, 0.3],
                    "albedo_rgb": [0.9, 0.7, 0.3], "roughness": 0.2, "metallic": 0.2, "emissive": 0.9,
                    "translucent": 0.4, "luma_p10_p50_p90": [40.0, 75.0, 96.0], "mean_chroma": 30.0,
                    "warm_cool_index": 0.6, "contact_state": "elevated", "chromatic_palette": ["#ffaa33"],
                    "rel_to_subject": [0.0, 0.0, 0.0], "scale_to_subject": [1.0, 1.0, 1.0],
                },
            ],
            "entity_sem_fp16": np.stack([_unit(rng, 768)], axis=0).astype(np.float16),
            "entity_shape_fp16": np.stack([_unit(rng, 384)], axis=0).astype(np.float16),
            "entity_optical_fp16": rng.uniform(0.0, 1.0, size=(1, 24)).astype(np.float16),
        }
        reloaded.observe_v6_experience("feed_new_0", vecs_new, pkt_new, medium_idx=0, month=3, is_cold_stage=False)
        reloaded.scene_ocean.global_month = 3
        reloaded.scene_ocean.ocean.advance()
        reloaded.entity_ocean.end_of_month_consolidate(3)

        fed_dir = self.root / "safe_char_fed"
        reloaded.save_portable_bundle(fed_dir)
        reloaded_model.export_v6_fp16(fed_dir / SAFE_BCHAIN_TENSORS, cfg)
        fed_again = VisualOceanV6.load_portable_bundle(fed_dir, allow_legacy_pickle=False)
        self.assertEqual(fed_again.scene_ocean.global_month, 3)
        self.assertTrue(v6.entity_ocean.l3_sealed_pids.issubset(fed_again.entity_ocean.l3_sealed_pids))

    def test_legacy_pickle_requires_opt_in_and_converts_losslessly(self):
        v6, model, cfg = _make_synthetic_v6_bundle()
        legacy_dir = self.root / "legacy_char"
        legacy_dir.mkdir()
        pack_lightweight_ocean(v6.scene_ocean, legacy_dir / "v6_scene_ocean.pkl.gz", max_l3_points=2, max_l012_points=4)
        l2_payload = {
            "version": "v6.0_3d_spatial_ocean",
            "entity_ocean": v6.entity_ocean.pack_compact(),
            "spatial_field": v6.spatial_field.pack_compact(),
            "island_stats": {k: v.pack() for k, v in v6.island_stats.items()},
            "scene_to_entity": {int(k): dict(d) for k, d in v6.scene_to_entity.items()},
        }
        with gzip.open(legacy_dir / "v6_entity_spatial.pkl.gz", "wb") as f:
            pickle.dump(l2_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        model.export_v6_fp16(legacy_dir / "v6_bchain_fp16.pt", cfg)

        # Default load and default convert must both refuse pickle
        with self.assertRaises(ValueError):
            VisualOceanV6.load_portable_bundle(legacy_dir)
        with self.assertRaises(ValueError):
            convert_bundle(legacy_dir, self.root / "migrated_fail", allow_legacy_pickle=False)

        # Explicit opt-in migrates losslessly
        migrated_dir = self.root / "migrated_ok"
        res = convert_bundle(legacy_dir, migrated_dir, allow_legacy_pickle=True, verify=True)
        self.assertTrue(res["ok"])
        self.assertTrue(has_safe_bundle(migrated_dir))
        self.assertTrue(res["verification"]["ok"])


if __name__ == "__main__":
    unittest.main()
