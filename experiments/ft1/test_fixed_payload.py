"""Unit test for Phase 0-B FIX mode: byte-identical responses across unrelated queries."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

os.environ["VISUALOCEAN_ROOT"] = r"E:\忆海\visualocean-release"
os.environ["VISUALOCEAN_DATA_DIR"] = r"C:\Users\Samst\.gemini\antigravity\brain\73ae90e8-acaf-4a64-afb8-96bad500c965\scratch\_vo_fixtest_state"
os.environ["VISUALOCEAN_FIXED_PAYLOAD"] = r"E:\忆海\visualocean-release\experiments\ft1\fixed_payload.json"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, r"E:\忆海\visualocean-release")
from v6.visualocean_v6_mcp import VisualOceanV62Service


class TestFixModeByteIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert Path(os.environ["VISUALOCEAN_FIXED_PAYLOAD"]).is_file(), "fixed_payload.json missing"
        cls.srv = VisualOceanV62Service()

    def _dump(self, obj: dict) -> bytes:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")

    def test_conceive_byte_identical(self) -> None:
        a = self.srv.conceive(task_prompt="做一个鱼缸动画", modality="canvas", character="B1_V6.2", strength=85)
        b = self.srv.conceive(task_prompt="Three.js 3D subway platform at midnight", modality="three", character="G7_V6.2", strength=30)
        self.assertEqual(self._dump(a), self._dump(b))
        # Ensure entity labels are desensitized generic slots
        labels = [e["label"] for e in a["entities"]]
        self.assertTrue(all(lb.startswith("surface_") for lb in labels), f"Unexpected entity labels: {labels}")

    def test_recall_entity_byte_identical(self) -> None:
        a = self.srv.recall_entity(phrase="goldfish", character="B1_V6.2")
        b = self.srv.recall_entity(phrase="subway stainless steel bench", character="G7_V6.2")
        self.assertEqual(self._dump(a), self._dump(b))

    def test_spatial_prior_byte_identical(self) -> None:
        a = self.srv.spatial_prior(subject_phrase="desk", target_phrase="lamp")
        b = self.srv.spatial_prior(subject_phrase="train", target_phrase="platform")
        self.assertEqual(self._dump(a), self._dump(b))

    def test_layer_step_recall_byte_identical(self) -> None:
        a = self.srv.layer_step_recall(completed_role="bg", next_role="fg", completed_layer_output="const x = 1;")
        b = self.srv.layer_step_recall(completed_role="terrain", next_role="lighting", completed_layer_output="scene.add(m);")
        self.assertEqual(self._dump(a), self._dump(b))

    def test_reflect_byte_identical_and_frozen(self) -> None:
        a = self.srv.reflect(image_path="nonexistent_a.png", task_prompt="aquarium", round_idx=1)
        b = self.srv.reflect(image_path="nonexistent_b.png", task_prompt="subway", round_idx=1)
        self.assertEqual(self._dump(a), self._dump(b))
        self.assertFalse(a["recommend_candidate_b"])
        self.assertTrue(a["reflection"]["settled"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
