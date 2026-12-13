"""Offline tests for the train and feed APIs. No model downloads or host state."""

import argparse
import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from v6 import train_cli as cli


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_content_identifiers_do_not_store_paths_or_duplicate_identical_files(self):
        for name in ("private-location.png", "copy.jpg"):
            (self.root / name).write_bytes(b"sample")
        record, = cli._discover_images(self.root)
        self.assertRegex(record["obs_id"], r"^user::[0-9a-f]{64}$")
        self.assertEqual(record["medium"], "lived_reality")

    def test_cold_and_development_collections_are_disjoint(self):
        photo = {"obs_id": "a", "medium": "lived_reality"}
        virtual = {"obs_id": "b", "medium": "game_virtual"}
        self.assertEqual(cli._split_records([virtual, photo], "", 1), ([photo], [virtual]))
        self.assertEqual(cli._split_records([photo], "", 1), ([photo], []))
        self.assertEqual(cli._split_records([photo], "", 0), ([], [photo]))

    def test_independent_cold_inputs_may_share_names(self):
        cold, dev = self.root / "cold", self.root / "development"
        cold.mkdir()
        dev.mkdir()
        (cold / "foo.png").write_bytes(b"cold")
        (dev / "foo.png").write_bytes(b"new")
        (dev / "duplicate.png").write_bytes(b"cold")
        a, b = cli._split_records(cli._discover_images(dev), str(cold), 0.5)
        self.assertEqual([len(a), len(b)], [1, 1])
        self.assertNotEqual(a[0]["obs_id"], b[0]["obs_id"])

    def test_real_eye_api_returns_vectors_and_auxiliary_stats(self):
        paths = [self.root / "first.png", self.root / "next.png"]
        records = [{"path": p, "obs_id": str(i)} for i, p in enumerate(paths)]
        vectors = {eye: np.ones(3) for eye in cli.EYE_NAMES_V7}
        with patch.object(cli, "_Lazy7EyeSuite", autospec=True) as suite, patch.object(
            cli, "V6Perceptual3DEngine", autospec=True,
        ) as engine:
            encode = suite.return_value.encode_image_7eyes_and_layered
            encode.return_value = (vectors, {"auxiliary": "not a vector"})
            engine.return_value.parse_batch.return_value = [{"id": 0}, {"id": 1}]
            eyes, packets = cli._extract_features_for_records(records, device="cpu")
            self.assertEqual([call.args[0] for call in encode.call_args_list], paths)
            self.assertEqual(set(eyes["1"]), set(cli.EYE_NAMES_V7))
            self.assertEqual(packets["0"]["id"], 0)
            engine.return_value.unload.assert_called_once()

    def test_offline_is_shared_across_3d_loaders(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "1"}):
            engine = cli.V6Perceptual3DEngine(
                device="cpu", load_marigold=False, load_sam2=False,
                load_panoptic=False, load_eyes=False,
            )
            self.assertTrue(engine._offline)

    def test_missing_cold_lineages_or_entities_abort_export(self):
        ocean = SimpleNamespace(
            scene_ocean=SimpleNamespace(ocean=object()),
            entity_ocean=SimpleNamespace(l3_sealed_pids={5}, prototypes={5: object()}),
        )
        with patch.object(cli, "_snapshot_l3_depths", return_value={"eye": {1: 3}}), patch.object(
            cli, "assert_zero_l3_dream_pollution",
        ):
            self.assertEqual(cli._retention(ocean, {"eye": {1: 1}}, {5}), 1.0)
            self.assertIsNone(cli._retention(ocean, {}, set()))
            with self.assertRaisesRegex(RuntimeError, "lineage"):
                cli._retention(ocean, {"eye": {2: 1}}, {5})
            with self.assertRaisesRegex(RuntimeError, "entity"):
                cli._retention(ocean, {}, {5, 7})

    def test_output_preserves_existing_data(self):
        args = argparse.Namespace(out_dir=str(self.root))
        self.assertEqual(cli._destination(args), self.root)
        p = self.root / "v6_manifest.json"
        p.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            cli._destination(args)
        self.assertEqual(p.read_bytes(), b"original")

    def test_invalid_cli_values_fail_before_extraction(self):
        bad_args = [
            ("--cold-ratio", "-1"), ("--cold-ratio", "nan"), ("--parse-batch-size", "0"),
            ("--steps", "-1"), ("--lr", "inf"), ("--out-name", "../old"),
        ]
        for key, value in bad_args:
            with self.subTest(key=key, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    cli.main(["train", "--out-name", "new", "--images-dir", str(self.root), key, value])
                self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
