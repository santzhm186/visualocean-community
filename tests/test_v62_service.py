"""Model-free regression tests for the public V6.2 MCP and local console."""

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from v6 import companion_server
from v6 import visualocean_v6_mcp as mcp


class ServiceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.chars = self.root / "characters_v6"
        state = self.root / "state"
        paths = patch.multiple(
            mcp, SHARED_STATE_DIR=state, SETTINGS_PATH=state / "settings.json",
            EVENTS_PATH=state / "events.jsonl",
        )
        paths.start()
        self.addCleanup(paths.stop)
        self.svc = mcp.VisualOceanV62Service(chars_dir=self.chars)

    def bundle(self, name, meta=None, manifest="v6_manifest.json"):
        folder = self.chars / name
        folder.mkdir(parents=True)
        # Listing must only read the manifest, never unpickle these placeholders.
        for filename in mcp._BUNDLE_FILES:
            (folder / filename).write_bytes(b"placeholder")
        if meta is not None:
            (folder / manifest).write_text(json.dumps(meta), encoding="utf-8")
        return folder

    def test_release_counts_distinguish_training_and_export(self):
        self.bundle("B1_V6.2", {
            "bundle_breakdown": {"audit": {
                "level2_entity_audit": {"total_prototypes": 2383}, "spatial_pairs": 24638,
            }},
            "memory_profile": {"entity_counts": {"total_prototypes": 2383, "spatial_pairs": 24638}},
        })
        row, = self.svc.list_characters()["characters"]
        self.assertEqual(row["num_entities"], 2383)
        self.assertEqual(row["training_spatial_pairs"], 24638)
        self.assertEqual(row["num_spatial_pairs"], 24000)

    def test_new_legacy_and_malformed_manifests(self):
        self.bundle("new", {"bundle_breakdown": {"audit": {"training_spatial_pairs": 7, "spatial_pairs": 3}}})
        self.bundle("old", {"num_entity_prototypes": 0, "num_spatial_pairs": 0}, "manifest_v6.json")
        self.bundle("broken").joinpath("v6_manifest.json").write_text("{", encoding="utf-8")
        by_name = {row["character"]: row for row in self.svc.list_characters()["characters"]}
        self.assertEqual(by_name["new"]["num_spatial_pairs"], 3)
        self.assertEqual(by_name["new"]["training_spatial_pairs"], 7)
        self.assertEqual(by_name["old"]["num_entities"], 0)
        self.assertEqual(by_name["old"]["num_spatial_pairs"], 0)
        self.assertIsNone(by_name["broken"]["num_entities"])

    def test_default_character_uses_complete_bundles_and_preserves_preference(self):
        self.bundle("A_partial").joinpath("v6_scene_ocean.pkl.gz").unlink()
        self.bundle("Custom")
        mcp.save_shared_settings({"active_character": "old"})
        self.assertEqual(self.svc._resolve_character(), "Custom")
        self.assertEqual(self.svc.open_console()["settings"]["active_character"], "Custom")
        self.assertEqual(mcp.load_shared_settings()["active_character"], "old")
        self.bundle("B1_V6.2")
        self.assertEqual(self.svc._resolve_character(), "B1_V6.2")
        self.svc.app_control(action="set_character", character="Custom")
        self.assertEqual(self.svc._resolve_character(), "Custom")

    def test_invalid_selection_does_not_change_settings_or_load_a_model(self):
        self.bundle("Valid")
        for name in ("..", "../bundle", "directory/bundle", r"directory\bundle", "C:bundle", ".", "x."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.svc.app_control(action="set_character", character=name, warm=True)
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.svc.recall_entity(character=name, phrase="tree")
        with self.assertRaises(FileNotFoundError):
            self.svc.open_console(focus_character="missing")
        self.assertFalse(mcp.SETTINGS_PATH.exists())
        self.assertFalse(self.svc._engines)

    def test_symlinks_cannot_redirect_model_loading(self):
        folder = self.bundle("Linked")
        weight = folder / "v6_bchain_fp16.pt"
        outside = self.root / "weight"
        weight.rename(outside)
        try:
            weight.symlink_to(outside)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        self.assertFalse(self.svc.list_characters()["characters"])
        with self.assertRaises(ValueError):
            self.svc._get_engine("Linked")

    def test_tool_signatures_accept_every_required_schema(self):
        self.assertEqual(len({t["name"] for t in mcp.TOOL_SCHEMAS}), 9)
        for tool in mcp.TOOL_SCHEMAS:
            with self.subTest(tool=tool["name"]):
                method = getattr(self.svc, tool["name"].removeprefix("vo_v6_"))
                signature = inspect.signature(method)
                schema = tool["inputSchema"]
                signature.bind(**dict.fromkeys(schema["required"]))
                signature.bind(**dict.fromkeys(schema["properties"]))

    def test_assemble_without_optional_scene_params(self):
        out = self.root / "poster.html"
        result = self.svc.assemble(
            modality="canvas", task_prompt="poster", interface_schema={"state_schema": {}},
            modules=[{"code": "function(ctx) { ctx.g.fillRect(0,0,8,8); }"}], out_html=str(out),
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue(out.is_file())

    def test_stdio_works_without_bundles_or_model_cache(self):
        requests = [
            ("initialize", {}), ("ping", {}), ("tools/list", {}),
            ("tools/call", {"name": "vo_v6_list_characters"}),
            ("resources/read", {"uri": mcp.APP_URI}),
        ]
        messages = "".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n"
                           for i, (method, params) in enumerate(requests))
        env = dict(os.environ, VISUALOCEAN_DATA_DIR=str(self.root / "state"),
                   VISUALOCEAN_CHARS_V6_DIR=str(self.chars), HF_HUB_OFFLINE="1")
        result = subprocess.run(
            [sys.executable, "-m", "v6.visualocean_v6_mcp"], input=messages, env=env,
            capture_output=True, encoding="utf-8", check=True, timeout=90,
        )
        responses = [json.loads(line)["result"] for line in result.stdout.splitlines()]
        self.assertEqual(responses[0]["serverInfo"]["version"], mcp.SERVER_VERSION)
        self.assertEqual(responses[1], {})
        self.assertEqual(len(responses[2]["tools"]), 9)
        self.assertEqual(responses[3]["structuredContent"]["characters"], [])
        self.assertIn("vo-canvas", responses[4]["contents"][0]["text"])

    def test_companion_entry_point(self):
        with patch.object(sys, "argv", ["visualocean-companion", "--port", "12345"]), \
                patch.object(companion_server, "run_companion_server", return_value=0) as start:
            self.assertEqual(companion_server.main(), 0)
            start.assert_called_once_with(host="127.0.0.1", port=12345)


if __name__ == "__main__":
    unittest.main()
