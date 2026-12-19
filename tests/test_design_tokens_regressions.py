"""Model-free checks for token generation, workspace files and color scan coverage."""

import json
import os
from pathlib import Path
import runpy
import tempfile
import types
import unittest
from unittest.mock import patch

from v6 import design_tokens as tokens
from v6 import security


class TokenGenerationTests(unittest.TestCase):
    def test_python_310_math_surface(self):
        math310 = types.SimpleNamespace(**{k: v for k, v in vars(tokens.math).items() if k != "cbrt"})
        with patch.dict("sys.modules", math=math310):
            legacy = runpy.run_path(tokens.__file__)
        palette = ["#3c240c", "#2a314a", "#a66230"]
        self.assertEqual(legacy["derive_semantic_tokens"](palette), tokens.derive_semantic_tokens(palette))

    def test_normalization_is_stable_and_distinguishes_modules(self):
        self.assertEqual(tokens.normalize_scope(None), "default")
        self.assertEqual(tokens.normalize_scope("  MOD-A "), "mod-a")
        self.assertEqual(tokens.normalize_scope("大厅"), "大厅")
        scopes = ["大厅", "战斗", "default", "界" * 40 + "A", "界" * 40 + "B", "a/b", "a-b", "🌊"]
        keys = [tokens.normalize_scope(s) for s in scopes]
        self.assertEqual(len(set(keys)), len(scopes))
        for key in keys:
            self.assertLessEqual(len(key), 32)
            self.assertEqual(tokens.normalize_scope(key), key)

    def test_common_css_colors_preserve_lines_and_ignore_invisible_literals(self):
        text = (
            "/* previous: #ff0000 */\n"
            "color: hsl(-240deg 100% 50%);\n"
            "background: rgba(100%, 0%, 0%, .5);\n"
            "border: #00f8; outline: #f000;\n"
            "color: #00ff0000; background: rgb(0 255 0 / 0%);\n"
            "color: hsla(30, 90%, 40%, 0); /* unfinished hsl(1..0 50% 50%) */"
        )
        self.assertEqual(
            [(item["line"], item["hex"]) for item in tokens.extract_color_literals_from_text(text)],
            [(2, "#00ff00"), (3, "#ff0000"), (4, "#0000ff")],
        )


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Windows runners may expose a short TEMP alias such as RUNNER~1.
        self.root = Path(temp.name).resolve()
        self.output = self.root / "theme.json"
        allowed = patch.dict(os.environ, VISUALOCEAN_ALLOWED_IO_DIR=str(self.root))
        allowed.start()
        self.addCleanup(allowed.stop)

    def write(self, color="#aabbcc", *, overwrite=False, exposure=1.0):
        return tokens.write_w3c_design_tokens_file(
            self.output, scope="大厅", rev="ab12ef34", design_tokens={"accent_primary": color},
            recalled_palette=["#112233"], hdr={"exposure": exposure}, overwrite=overwrite,
        )

    def test_same_revision_different_payload(self):
        self.assertTrue(self.write()["written"])
        self.assertEqual(self.write()["status"], "already_up_to_date")
        before = self.output.read_bytes()
        for overwrite in (False, "false", "true", 1, None):
            self.assertEqual(self.write("#ccffee", overwrite=overwrite)["status"], "existing_file_preserved")
            self.assertEqual(self.output.read_bytes(), before)
        self.assertTrue(self.write("#ccffee", overwrite=True)["written"])
        self.assertEqual(json.loads(self.output.read_bytes())["color"]["accent_primary"]["$value"], "#ccffee")
        self.assertTrue(self.write("#ccffee", overwrite=True, exposure=1.4)["written"])
        self.assertEqual(json.loads(self.output.read_bytes())["lighting"]["exposure"]["$value"], 1.4)

    def test_preserve_concurrent_creation_and_invalid_json(self):
        original_open = Path.open
        competing_writes = []

        def concurrent_open(path, mode="r", *args, **kwargs):
            if mode == "x":
                self.assertTrue(path.parent.samefile(self.root))
                self.assertEqual(path.name, self.output.name)
                with original_open(self.output, "x", encoding="utf-8") as handle:
                    handle.write("project notes")
                competing_writes.append(path.name)
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", concurrent_open):
            self.assertEqual(self.write()["status"], "existing_file_preserved")
        self.assertEqual(competing_writes, ["theme.json"])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "project notes")

    def test_failed_atomic_replace_preserves_original_and_cleans_temp(self):
        self.output.write_text("original", encoding="utf-8")
        with patch.object(os, "replace", side_effect=PermissionError("file in use")):
            with self.assertRaises(PermissionError):
                self.write(overwrite=True)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "original")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_both_write_modes_respect_explicit_allowed_root(self):
        with patch.dict(os.environ, VISUALOCEAN_ALLOWED_IO_DIR=str(self.root / "allowed")):
            for overwrite in (False, True):
                with self.assertRaises(ValueError):
                    self.write(overwrite=overwrite)
        self.assertFalse(self.output.exists())

    def scan(self, path):
        return tokens.scan_code_color_consistency(
            [path], design_tokens={"accent_primary": "#34ab67"}, recalled_palette=[]
        )

    def test_no_samples_are_not_a_pass(self):
        path = self.root / "theme.css"
        for css in ("", "body {margin: 0}", "#00ff00" + " " * security.MAX_CODE_SCAN_FILE_BYTES):
            path.write_text(css, encoding="utf-8")
            report = self.scan(path)
            self.assertIsNone(report["alignment_ratio"])
            self.assertIsNone(report["coherent"])
            self.assertEqual(report["status"], "not_evaluated")
        self.assertEqual(report["files_scanned"], 0)
        self.assertEqual(report["skipped_examples"], [{"file": path.name, "reason": "too_large"}])
        path.write_text("body { color: #34ab67; }", encoding="utf-8")
        report = self.scan(path)
        self.assertTrue(report["coherent"])
        self.assertEqual(report["status"], "complete")

    def test_file_limit_reports_partial_coverage_only_when_exceeded(self):
        for i in range(security.MAX_CODE_SCAN_FILES):
            (self.root / f"{i:03}.css").write_text("body {color: #34ab67}", encoding="utf-8")
        self.assertFalse(self.scan(self.root)["truncated"])
        (self.root / "z.css").write_text("body {color: #00ff00}", encoding="utf-8")
        report = self.scan(self.root)
        self.assertEqual(report["files_scanned"], security.MAX_CODE_SCAN_FILES)
        self.assertEqual(report["status"], "partial")
        self.assertTrue(report["truncated"])
        self.assertEqual(report["skipped_examples"], [{"file": "z.css", "reason": "file_limit"}])
