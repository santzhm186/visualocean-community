"""Test release source selection without building an archive or downloading assets."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class WindowsReleaseSources(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        script = Path(__file__).resolve().parents[1] / "packaging" / "build_windows.py"
        self.sources = runpy.run_path(str(script))["_source_names"]

    def add_source(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def test_checkout_uses_index_and_skips_local_deletions(self):
        self.add_source(".git")  # A linked worktree has a file here.
        self.add_source("v6/runtime.py")
        self.add_source("v6/local_experiment.py")
        self.add_source("phase4/cache.json")
        tracked = b"v6/runtime.py\0v6/deleted.py\0"
        with patch.object(subprocess, "check_output", return_value=tracked) as git:
            self.assertEqual(self.sources(self.root), ["v6/runtime.py"])
            git.assert_called_once_with(["git", "ls-files", "-z"], cwd=self.root)

    def test_git_failure_does_not_enable_directory_discovery(self):
        (self.root / ".git").mkdir()
        self.add_source("v6/local_experiment.py")
        with patch.object(subprocess, "check_output", side_effect=OSError):
            with self.assertRaises(OSError):
                self.sources(self.root)

    def test_exported_sources_keep_runtime_and_installer_without_git(self):
        expected = [
            "LICENSE", "packaging/windows/一键部署_Windows.bat",
            "phase4/corpora/fixture.npz", "plugins/dsh-visual-ocean/lib/client.js",
            "v6/train_b1pro_family.py", "v6/ui/visualocean_app.html",
        ]
        for name in expected + ["v5/__pycache__/local.pyc", "v5/debug.log", "phase4/.local/notes.md"]:
            self.add_source(name)
        warning = StringIO()
        with redirect_stderr(warning):
            self.assertEqual(self.sources(self.root), sorted(expected))
        self.assertIn("clean source archive", warning.getvalue())


if __name__ == "__main__":
    unittest.main()
