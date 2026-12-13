"""Offline release checks that need no model, browser or private data."""
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest

from phase4.semantic_eye_v5 import SemanticEye
from v5.contracts import assert_frozen_core_intact, inline_three_source
from v6 import install_bundle as installer


def test_release_resources():
    root = Path(installer.__file__).resolve().parents[1]
    assert assert_frozen_core_intact()["ok"]
    assert len(list((root / "phase4/corpora").glob("frozen_*_means_p2.npz"))) == 5
    assert (root / "phase4/vendor/three.min.js").stat().st_size > 100000
    assert "Permission is hereby granted" in inline_three_source()
    assert (root / "v6/ui/visualocean_app.html").stat().st_size > 10000


def test_corrupt_archive(tmp_path):
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        installer.install(archive, tmp_path)
    assert list(tmp_path.iterdir()) == [archive]


def test_install_and_protect_existing(tmp_path, monkeypatch):
    content = io.BytesIO()
    with ZipFile(content, "w") as z:
        for name in installer.FILES:
            z.writestr(f"{installer.CHARACTER}/{name}", json.dumps({"char_id": installer.CHARACTER}))
    data = content.getvalue()
    monkeypatch.setattr(installer, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(installer, "urlopen", lambda *a, **k: io.BytesIO(data))
    path = installer.install(root=tmp_path)
    assert sorted(p.name for p in path.iterdir()) == sorted(installer.FILES)
    with pytest.raises(FileExistsError):
        installer.install(root=tmp_path)


@pytest.mark.parametrize("flag", [None, "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE"])
def test_semantic_cache_miss(monkeypatch, flag):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    if flag:
        monkeypatch.setenv(flag, "1")
    factory = MagicMock()
    factory.from_pretrained.side_effect = [OSError("cache miss"), MagicMock(), MagicMock()]
    fake = SimpleNamespace(AutoProcessor=factory, AutoModel=factory)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    if flag:
        with pytest.raises(OSError, match="Missing cached files"):
            SemanticEye(lazy=False)
    else:
        SemanticEye(lazy=False)
    assert [c.kwargs["local_files_only"] for c in factory.from_pretrained.call_args_list] == (
        [True] if flag else [True, False, True]
    )
