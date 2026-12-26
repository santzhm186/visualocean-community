"""Exercise installed console scripts outside the source tree, with no models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from v5.contracts import assert_frozen_core_intact, inline_three_source
from v6 import install_bundle
from v6.visualocean_v6_mcp import DEFAULT_APP_HTML_PATH, SERVER_VERSION


def main():
    package_root = Path(install_bundle.__file__).resolve().parents[1]
    assert package_root != Path(__file__).resolve().parents[1], "Test the installed wheel outside the checkout"
    assert assert_frozen_core_intact()["ok"]
    assert len(list((package_root / "phase4/corpora").glob("frozen_*_means_p2.npz"))) == 5
    assert "Permission is hereby granted" in inline_three_source()
    assert DEFAULT_APP_HTML_PATH.stat().st_size > 10000
    commands = [
        ("initialize", {}),
        ("tools/list", {}),
        ("tools/call", {"name": "vo_v6_list_characters", "arguments": {}}),
    ]
    stream = "".join(json.dumps({"jsonrpc": "2.0", "id": idx, "method": method, "params": params}) + "\n"
                     for idx, (method, params) in enumerate(commands, 1))
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "VISUALOCEAN_DATA_DIR": tmp,
               "VISUALOCEAN_CHARS_V6_DIR": str(Path(tmp) / "empty"), "HF_HUB_OFFLINE": "1"}
        for name in ("PYTHONPATH", "VISUALOCEAN_ROOT", "VISUALOCEAN_ALPHA10_ROOT"):
            env.pop(name, None)
        for script in ("probe", "train", "companion", "install-bundle"):
            subprocess.run([f"visualocean-{script}", "--help"], cwd=tmp, env=env,
                           check=True, stdout=subprocess.DEVNULL, timeout=90)
        proc = subprocess.run(["visualocean-mcp"], input=stream, capture_output=True,
                              encoding="utf-8", env=env, cwd=tmp, timeout=90)
        assert proc.returncode == 0, proc.stderr
        init, listing, chars = (json.loads(line)["result"] for line in proc.stdout.splitlines())
        assert init["serverInfo"]["version"] == SERVER_VERSION
        expected_tools = {
            "vo_v6_open_console",
            "vo_v6_app_control",
            "vo_v6_list_characters",
            "vo_v6_conceive",
            "vo_v6_recall_entity",
            "vo_v6_decompose_archetype",
            "vo_v6_spatial_prior",
            "vo_v6_layer_step_recall",
            "vo_v6_assemble",
            "vo_v6_reflect",
        }
        actual_tools = {t["name"] for t in listing["tools"]}
        assert actual_tools == expected_tools, (
            f"Unexpected MCP tools: missing={sorted(expected_tools - actual_tools)}, extra={sorted(actual_tools - expected_tools)}"
        )
        assert chars["structuredContent"]["characters"] == []
    print(f"VisualOcean {SERVER_VERSION} wheel passed on {sys.platform}")


if __name__ == "__main__":
    main()
