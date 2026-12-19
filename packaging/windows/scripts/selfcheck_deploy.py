"""End-to-end self-check for VisualOcean 6.2.3.1 Windows One-Click Deployment."""
from __future__ import annotations

import json
import os
import tempfile
import subprocess
import sys
from unittest.mock import patch

import numpy as np


def main() -> int:
    if not __debug__:
        raise RuntimeError("Deployment self-check requires Python assertions")
    with tempfile.TemporaryDirectory(prefix="vo-selfcheck-") as state, patch.dict(
        os.environ, {"VISUALOCEAN_DATA_DIR": state, "VISUALOCEAN_FIXED_PAYLOAD": "", "PYTHONUTF8": "1"}
    ):
        return check()


def check() -> int:
    from v5.contracts import assert_frozen_core_intact
    from v6.visualocean_v6_mcp import SERVER_VERSION, VisualOceanV62Service, save_shared_settings

    target = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].strip() else "B1_20yr_V6.2"

    strength = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    save_shared_settings({"active_character": target, "interference_strength": strength})
    frozen = assert_frozen_core_intact()
    assert frozen.get("ok"), f"Frozen core SHA-256 mismatch: {frozen}"
    assert SERVER_VERSION == "6.2.3.1", f"Unexpected SERVER_VERSION: {SERVER_VERSION}"

    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "win-deploy-selfcheck", "version": "6.2.3.1"},
            },
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "vo_v6_list_characters", "arguments": {}},
        },
    ]
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "v6.visualocean_v6_mcp"],
        input=payload,
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=90,
    )
    results = [json.loads(ln)["result"] for ln in proc.stdout.splitlines() if ln.strip()]
    assert results[0]["serverInfo"]["version"] == "6.2.3.1"

    tool_names = [t["name"] for t in results[1]["tools"]]
    required_tools = (
        "vo_v6_list_characters",
        "vo_v6_conceive",
        "vo_v6_recall_entity",
        "vo_v6_spatial_prior",
        "vo_v6_layer_step_recall",
        "vo_v6_assemble",
        "vo_v6_reflect",
    )
    for must in required_tools:
        assert must in tool_names, f"Missing MCP tool: {must}"

    listing = results[2]["structuredContent"]
    chars = {c["character"]: c for c in listing["characters"]}
    assert target in chars, f"{target} not discovered in {list(chars)}"
    assert listing["settings"]["active_character"] == target, (
        f"Active character mismatch: {listing['settings']['active_character']} != {target}"
    )

    svc = VisualOceanV62Service(device="cpu")
    dummy_vec = np.ones(768, dtype=np.float32) / np.sqrt(768.0)
    with patch.object(svc, "_encode_text_cached", return_value=dummy_vec):
        if strength == 0:
            muted = svc.conceive(task_prompt="standby check", character=target)
            assert not muted["active"], "Standby returned an active result"
            # Check the real bundle independently, without changing the user's selected strength.
            save_shared_settings({"interference_strength": 60})
        res = svc.conceive(
            task_prompt="campus badminton gymnasium Three.js scene",
            character=target,
            modality="three",
            compact=True,
        )
    assert res["active"] and res["character"] == target

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    creative_count = sum(1 for t in required_tools if t in tool_names)
    console_count = len(tool_names) - creative_count
    print(
        f"  [OK] MCP v{SERVER_VERSION} 握手成功 | 工具={len(tool_names)} ({creative_count}个创作工具+{console_count}个控制台工具) | "
        f"激活角色={target} (实体={chars[target]['num_entities']}, 空间对={chars[target]['num_spatial_pairs']}) | "
        f"试算主色板={res['atmosphere']['palette'][:5]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
