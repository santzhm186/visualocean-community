"""End-to-end self-check for VisualOcean 6.4.0 Windows One-Click Deployment (WithMemory & Lite)."""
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

    target = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].strip() else ""
    lite_mode = target.upper() in ("", "NONE", "LITE")

    strength = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    if not lite_mode:
        save_shared_settings({"active_character": target, "interference_strength": strength})
    else:
        save_shared_settings({"interference_strength": strength})
    frozen = assert_frozen_core_intact()
    assert frozen.get("ok"), f"Frozen core SHA-256 mismatch: {frozen}"
    assert SERVER_VERSION == "6.4.0", f"Unexpected SERVER_VERSION: {SERVER_VERSION}"

    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "win-deploy-selfcheck", "version": "6.4.0"},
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
    assert results[0]["serverInfo"]["version"] == "6.4.0"

    tool_names = [t["name"] for t in results[1]["tools"]]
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
    assert set(tool_names) == expected_tools, (
        f"MCP tool set mismatch: missing={sorted(expected_tools - set(tool_names))}, "
        f"extra={sorted(set(tool_names) - expected_tools)}"
    )

    # Verify all 7 V6.4 creator modes switch cleanly via app_control in isolated temp state
    svc = VisualOceanV62Service(device="cpu")
    for mode_id in ("auto", "off", "standard", "pro", "promax", "promaaaaaax", "promaaaaaaaaaax_no_mercy", "auto"):
        snap_m = svc.app_control(action="set_creator_mode", creator_mode=mode_id)
        assert snap_m["settings"]["creator_mode"] == mode_id

    listing = results[2]["structuredContent"]
    if lite_mode:
        print(f"SELFCHECK_OK version={SERVER_VERSION} mode=lite tools={len(tool_names)} modes=7")
        return 0

    chars = {c["character"]: c for c in listing["characters"]}
    assert target in chars, f"{target} not discovered in {list(chars)}"
    assert listing["settings"]["active_character"] == target, (
        f"Active character mismatch: {listing['settings']['active_character']} != {target}"
    )

    # Offline deployment smoke uses a synthetic unit vector (full SigLIP2 recall runs in step 5 warmup / pytest).
    dummy_vec = np.ones(768, dtype=np.float32) / np.sqrt(768.0)
    with patch.object(svc, "_encode_text_cached", return_value=dummy_vec):
        if strength == 0:
            muted = svc.conceive(task_prompt="standby check", character=target)
            assert not muted["active"], "Standby returned an active result"
            save_shared_settings({"interference_strength": 60})
        res = svc.conceive(
            task_prompt="campus badminton gymnasium Three.js scene",
            character=target,
            modality="three",
            compact=True,
        )
    assert res["active"] and res["character"] == target

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(
        f"  [OK] MCP v{SERVER_VERSION} 离线握手自检通过 | 工具=10 (8个创作工具+2个控制台工具) | 7档模式切换通过 | "
        f"激活角色={target} (实体={chars[target]['num_entities']}, 空间对={chars[target]['num_spatial_pairs']}) | "
        f"离线冒烟主色板={res['atmosphere']['palette'][:5]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
