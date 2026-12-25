# VisualOcean 6.4.0 for Cursor

Connect VisualOcean V6.4 (all 10 MCP tools, `B1_27yr_V6.4` seven-eye memory, and 7 creator modes: `OFF / STD / PRO / ProMAX / ProMAAAAAAX / No Mercy / AUTO`) to **Cursor** on CPU.

## 1. Configure MCP (`~/.cursor/mcp.json` or `<project>/.cursor/mcp.json`)

Copy [mcp.json](mcp.json) and replace both paths with your local VisualOcean Python interpreter and root directory (on Windows, use forward slashes such as `C:/VisualOcean-6.4.0/.venv/Scripts/python.exe`).

```json
{
  "mcpServers": {
    "visualocean": {
      "command": "C:/VisualOcean-6.4.0/.venv/Scripts/python.exe",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "C:/VisualOcean-6.4.0",
        "VISUALOCEAN_ROOT": "C:/VisualOcean-6.4.0",
        "PYTHONIOENCODING": "utf-8",
        "VISUALOCEAN_HIDE_APP_TOOLS": "1"
      }
    }
  }
}
```

- `VISUALOCEAN_HIDE_APP_TOOLS: "1"` hides internal UI-only app buttons from Cursor agents so they only see the 8 creation tools.
- Leave `VISUALOCEAN_CREATOR_MODE` unset to switch characters, strength (0–100%), HDR, and all 7 V6.4 creator modes live from the local browser console (`python -m v6.companion_server --port 17890` or `启动本地控制台.bat`) or via CLI:
  ```bash
  python -m v6.visualocean_v6_mcp --set-mode promaaaaaax --character B1_27yr_V6.4 --strength 100
  ```
- Optional per-workspace hard lock (useful for A/B experiments): add `"VISUALOCEAN_LOCK_OVERRIDES": "1"`, `"VISUALOCEAN_CREATOR_MODE": "promaaaaaaaaaax_no_mercy"`, `"VISUALOCEAN_STRENGTH": "100"` to `env`.
- If you render screenshots outside the VisualOcean checkout (for example in `D:/MyGame`), add `"VISUALOCEAN_WORKSPACE_DIR": "D:/MyGame;C:/VisualOcean-6.4.0"` to `env` so `vo_v6_reflect` can read them safely.

## 2. Optional Project Rule (`.cursor/rules/visualocean.mdc`)

Copy [rules/visualocean.mdc](rules/visualocean.mdc) into your project's `.cursor/rules/` folder (or let the Windows One-Click installer export it automatically).

---

# 忆海 VisualOcean 6.4.0 · Cursor 接入指南

1. 将 [mcp.json](mcp.json) 合并进 `~/.cursor/mcp.json`（全局生效）或项目目录 `.cursor/rules/` + `.cursor/mcp.json`，并把 Python 与项目根目录替换为本机绝对路径（Windows 推荐使用正斜杠 `/`）。
2. **建议保留 `"VISUALOCEAN_HIDE_APP_TOOLS": "1"`**，避免 Cursor 里的模型误调界面内部控制按钮。
3. **实时切档位**：不写死 `VISUALOCEAN_CREATOR_MODE` 时，双击 `启动本地控制台.bat`（或运行 `python -m v6.companion_server --port 17890`）即可在浏览器里一键切换角色包、干涉强度和 7 档创作模式（`OFF / STD / PRO / ProMAX / ProMAAAAAAX / No Mercy / AUTO`）。
4. **Windows 一键配置**：直接使用 Windows 一键部署包（带记忆版或轻量不带记忆版），第二步勾选 `Cursor` 即可自动安全备份并合并写入 `~/.cursor/mcp.json`。
