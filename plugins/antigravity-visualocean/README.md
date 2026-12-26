# VisualOcean 6.4.0 for Antigravity

1. Follow the [source installation guide](../../README.md). Confirm that `python -m v6.quickstart_probe` can query a trusted local bundle.
2. Copy this directory to the plugin directory used by Antigravity, for example `~/.gemini/config/plugins/visualocean/`.
3. In the copied `mcp_config.json` replace all three path placeholders with absolute paths to your Python interpreter and checkout. Do not point `VISUALOCEAN_ROOT` at the copied plugin.
4. Reload the plugin and call `vo_v6_list_characters`. Use `vo_v6_open_console` on hosts with MCP Apps support. Omit `character` to follow the active bundle.

| Key | Windows example (JSON) | macOS or Linux example |
| --- | --- | --- |
| `command` | `"C:/src/visualocean/.venv/Scripts/python.exe"` | `"/path/to/visualocean/.venv/bin/python"` |
| `PYTHONPATH` | `"C:/src/visualocean"` | `"/path/to/visualocean"` |
| `VISUALOCEAN_ROOT` | `"C:/src/visualocean"` | `"/path/to/visualocean"` |

For bundles outside the checkout, add `VISUALOCEAN_CHARS_V6_DIR` to `env` and point it to the directory containing the bundle folders. Enable offline mode only after caching all encoders needed for your tools.

Antigravity natively enforces SEP-1865 app-only visibility (`_meta.ui.visibility: ["app"]`), so `vo_v6_app_control` is kept isolated from the AI model while remaining accessible to the interactive VisualOcean side panel. If you adapt this `mcp_config.json` for a host that does not enforce SEP-1865 app-only tool visibility, add `"VISUALOCEAN_HIDE_APP_TOOLS": "1"` to `env`.
