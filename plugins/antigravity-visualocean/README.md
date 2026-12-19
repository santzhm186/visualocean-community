# VisualOcean 6.2.3.1 for Antigravity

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
