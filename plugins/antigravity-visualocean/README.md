# VisualOcean for Antigravity

This plugin connects a locally deployed VisualOcean service to Antigravity through MCP. The public build is intended for technical validation. Source deployment is recommended.

1. Follow the [source installation guide](../../README.md#quickstart-zh).
2. Copy this directory to the plugin directory used by Antigravity, for example ~/.gemini/config/plugins/visualocean/.
3. In mcp_config.json replace the path placeholders with absolute paths to your Python interpreter and repository. Do not point VISUALOCEAN_ROOT at the copied plugin.
4. Reload the plugin and call vo_v6_list_characters to confirm that the local service is available.

| Key | Windows example | macOS or Linux example |
| --- | --- | --- |
| command | C:/src/visualocean/.venv/Scripts/python.exe | /path/to/visualocean/.venv/bin/python |
| PYTHONPATH | C:/src/visualocean | /path/to/visualocean |
| VISUALOCEAN_ROOT | C:/src/visualocean | /path/to/visualocean |

For visual configurations outside the checkout, set VISUALOCEAN_CHARS_V6_DIR to the directory containing the configuration folders. Enable offline mode only after caching all encoders required by the tools.

On hosts that do not enforce app-only visibility, add VISUALOCEAN_HIDE_APP_TOOLS=1 to the environment so local control tools remain hidden from the model.

