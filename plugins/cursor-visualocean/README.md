# VisualOcean for Cursor

This plugin connects a locally deployed VisualOcean service to Cursor through MCP. The public build is intended for technical validation. Source deployment is recommended.

## Configure MCP

Copy mcp.json to ~/.cursor/mcp.json or to the project-level Cursor configuration. Replace both paths with the absolute path to the Python interpreter and repository on your machine.

~~~json
{
  "mcpServers": {
    "visualocean": {
      "command": "C:/VisualOcean/.venv/Scripts/python.exe",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "C:/VisualOcean",
        "VISUALOCEAN_ROOT": "C:/VisualOcean",
        "PYTHONIOENCODING": "utf-8",
        "VISUALOCEAN_HIDE_APP_TOOLS": "1"
      }
    }
  }
}
~~~

VISUALOCEAN_HIDE_APP_TOOLS hides local control buttons from the model while keeping them available in the local panel.

The command-line interface retains the compatibility parameters for selecting a visual configuration and query settings. Use them only when you need a fixed local setup.

~~~bash
python -m v6.visualocean_v6_mcp --character B1_V6.2
~~~

If screenshots are rendered outside the repository, set VISUALOCEAN_WORKSPACE_DIR to the allowed project directories so screenshot review can read them safely.

## Optional project rule

Copy rules/visualocean.mdc into the project's .cursor/rules/ directory when you want the agent to use the visual guidance workflow automatically.

The plugin does not make a production claim. Verify the local service and the generated project yourself.

