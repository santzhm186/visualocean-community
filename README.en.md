# VisualOcean �� �亣

**An aesthetic-memory service for coding agents.**

VisualOcean connects to a coding agent through MCP and provides visual guidance for colors, materials, object relationships, spatial layout, and composition before code is written. The service runs locally while the coding agent writes the project.

[��������](README.md) �� [Source deployment](#quickstart) �� [MCP connection](#mcp) �� [Visual configurations](docs/CHARACTERS.md) �� [License](LICENSE)

## Current status and deployment guidance

The public release is a technical validation build. It is intended to test the idea of providing aesthetic memory as an external visual prior for a model. Results depend on the model, task, visual configuration, and deployment method. They should not be treated as a general performance conclusion or a production commitment.

The Windows one-click archives on the release page are kept for compatibility and demonstrations. They are not the recommended installation path. Developers who are interested in the project should deploy from source and handle Python dependencies, model downloads, platform compatibility, and client integration themselves.

## Core idea

This is the current working hypothesis of the project. VisualOcean does not simply attach a fixed reference image to a prompt. It stores selected visual preferences such as composition, color hierarchy, material cues, spatial order, and object relationships as reusable aesthetic memory. When recalled during a task, the memory provides structured guidance about the visual relationships to build rather than a target image to copy.

During UI, web, or other visual generation, the model can use this non-specific visual guidance as a construction reference. This reduces repeated visual-direction search, description, and decision work, leaving more context for behavior, layout, interaction, and code implementation. Our current technical validation suggests that this division may improve visual coherence and reduce tension between visual design and functional implementation. Results remain dependent on the model, task, aesthetic configuration, and deployment method. There is no systematic benchmark yet showing a universal improvement.

## Capabilities

- Query colors, materials, object relationships, spatial layout, and composition
- Provide visual constraints that a model can call before writing code
- Review a rendered screenshot after the host grants access to an allowed folder
- Connect through MCP to clients such as Cursor, Antigravity, DeepSeek Harness, and Pi

The public repository provides the visual runtime, MCP tools, client plugins, and prebuilt visual configurations. It does not include the private training archive.

## High-level preparation flow

The public documentation keeps only the high-level outline.

1. Review input authorization and scope
2. Extract visual features
3. Organize aesthetic relationships into callable memory
4. Validate scene queries and runtime behavior
5. Package the result as a deployable visual configuration

Data composition, training parameters, internal module names, experiment records, and reproducibility instructions remain private while the research process is being explored.

<a id="quickstart"></a>

## Deploy from source

Python 3.12 is recommended. Text queries can run on a CPU. The first query may download about 1.5 GB for a text encoder in addition to the visual configuration and Python dependencies. Screenshot review needs additional vision models.

### Windows PowerShell

~~~powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --character B1_V6.2
~~~

### macOS / Linux

~~~bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --character B1_V6.2
~~~

B1_V6.2 is an example visual configuration ID. The **--character** option is a legacy compatibility name in the command line interface. The documentation calls it a visual configuration. A successful query is enough to continue with client integration. The coding agent needs its own MCP configuration.

<a id="mcp"></a>

## Connect an agent

Use the Python executable inside the virtual environment and replace the paths with absolute paths on your machine.

~~~json
{
  "mcpServers": {
    "visualocean": {
      "command": "/path/to/visualocean-community/.venv/bin/python",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "/path/to/visualocean-community",
        "VISUALOCEAN_ROOT": "/path/to/visualocean-community",
        "PYTHONIOENCODING": "utf-8",
        "VISUALOCEAN_HIDE_APP_TOOLS": "1"
      }
    }
  }
}
~~~

On Windows, set **command** to the absolute path of **.venv\Scripts\python.exe**. Restart the client after saving the configuration.

[Cursor](plugins/cursor-visualocean/) �� [Antigravity](plugins/antigravity-visualocean/) �� [DeepSeek Harness](plugins/dsh-visual-ocean/) �� [Pi](plugins/pi-visualocean/)

<a id="try-a-scene"></a>

## Example request

> Build a rainy street in Three.js. Query the active visual configuration, then ask for colors, lighting, and material guidance for a streetlamp. After the scene is complete, explain which suggestions became code.

If the client can render the scene, ask it to review the screenshot. Use an authorized folder and keep sensitive information out of screenshots. Tool results may reach the model provider you use. See [Security and privacy](SECURITY.md).

## Limits and research scope

The current build validates the visual-memory service, MCP calls, and local runtime path. It does not promise the same result for every model, project type, or platform, and it does not replace design, engineering, or project testing.

The public release does not provide training commands, parameter values, data ratios, experiment records, or a reproducibility guide. Interested developers may deploy and test it themselves and are responsible for dependency installation, model downloads, resource authorization, and compatibility troubleshooting.

## License

This project uses the custom [NO Claude, NO Anthropic license](LICENSE). Eligible users may use, modify, and redistribute it while preserving the full terms and notices. [Third-party terms](THIRD_PARTY_NOTICES.md) apply separately.

Visual configuration archives may include their own license files. Preserve the repository license, configuration licenses, and third-party notices when using or redistributing them.

