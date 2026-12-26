<a id="english"></a>

# VisualOcean · 忆海

**Visual memory for coding agents.** Connect VisualOcean through MCP so your agent can plan a scene, choose colors and materials, and check a screenshot against its plan. The memory runs locally. Your agent writes the code.

[简体中文](README.md#zh) · [Download for Windows](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0) · [Quickstart](#quickstart) · [Connect an agent](#mcp) · [Compare screenshots](#v64-fps)

<a id="v64-fps"></a>

## What it does

VisualOcean provides prebuilt visual memory profiles for scene planning. A connected agent can query colors, materials, objects, spatial relationships and composition, then use the result while writing a project. Screenshot review is available when the host grants access to a permitted folder.

The public release contains the runtime, host plugins, installers and prebuilt profiles. It does not contain the private training archive.

## How profiles are developed

At a high level, a profile passes through authorized input review, visual feature extraction, memory and relationship organization, scene-query validation, and runtime packaging. This outline describes the product direction only. Data composition, training parameters, internal module names, experiment records and reproducibility instructions are maintained privately because the training process is still being explored.

A released profile is an experimental engineering artifact. The public documentation does not claim that the high-level outline alone can reproduce the profile or its results.

<a id="quickstart"></a>

## Get started

Use Python 3.12 and allow internet access for setup. A CPU is enough for text queries. The first query may download about 1.5 GB for the text encoder, in addition to the profile and Python dependencies. Screenshot checks need additional models.

### Windows installer

1. Download the [V6.4.0 release](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0). Choose **Windows-OneClick-B1_27yr_V6.4** (~1.43 GB) for the profile shown above, or **Windows-OneClick-Lite** (~1.2 MB) to choose a profile later.
2. Extract the ZIP to a permanent folder, run `一键部署_Windows.bat` and select your client when prompted. With Lite, run `按需下载其他16角色包.bat` to install a profile.
3. Run `启动本地控制台.bat`, enable VisualOcean and select a profile. Restart your client and [try a scene](#try-a-scene). [Windows setup guide in Chinese](packaging/windows/部署使用说明_README.md)

### From source

Run one of the following with Git installed. The default download is the smaller `B1_V6.2` profile (~78 MiB). The probe asks about a rainy street corner and a streetlamp without calling a coding model.

**Windows PowerShell**

```powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --character B1_V6.2
```

**macOS / Linux**

```bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --character B1_V6.2
```

Check for `Using character=B1_V6.2`, `active=True` and successful calls to both tools. This checks the local service. Your agent needs a separate connection.

<a id="v64-architecture"></a>

### Use the profile in the screenshots

The probe uses an isolated session and defaults to 60% strength. To test the larger profile and open the console, run the following from the repository. On Windows, replace `python` with `.\.venv\Scripts\python.exe` if the virtual environment is inactive.

```bash
python -m v6.install_bundle --character B1_27yr
python -m v6.quickstart_probe --character B1_27yr_V6.4 --strength 80
python -m v6.companion_server --port 17890
```

In the [local console](http://127.0.0.1:17890), enable VisualOcean and select **B1_27yr_V6.4 · Pro · 80%**. The probe does not save these settings. Keep the console local. [Browse profiles](docs/CHARACTERS.md)

<a id="mcp"></a>
<a id="plugins"></a>

## Connect an agent

[Cursor](plugins/cursor-visualocean/) · [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<details>
<summary>Manual MCP configuration for a source checkout</summary>

For clients that accept `mcpServers`, merge this entry into your existing configuration. Replace each repository path with its absolute path. On Windows, point `command` to the virtual environment's `.venv/Scripts/python.exe`. Restart the client.

```json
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
```

</details>

<a id="try-a-scene"></a>

### Try a scene

> Build a rainy street in Three.js. Check the active profile with `vo_v6_list_characters`, get lighting and colors from `vo_v6_conceive`, then ask `vo_v6_recall_entity` about a streetlamp. Show me which suggestions made it into the code.

If your agent can render the scene, ask it to review the screenshot with `vo_v6_reflect`. Use a permitted folder and keep sensitive information out of screenshots. Tool results may reach your coding provider. [Security and privacy](SECURITY.md)

<a id="training"></a>

## Training scope

Public releases provide prebuilt profiles and the runtime. The training pipeline is maintained privately while it is being explored. This repository does not publish training commands, parameter values, data composition or reproducibility instructions.

## License

The custom [NO Claude, NO Anthropic license](LICENSE) allows commercial use, modification and redistribution by eligible users. Preserve the full terms and notices. Anthropic, its affiliates and their employees are excluded. Section 4 sets narrow conditions for transient Claude Code assistance, including no retention, training, evaluation or reuse. [Third-party terms](THIRD_PARTY_NOTICES.md) apply separately.

The [program license](LICENSE) and bundle notices are separate. The released `B1_20yr_V6.2` and `B1_27yr_V6.4` archives each contain an Apache 2.0 LICENSE. Keep the notices shipped with each component.
