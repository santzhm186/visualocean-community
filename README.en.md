<a id="english"></a>

# VisualOcean · 忆海

**Visual memory for coding agents.** Connect VisualOcean through MCP so your agent can plan a scene, choose colors and materials, and check a screenshot against its plan. The memory runs locally. Your agent writes the code.

[简体中文](README.md#zh) · [Download for Windows](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0) · [Quickstart](#quickstart) · [Connect an agent](#mcp) · [Compare screenshots](#v64-fps)

<a id="v64-fps"></a>

## One Godot task, three coding models

Each model used High reasoning and the same prompt for a first-person shooter with cover, raised platforms, two weapons, two enemy types and a HUD. The prompt left style, palette and lighting open. Look at the skyline, the cover and the weapon in each pair.

| Model | VisualOcean off | [B1 at 27](docs/B1_27yr.md) · Pro 80% |
|---|---|---|
| **DeepSeek Flash** | ![DeepSeek Flash OFF](docs/assets/fps_v64/dsh-flash-high-off.png) | ![DeepSeek Flash Pro 80%](docs/assets/fps_v64/dsh-flash-high-v64pro80.png) |
| **Gemini 4 Neo** | ![Gemini 4 Neo OFF](docs/assets/fps_v64/agy-neon-high-off.png) | ![Gemini 4 Neo Pro 80%](docs/assets/fps_v64/agy-neon-high-v64pro80.png) |
| **Grok 4.7** | ![Grok 4.7 OFF](docs/assets/fps_v64/grok-47-high-off.png) | ![Grok 4.7 Pro 80%](docs/assets/fps_v64/grok-47-high-v64pro80.png) |

<a id="scores"></a>
<a id="grok-5tier"></a>

These are single runs with different camera positions. All six projects ran in Godot 4.7.2. Generation took longer with Pro in all three pairs. Grok's Pro scene still has large flat surfaces. [Its No Mercy run](docs/assets/fps_v64/grok-47-high-v64nomercy100.png) added texture but took 15.2 minutes versus 8.2 for Pro. These examples show what changed in one task. They do not establish a general quality ranking.

[All V6.4 screenshots, including menus and the Grok mode comparison](docs/assets/fps_v64/)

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

<details>
<summary>Optional · Create a V6.2 profile from your own photos</summary>

The public `train` and `feed` commands export **V6.2** profiles. For the native V6.4 profile, use the [prebuilt bundle](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0). Use images you have permission to process and a new output name. A GPU is recommended.

```bash
python -m pip install -r requirements-ingest.txt
python -m v6.train_cli train --images-dir ./my_photos --out-name MyProfile --medium lived_reality
```

For synthetic scenes, use `--medium game_virtual`. See `python -m v6.train_cli feed --help` to extend a profile.

</details>

## License

The custom [NO Claude, NO Anthropic license](LICENSE) allows commercial use, modification and redistribution by eligible users. Preserve the full terms and notices. Anthropic, its affiliates and their employees are excluded. Section 4 sets narrow conditions for transient Claude Code assistance, including no retention, training, evaluation or reuse. [Third-party terms](THIRD_PARTY_NOTICES.md) apply separately.

The [program license](LICENSE) and bundle notices are separate. The released `B1_20yr_V6.2` and `B1_27yr_V6.4` archives each contain an Apache 2.0 LICENSE. Keep the notices shipped with each component.
