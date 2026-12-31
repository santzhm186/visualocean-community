<a id="english"></a>

# VisualOcean · 忆海

[English](#english) · [简体中文](README.md#zh) · [FPS comparisons](#v64-fps) · [Deploy from source](#quickstart) · [MCP](#mcp)

**Visual memory for coding agents.** VisualOcean runs locally and uses MCP to give your agent guidance on color, materials and composition before it writes code.

> **Technical validation only.** We recommend [deploying from source](#quickstart) if you want to try it. We do not recommend the Windows one-click packages.

<a id="v64-fps"></a>

## One FPS brief, three models

Each model built a first-person shooter in Godot twice, with VisualOcean off (left) and on (right). The same brief specified cover, raised platforms, two weapons, two enemy types and a heads-up display (HUD). It left the art style, palette and lighting open.

### DeepSeek Flash

| Off · 钢铁防线 | On · 烬垒防线 |
|:---:|:---:|
| ![DeepSeek Flash · 钢铁防线 · VisualOcean off](docs/assets/fps/deepseek-off.png) | ![DeepSeek Flash · 烬垒防线 · VisualOcean on](docs/assets/fps/deepseek-on.png) |

Blue floor lights lead the eye down a corridor on the left. On the right, a low sun picks out the edges of the cover and the silhouette of a tower.

### Gemini 4 Neo

| Off · 钢铁堡垒 | On · 铁穹协议 |
|:---:|:---:|
| ![Gemini 4 Neo · 钢铁堡垒 · VisualOcean off](docs/assets/fps/neo-off.png) | ![Gemini 4 Neo · 铁穹协议 · VisualOcean on](docs/assets/fps/neo-on.png) |

Look past the striped barrier on the left. The second arena opens onto elevated walkways and a pale city skyline.

### Grok 4.7

| Off · 钢铁前线 | On · 锈原哨所 |
|:---:|:---:|
| ![Grok 4.7 · 钢铁前线 · VisualOcean off](docs/assets/fps/grok-off.png) | ![Grok 4.7 · 锈原哨所 · VisualOcean on](docs/assets/fps/grok-on.png) |

The second view gives the weapon a more pronounced silhouette. The walls and ground still have large areas of flat color.

All six games ran in Godot 4.7.2. Each of the three builds with VisualOcean took longer to generate. With one run per condition and different camera angles, these images alone cannot tell us whether the games play better or how the models rank.

[Menus and gameplay](docs/SHOWCASE.md#games) · [Three more Grok scenes](docs/SHOWCASE.md#variations) · [Ten earlier FPS games](docs/SHOWCASE.md#earlier)

<a id="pelican"></a>

Other examples include a [cycling pelican](docs/SHOWCASE.md#pelican), a [turntable](docs/SHOWCASE.md#turntable) and a [rainy storefront](docs/SHOWCASE.md#storefront).

## How visual memory works

In a shooter, the player needs to spot an enemy against a wall, judge the distance to cover and read the ammunition count at a glance. VisualOcean can recall relationships relevant to those decisions, such as how much the foreground stands out from the background and where a bright accent draws the eye. The agent can apply those cues to a new scene without copying a particular image.

Our **working hypothesis** is that a model can spend less effort reconsidering visual choices and devote more attention to level structure, controls and game logic. This might improve visual consistency and help the model finish more of the requested features. These examples cannot show how a model allocates its reasoning effort or whether the effect generalizes.

To prepare a [visual configuration](docs/CHARACTERS.md), we review permissions and select material, extract visual features, organize recurring relationships into searchable memory, test scene queries and package the configuration. The public release provides prebuilt configurations, a local service, MCP tools and client plugins.

<a id="quickstart"></a>

## Deploy from source

Use Python 3.12 and allow internet access during setup. Text queries run on a CPU. In addition to the visual configuration and Python dependencies, the first query may download about 1.5 GB for the text encoder. Screenshot review requires additional vision models.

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

`B1_V6.2` is an example configuration ID. The command line uses `--character` to select it. Look for `active=True` and two successful tool calls marked `OK`. This checks the local service in a temporary session. Your coding agent needs a separate connection.

### Enable VisualOcean

From the repository directory, run `python -m v6.companion_server --port 17890`. On Windows, use `.\.venv\Scripts\python.exe` in place of `python` if the virtual environment is inactive. Open the [local console](http://127.0.0.1:17890), enable VisualOcean and select an installed configuration. Keep the console accessible only on your machine.

<a id="mcp"></a>

## Connect a coding agent

For clients that support `mcpServers`, replace the example paths with absolute paths on your machine. Use the Python executable in the virtual environment.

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

On Windows, set `command` to the absolute path to `.venv\Scripts\python.exe`. Use forward slashes or escape each backslash in JSON. Save the settings and restart your client.

[Cursor](plugins/cursor-visualocean/) · [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<a id="try-a-scene"></a>

## Try a scene

> Before writing code, ask VisualOcean how to make an enemy stand out behind cover at dusk. Build a small Godot scene, keep the ammo counter legible against both walls and sky, and explain which suggestions you used.

If the client can render a screenshot, you can ask the agent to review it. Only grant access to a folder you authorize and remove sensitive information from screenshots. Tool results may reach your model provider. See [Security and privacy](SECURITY.md).

## License

This project uses the custom [NO Claude, NO Anthropic license](LICENSE). Eligible users may use, modify, and redistribute it while preserving the full terms and notices. [Third-party terms](THIRD_PARTY_NOTICES.md) apply separately.

Visual configuration archives may include their own license files. Preserve the repository license, configuration licenses, and third-party notices when using or redistributing them.
