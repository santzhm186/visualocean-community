<a id="english"></a>

# VisualOcean · 忆海

[English](#english) · [简体中文](#zh) · [FPS 实机对照](#v64-fps) · [Deploy from source](#quickstart) · [源码部署](#quickstart-zh) · [MCP](#mcp) · [接入指南](#mcp-zh)

**Visual memory for coding agents.** VisualOcean runs locally and uses MCP to give your agent guidance on color, materials and composition before it writes code.

**忆海为编程助手提供审美记忆。** 写代码前，助手可以通过 MCP 向本机运行的忆海查询配色、材质和构图建议。

**我们正在深入研究全新架构，并同步推进忆海的重构。**
> **Technical validation only.** We recommend [deploying from source](#quickstart) if you want to try it. We do not recommend the Windows one-click packages.
>
> **目前仅完成技术验证。** 有兴趣的开发者可以[从源码自行部署](#quickstart-zh)。不推荐使用 Windows 一键安装包。

<a id="v64-fps"></a>
<a id="v64-fps-zh"></a>

## One FPS brief, three models · 三个模型，同一道射击游戏题

Each model built a first-person shooter in Godot twice, with VisualOcean off (left) and on (right). The same brief specified cover, raised platforms, two weapons, two enemy types and a heads-up display (HUD). It left the art style, palette and lighting open.

三个模型拿到同一份需求，各用 Godot 制作了两款第一人称射击游戏。要求有掩体、高低平台、两种武器、两类敌人和战斗界面，美术风格、配色和光照由模型决定。**左图关闭忆海，右图开启忆海。**

### DeepSeek Flash

| Off · 关闭 · 钢铁防线 | On · 开启 · 烬垒防线 |
|:---:|:---:|
| ![DeepSeek Flash · 钢铁防线 · VisualOcean off](docs/assets/fps/deepseek-off.png) | ![DeepSeek Flash · 烬垒防线 · VisualOcean on](docs/assets/fps/deepseek-on.png) |

Blue floor lights lead the eye down a corridor on the left. On the right, a low sun picks out the edges of the cover and the silhouette of a tower.

左图的蓝色地灯把视线引向走廊深处。右图里，低垂的太阳勾出了掩体边缘和远处的塔楼。

### Gemini 4 Neo

| Off · 关闭 · 钢铁堡垒 | On · 开启 · 铁穹协议 |
|:---:|:---:|
| ![Gemini 4 Neo · 钢铁堡垒 · VisualOcean off](docs/assets/fps/neo-off.png) | ![Gemini 4 Neo · 铁穹协议 · VisualOcean on](docs/assets/fps/neo-on.png) |

Look past the striped barrier on the left. The second arena opens onto elevated walkways and a pale city skyline.

左图里，黄黑相间的路障挡在眼前。右图的视野越过高架通道，一直延伸到雾中的城市天际线。

### Grok 4.7

| Off · 关闭 · 钢铁前线 | On · 开启 · 锈原哨所 |
|:---:|:---:|
| ![Grok 4.7 · 钢铁前线 · VisualOcean off](docs/assets/fps/grok-off.png) | ![Grok 4.7 · 锈原哨所 · VisualOcean on](docs/assets/fps/grok-on.png) |

The second view gives the weapon a more pronounced silhouette. The walls and ground still have large areas of flat color.

右图的枪身轮廓更突出，墙面和地面依然有大面积的单色区域。

All six games ran in Godot 4.7.2. Each of the three builds with VisualOcean took longer to generate. With one run per condition and different camera angles, these images alone cannot tell us whether the games play better or how the models rank.

六个工程都在 Godot 4.7.2 中跑通了。这三组里，开启忆海后生成用时都更长。每种情况只生成了一次，截图机位也不同。仅凭这些画面无法判断游戏是否更好玩，也无法给模型排出高下。

[Menus and gameplay](docs/SHOWCASE.md#games) · [Three more Grok scenes](docs/SHOWCASE.md#variations) · [Ten earlier FPS games](docs/SHOWCASE.md#earlier)

[菜单与实机画面](docs/SHOWCASE.md#games) · [另外三种 Grok 场景](docs/SHOWCASE.md#variations) · [早期十款 FPS](docs/SHOWCASE.md#earlier)

<a id="pelican"></a>

[More examples · 其他案例](docs/SHOWCASE.md#other) · [Cycling pelican · 骑车的鹈鹕](docs/SHOWCASE.md#pelican) · [Turntable · 黑胶唱机](docs/SHOWCASE.md#turntable) · [Rainy storefront · 雨夜便利店](docs/SHOWCASE.md#storefront)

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

<a id="zh"></a>

## 忆海 VisualOcean · 中文说明

[English](#english) · [FPS 实机对照](#v64-fps-zh) · [更多案例](docs/SHOWCASE.md) · [源码部署](#quickstart-zh) · [接入编程助手](#mcp-zh) · [视觉配置目录](docs/CHARACTERS.md)

忆海是通过 MCP 接入编程助手的本地审美记忆服务。助手可以在写代码前查询配色、材质、空间布局、物体关系和构图建议，也可以在场景完成后检查截图。**当前公开版本仅用于技术验证，不推荐使用 Windows 一键安装包。** 有兴趣的开发者可以从源码自行部署。

### 核心原理

在射击游戏里，玩家得一眼看清墙边的敌人，判断自己离掩体有多远，还要能随时读出剩余弹药。实现这些目标，可以从画面中的关系入手。比如，敌人与墙面之间需要多大的明暗反差？画面里最亮的一点会把视线引向哪里？

忆海把这类构图、色彩和空间关系沉淀为审美记忆。模型按任务召回这些关系，就有了一个可供实现的视觉参照。它不对应某一张具体图片，可以用在许多不同的场景里。

我们的**工作假设**是，有了这样的参照，模型可以少花一些精力反复推敲视觉方向，把更多注意力留给关卡结构、交互和功能实现。这可能让画面更协调，也可能提高功能完成度。目前还没有直接测量模型如何分配推理资源，现有案例也不足以证明这种效果普遍成立。

形成一份[视觉配置](docs/CHARACTERS.md)时，我们先核对素材授权、确定范围，再提取视觉特征，把反复出现的关系整理成可查询的记忆。最后检查场景查询结果，封装为可部署的配置。公开仓库提供预先构建的视觉配置、本地服务、MCP 工具和客户端插件。

<a id="quickstart-zh"></a>

### 从源码部署

推荐使用 Python 3.12，安装时需要联网。文字查询可以在 CPU 上运行。除视觉配置和 Python 依赖外，首次查询可能还需下载约 1.5 GB 的文本编码模型。截图检查需要额外的视觉模型。

#### Windows PowerShell

~~~powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --character B1_V6.2
~~~

#### macOS / Linux

~~~bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --character B1_V6.2
~~~

`B1_V6.2` 是示例视觉配置的编号，命令行沿用 `--character` 参数来选择配置。看到 `active=True` 且两次工具调用都返回 `OK`，说明本机查询已跑通。这次检查使用临时会话，编程助手需要单独接入。

#### 启用忆海

在仓库目录运行 `python -m v6.companion_server --port 17890`。Windows 下如果没有激活虚拟环境，请把 `python` 换成 `.\.venv\Scripts\python.exe`。打开[本机控制台](http://127.0.0.1:17890)，启用忆海并选择已安装的视觉配置。控制台仅供本机访问。

<a id="mcp-zh"></a>

### 通过 MCP 接入编程助手

如果客户端支持 `mcpServers`，把下面的示例路径替换为本机绝对路径，并使用虚拟环境里的 Python。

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

Windows 下将 `command` 设为 `.venv\Scripts\python.exe` 的绝对路径。JSON 中可用正斜杠，也可以将每个反斜杠写成两个。保存后重启客户端。

[Cursor](plugins/cursor-visualocean/) · [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<a id="try-a-scene-zh"></a>

### 使用示例

> 写代码前，先问忆海怎样让黄昏时掩体后面的敌人更容易辨认。用 Godot 做一个小场景，让弹药计数在亮天空和暗墙面前都能看清。完成后说明采用了哪些建议。

如果客户端可以渲染截图，还可以请助手检查画面。只授权需要访问的目录，截图中请勿包含敏感信息。工具返回的内容可能会发送给你使用的模型服务商，详见[安全与隐私](SECURITY.md)。

### 许可

本项目采用自定义的 [NO Claude, NO Anthropic 许可](LICENSE)。符合条件的用户可以商用、修改和分发，但分发时必须保留完整条款和声明。[第三方条款](THIRD_PARTY_NOTICES.md) 单独适用。

视觉配置压缩包可能附带独立许可文件。使用或再分发时，请同时保留仓库许可、配置包许可和第三方组件声明。

[回到实机对照](#v64-fps-zh) · [返回顶部](#english)
