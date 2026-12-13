<div align="center">

<img src="plugins/antigravity-visualocean/assets/logo.svg" alt="" width="80" height="80" />

# 忆海 · VisualOcean

**Visual memory for AI coding agents · 让编程代理查询场景配色、材质与空间关系**

[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Release](https://img.shields.io/badge/release-v6.2.2-03779a)](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)
[![CPU](https://img.shields.io/badge/inference-CPU-23775d)](#english)

[English](#english) · [简体中文](#简体中文) · [Roadmap / 路线图](ROADMAP.md) · [B1 download / 角色包下载](https://github.com/santzhm186/visualocean-community/releases/download/v6.2.2/B1_V6.2.zip) · [Data & license / 数据与授权](docs/B1.md)

</div>

![Example renders comparing a coding agent with and without VisualOcean](docs/assets/hero_ab_comparison.jpg)

![Rainy convenience store renditions from two models with three memory profiles](docs/assets/hero_konbini_3way.jpg)

*Illustrative renders from development experiments. Only B1 ships with this release. The comparisons do not isolate the effect of retrieval.*<br>
*以上为研发阶段的渲染示例。本次发布提供 B1，图中差异不能单独归因于记忆召回。*

## English

VisualOcean is a local MCP server. Ask a coding agent to build a rainy street
and it can query a scene palette, lighting ratios, the roughness of a streetlight
or placement estimates for a bench near a tree. The agent creates the scene.
VisualOcean returns structured data and can review a rendered screenshot.

The B1 bundle runs on CPU without the original images or a training database.
Its 2,383 entity prototypes and 24,000 stored spatial relations come from
41,830 distinct visual inputs. [Explore its sources and limits](docs/B1.md).

### Run a first query

Use Python 3.12 in a virtual environment. The source checkout and the wheel
are alternative installs. The examples below use the checkout.

```bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download B1 with the installer. It checks the SHA-256 pinned in this release
before extracting the bundle and never overwrites an existing installation.

```bash
python -m v6.install_bundle
python -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene"
```

**Signed-in or manual download** — If the repository is private, sign in to
GitHub, download [B1_V6.2.zip](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)
and run `python -m v6.install_bundle --archive /path/to/B1_V6.2.zip` instead
of the first command. Keep the archive intact. As of `v6.2.2`, official bundles
use a pickle-free `safetensors` + JSON format (existing `v6.2.1` users can migrate
a trusted local bundle with `python -m v6.convert_bundle <old_dir> --out-dir <new_dir> --allow-legacy-pickle`).
[Security notes](SECURITY.md) · [SHA256SUMS.txt](https://github.com/santzhm186/visualocean-community/releases/download/v6.2.2/SHA256SUMS.txt)

The first query downloads [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)
from Hugging Face if missing. The weights alone are about 1.5 GB, separate
from B1 (78.38 MiB), PyTorch and other dependencies. A successful probe prints
`active=True`, a palette, lighting and an entity result. For example, the B1
probe retrieved `streetlight` for `streetlamp`. Results can vary by version.

For offline text queries, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`
after the first run. Screenshot reflection also uses DINOv2 and Depth Anything V2.
Ingestion needs additional models. Run those paths once online before taking
them offline. Set `HF_HUB_CACHE` to reuse an existing model cache.

### Connect an agent

Use the [shared configuration](#mcp) or a [host plugin](#plugins). Run
`python -m v6.companion_server --port 17890` to access the optional
[local console](http://127.0.0.1:17890). Choose the active bundle, adjust
strength from 0 to 100 and select an HDR mode.

### Train or extend a bundle

Install the [ingestion dependencies](#training) and use only images you have
permission to process. The two examples below create new bundles. The GPU
path was tested on a 12 GB NVIDIA GPU with a CUDA-enabled PyTorch build and
a parse batch size of one. CPU parsing can take considerably longer.

## 简体中文

忆海是本地运行的 MCP 服务。编程代理创建雨夜街景时，可以先查询整体色板和光比，
再查询路灯的粗糙度、长椅与树的相对位置。代理负责生成代码，忆海提供结构化参数，
也可以检查渲染后的截图。

B1 能在 CPU 上运行，无需原图库或训练数据库。它从 41,830 个不同的视觉素材中
形成了 2,383 个实体原型。训练时统计到 24,638 组空间关系，导出后保留 24,000 组。
[查看来源、统计口径和使用范围](docs/B1.md)。

### 跑通第一次查询

推荐 Python 3.12。以下是 Windows PowerShell 的源码安装示例，无需修改脚本执行策略。
macOS 和 Linux 可使用上方英文区的命令。

```powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**仓库处于私有状态时**，请登录 GitHub，在 [v6.2.2 发布页](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)
下载 `B1_V6.2.zip` 到项目目录。安装器会在解压前核对 SHA-256，并保留已有安装。

```powershell
.\.venv\Scripts\python.exe -m v6.install_bundle --archive .\B1_V6.2.zip
.\.venv\Scripts\python.exe -m v6.quickstart_probe --prompt "雨夜街角的便利店 Three.js 场景"
```

公开访问时，安装命令可省略 `--archive` 及其路径，自动下载官方包。
自 `v6.2.2` 起，官方角色包采用无 `pickle` 的 `safetensors` + JSON 纯数据格式（已有 `v6.2.1`
旧包的用户可用 `python -m v6.convert_bundle <旧目录> --out-dir <新目录> --allow-legacy-pickle`
无损迁移可信本地包）。[安全说明](SECURITY.md) · [校验清单](https://github.com/santzhm186/visualocean-community/releases/download/v6.2.2/SHA256SUMS.txt)

首次查询会按需下载约 1.5 GB 的 SigLIP2 权重。它与约 78.38 MiB 的 B1 角色包、
PyTorch 和其他依赖分别下载。出现 `active=True`、色板、光照与实体结果即表示查询成功。
已有缓存时可指定 `HF_HUB_CACHE`。首次运行成功后，设置 `HF_HUB_OFFLINE=1`
和 `TRANSFORMERS_OFFLINE=1` 即可离线执行文本查询。截图反思还会用到 DINOv2 和
Depth Anything V2，训练另需多组模型。请先联网跑通相应功能再离线使用。

### 接入编程代理

可使用下方通用配置或原生插件。独立控制台启动命令为
`python -m v6.companion_server --port 17890`，在浏览器中打开
[本机控制台](http://127.0.0.1:17890) 即可选择角色、设置 0–100 干预强度并调节 HDR。

<a id="mcp"></a>
## MCP

Use absolute paths in Cursor's `.cursor/mcp.json` or Claude Code's `.mcp.json`.
Replace both copies of `/path/to/visualocean-community`. On Windows, use
`C:/path/to/visualocean-community/.venv/Scripts/python.exe` for `command`.

请把示例中的目录替换为仓库绝对路径。Windows 的 `command` 应指向
`.venv/Scripts/python.exe`，JSON 路径可使用正斜杠。

```json
{
  "mcpServers": {
    "visualocean": {
      "command": "/path/to/visualocean-community/.venv/bin/python",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "/path/to/visualocean-community",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

| Tool | Purpose / 用途 |
|---|---|
| `vo_v6_open_console` | Open the control panel / 打开控制台 |
| `vo_v6_app_control` | App controls / 控制台内部操作 |
| `vo_v6_list_characters` | List installed bundles and counts / 已安装角色及统计 |
| `vo_v6_conceive` | Scene plan, palette, lighting and camera / 构思、色板、光照与镜头 |
| `vo_v6_recall_entity` | Entity and material lookup / 实体与材质召回 |
| `vo_v6_spatial_prior` | Relative placement estimates / 空间关系估计 |
| `vo_v6_layer_step_recall` | Retrieve cues for the next layer / 层间增量召回 |
| `vo_v6_assemble` | Assemble compatible JS modules / 装配多模块场景 |
| `vo_v6_reflect` | Review a screenshot / 渲染截图反思 |

Set `compact=false` on `vo_v6_conceive` for the full blueprint and
`interface_schema` needed by the assembler. Check `confident_match` before
using a recalled entity. The camera prior is horizontal FOV. Convert to
vertical FOV for Three.js using radians in `2 * atan(tan(fovX / 2) / aspect)`.

若要装配多模块，构思时设置 `compact=false` 获取完整蓝图和接口。实体置信度低时，
优先采用全局氛围参数。镜头先验为水平视场角，接入 Three.js 前请先换算为垂直视场角。

<a id="plugins"></a>
### Plugins · 原生插件

[Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<a id="training"></a>
## Training · 训练和增量喂养

Run these commands in the activated environment. Each output name must be new.
Use `lived_reality` for real photographs and `game_virtual` for synthetic scenes.
Only real photographs enter the sealed cold pool. See `python -m v6.train_cli train --help`.

以下命令在已激活的虚拟环境中运行，输出目录须为新目录。仅使用有权处理的图片。
实拍照片用 `lived_reality`，合成场景用 `game_virtual`。只有实拍素材进入封存冷池。
建议使用支持 CUDA 的 PyTorch。已用 12 GB 显存、单图解析批次验证短程训练。

```bash
python -m pip install -r requirements-ingest.txt

# Add images to a copy of B1 / 基于 B1 生成新包
python -m v6.train_cli feed --base-bundle B1_V6.2 --images-dir ./my_photos --medium lived_reality --out-name B1_custom --parse-batch-size 1 --passes 2 --steps 80

# Train from scratch / 从零训练
python -m v6.train_cli train --images-dir ./my_corpus --out-name MyChar --cold-ratio 0.25 --parse-batch-size 1 --steps 200
```

## Wheel · Python 安装包

Download the wheel from [Releases](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2).
In a clean virtual environment, run the following commands. The wheel uses
`~/.visualocean/characters_v6` by default. A checkout uses `./characters_v6`.
Set `VISUALOCEAN_CHARS_V6_DIR` to share a bundle directory.

在虚拟环境中安装下载好的 wheel。安装包默认从用户目录下的
`.visualocean/characters_v6` 读取角色，源码运行默认从项目的 `characters_v6` 读取。
可设置 `VISUALOCEAN_CHARS_V6_DIR` 让两者共用目录。

```bash
python -m pip install visualocean-6.2.2-py3-none-any.whl
visualocean-install-bundle --archive B1_V6.2.zip
visualocean-probe --entity streetlamp
```

## Project · 项目资料

[Roadmap](ROADMAP.md) · [Architecture](V6_ARCHITECTURE_BLUEPRINT.md) · [Contributing & tests](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md)

The project code, B1 and the comparison images are released under
[Apache-2.0](LICENSE) except where a component specifies its own license.
See [third-party notices](THIRD_PARTY_NOTICES.md) and [B1 provenance](docs/B1.md).

除另行标注的组件外，项目代码、B1 和展示图采用 [Apache-2.0](LICENSE)。
第三方依赖、原始训练素材及单独下载的模型各自适用其原有条款。
