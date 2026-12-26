<a id="english"></a>

# VisualOcean · 忆海

**Visual memory for coding agents.** Connect VisualOcean through MCP so your agent can plan a scene, choose colors and materials, and check a screenshot against its plan. The memory runs locally. Your agent writes the code.

[简体中文](#zh) · [Download for Windows](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0) · [Quickstart](#quickstart) · [Connect an agent](#mcp) · [Compare screenshots](#v64-fps)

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

---

<a id="zh"></a>

# 忆海 · VisualOcean

**给编程助手一份视觉记忆。** 通过 MCP 接入后，助手可以在写代码前查询配色、材质和空间布局，生成画面后再用截图检查效果。忆海在本机运行，代码由你的编程助手编写。

[English](#english) · [下载 Windows 版](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0) · [直接上手](#quickstart-zh) · [接入编程助手](#mcp-zh) · [查看实机对照](#v64-fps-zh)

<a id="v64-fps-zh"></a>

## 公开能力示例

公开仓库只保留少量能力展示。对照图用于说明使用场景，不构成模型排名，也不公开完整提示词、参数组合或内部实验记录。

角色包的大致形成过程包括授权素材检查、视觉特征提取、记忆与关系组织、场景查询验证和运行时打包。具体数据组成、训练参数、内部模块、实验记录和可复现教程仍在私有研发中。

<a id="quickstart-zh"></a>

## 直接上手

推荐使用 Python 3.12，安装时需要联网。文字查询用 CPU 即可。除角色包和 Python 依赖外，首次查询可能还要下载约 1.5 GB 的文本编码器。截图检查需要额外的视觉模型。

### Windows 安装包

1. 打开 [V6.4.0 发行页](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0)。想用上图的 27 岁 B1，可选 **Windows-OneClick-B1_27yr_V6.4**（约 1.43 GB）。想自己选角色，可下载 **Windows-OneClick-Lite**（约 1.2 MB）。
2. 解压到固定目录，运行 `一键部署_Windows.bat`，按提示选择客户端。使用 Lite 时，还需运行 `按需下载其他16角色包.bat` 安装角色。
3. 运行 `启动本地控制台.bat`，开启忆海并选择角色。重启客户端后[试做一个场景](#try-a-scene-zh)。[Windows 部署说明](packaging/windows/部署使用说明_README.md)

### 从源码安装

先安装 Git，再按系统选择一组命令。默认下载较小的 `B1_V6.2` 角色包（约 78 MiB）。测试会查询雨夜街角的配色和路灯材质，无需接入大语言模型。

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

看到 `Using character=B1_V6.2`、`active=True` 且两个工具均返回 `OK`，说明本机查询已跑通。编程助手需要另外接入。

<a id="v64-工作架构"></a>

### 切换到实机对照使用的配置

查询测试在独立会话中运行，默认强度为 60%。在仓库目录运行以下命令，安装并测试大角色包，再启动控制台。Windows 如未激活虚拟环境，请将下文的 `python` 替换为 `.\.venv\Scripts\python.exe`。

```bash
python -m v6.install_bundle --character B1_27yr
python -m v6.quickstart_probe --character B1_27yr_V6.4 --strength 80
python -m v6.companion_server --port 17890
```

打开[本机控制台](http://127.0.0.1:17890)，开启忆海并选择 **B1_27yr_V6.4 · Pro · 80%**。单次查询不会保存这些设置。控制台仅供本机使用，请勿暴露到公网。[浏览其他角色](docs/CHARACTERS.md)

<a id="mcp-zh"></a>
<a id="plugins-zh"></a>

## 接入编程助手

[Cursor](plugins/cursor-visualocean/) · [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<details>
<summary>从源码安装后，如何手动配置 MCP</summary>

如果客户端使用 `mcpServers`，将下面的服务条目合并到已有配置，所有示例路径都换成本机绝对路径。Windows 的 `command` 应指向虚拟环境中的 `.venv/Scripts/python.exe`。保存后重启客户端。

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

<a id="try-a-scene-zh"></a>

### 试做一个场景

> 用 Three.js 做一条雨夜街道。先用 `vo_v6_list_characters` 确认当前角色，再用 `vo_v6_conceive` 查询配色和光照，用 `vo_v6_recall_entity` 查询路灯材质。完成后告诉我哪些建议写进了代码。

如果助手能渲染场景，还可以让它用 `vo_v6_reflect` 检查截图。请将截图放在允许访问的目录，并排除敏感信息。工具返回的内容可能发往编程助手的服务商。[安全与隐私](SECURITY.md)

<a id="training-zh"></a>

## 训练范围

公开版提供已经构建好的角色包和运行时。训练流程仍在私有研发中，公开仓库不提供训练命令、具体参数、数据配比、实验记录和可复现教程。

## 许可

本项目采用自定义的 [NO Claude, NO Anthropic 许可](LICENSE)，允许符合条件的用户商用、修改和分发。分发时须保留完整条款和声明。Anthropic、关联方及其员工不获授权。第 4 条对开发者使用 Claude Code 提供即时协助规定了有限例外，须确保受许可材料不被留存、训练、评测或另作他用。[第三方条款](THIRD_PARTY_NOTICES.md) 单独适用。

程序和角色包分别附有许可文件。已发布的 `B1_20yr_V6.2` 与 `B1_27yr_V6.4` 两个角色压缩包内均附 Apache 2.0 许可。请分别保留各组件随附的许可和声明。
