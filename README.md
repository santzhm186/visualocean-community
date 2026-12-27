<a id="zh"></a>

# 忆海 VisualOcean

**面向编程助手的视觉审美记忆服务。**

忆海通过 MCP 接入编程助手，在写代码前提供配色、材质、对象关系、空间布局和构图方面的视觉指导。它运行在本机，代码仍由你的编程助手编写。

[English](README.en.md) · [源码部署](#quickstart-zh) · [MCP 接入](#mcp-zh) · [视觉配置目录](docs/CHARACTERS.md) · [许可](LICENSE)

## 当前状态与部署建议

当前公开版本只是技术验证版，用于验证“把审美记忆作为外部视觉先验提供给模型”这一方向。现有结果会受到模型、任务、视觉配置和部署方式影响，不能视为普遍性能结论，也不构成生产环境承诺。

发行页中的 Windows 一键包保留作兼容和演示用途，不作为推荐安装路径。对项目感兴趣的开发者，建议从源码自行部署，并自行处理 Python 依赖、模型下载、系统兼容和客户端接入。

## 核心原理

这是当前项目的工作假设。忆海不直接给模型附加一张固定参考图，而是把经过筛选的构图关系、色彩层次、材质倾向、空间秩序和对象关系沉淀为可调用的审美记忆。模型在任务中召回这些关系，获得的是“应当形成怎样的视觉关系”的结构化指导，而不是某一张具体图片的复制目标。

生成网页、界面或其他视觉内容时，模型可以把这类非具体图像参考作为施工标准，减少反复决定视觉方向所需的搜索、描述和决策开销，把更多上下文用于功能、布局、交互和代码实现。当前技术验证表明，这种分工有机会提升视觉一致性，并减少视觉设计与功能实现之间的冲突。结果仍取决于具体模型、任务、审美配置和部署方式，尚无系统性基准证明它具有普遍提升效果。

## 能力范围

- 查询颜色、材质、对象关系、空间布局和构图建议
- 在代码生成前提供可供模型调用的视觉约束
- 在主机授权目录后，对生成结果进行截图检查
- 通过 MCP 连接 Cursor、Antigravity、DeepSeek Harness、Pi 等客户端

忆海提供视觉运行时、MCP 工具、客户端插件和预先构建的视觉配置。公开仓库不包含私有训练资料。

## 视觉配置的大致形成流程

公开说明只保留高层步骤，便于理解产品边界。

1. 检查素材授权和输入范围
2. 提取视觉特征
3. 组织审美关系与可调用记忆
4. 进行场景查询和运行检查
5. 封装为可部署的视觉配置

具体数据组成、训练参数、内部模块、实验记录和可复现引导仍在私有研发中。

<a id="quickstart-zh"></a>

## 源码部署

推荐使用 Python 3.12。文字查询可以使用 CPU。首次查询除视觉配置和 Python 依赖外，可能还需要下载约 1.5 GB 的文本编码模型。截图检查需要额外的视觉模型。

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

B1_V6.2 是一个示例视觉配置 ID。命令中的 **--character** 是历史兼容参数名，文档将其称为视觉配置。看到查询成功返回即可继续接入客户端，编程助手需要单独配置 MCP。

### 启动本地 MCP 服务

在客户端配置中使用虚拟环境里的 Python，并将路径替换为本机的绝对路径。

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

Windows 下将 **command** 换成 **.venv\Scripts\python.exe** 的绝对路径。启动后重启客户端。

<a id="mcp-zh"></a>

## 连接客户端

[Cursor](plugins/cursor-visualocean/) · [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)

<a id="try-a-scene-zh"></a>

## 使用示例

> 用 Three.js 做一条雨夜街道。先查询当前视觉配置，再查询配色、光照和路灯材质。完成后说明哪些建议写进了代码。

如果客户端能够渲染场景，可以继续请求截图检查。请只使用经过授权的目录，并避免把敏感信息放入截图。工具返回的数据可能会发送给你使用的模型服务商，详见[安全与隐私](SECURITY.md)。

## 限制与研发范围

当前版本验证的是视觉记忆服务、MCP 调用和本地运行链路。它不保证所有模型、项目类型和平台都能获得同样效果，也不替代设计师、程序员或项目测试。

公开版本不提供训练命令、具体参数、数据配比、实验记录和可复现教程。对技术方向感兴趣可以自行部署和测试，使用者需要自行承担依赖安装、模型下载、资源授权和兼容性排查。

## 许可

本项目采用自定义的 [NO Claude, NO Anthropic 许可](LICENSE)。符合条件的用户可以商用、修改和分发，但分发时必须保留完整条款和声明。[第三方条款](THIRD_PARTY_NOTICES.md) 单独适用。

视觉配置压缩包可能附带独立许可文件。使用或再分发时，请同时保留仓库许可、配置包许可和第三方组件声明。
