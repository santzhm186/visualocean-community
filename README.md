<div align="center">

<img src="plugins/antigravity-visualocean/assets/logo.svg" width="68" alt="忆海" />

# 忆海 · VisualOcean

**给写代码的 AI 一份视觉记忆。**<br>
做网页、画插画、搭 3D 场景时，AI 可以向忆海查询配色、布光和物体摆放的建议。<br>
你可以用自己的图片培养一份记忆，也可以安装[16 个 10 岁初始角色包](docs/CHARACTERS.md)或 [B1 的 20 岁成长版](docs/B1_20yr.md)。[下载 v6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1)

Visual memory for AI coding agents. **[Read in English](README.en.md)**

[看一只鹈鹕的两种画法](#pelican) · [DSH 0.3 黑胶实测](examples/dsh_vinyl_ab/EXPERIMENT_REPORT.md) · [在线对照](https://hncszqt.art/#compare) · [参加盲测](https://hncszqt.art/#blind) · [B 站视频](https://www.bilibili.com/video/BV1DZCCzeEhq/) · [YouTube](https://www.youtube.com/watch?v=4DX3KUbpEUU) · [直接上手](#quickstart)

</div>

## 为什么做忆海？

起初，我只想让小模型写出来的网页好看一点。

功能都能用，按钮能点，动画也能动。可把几个网页放在一起，总觉得像是从同一套模板里出来的。为了让它换个样子，我得先挑参考图，想好风格，再一遍遍告诉它颜色怎么配、光从哪里打。

后来我发现，做这些审美选择的一直是我。

我想试试另一种办法。**如果我只决定它看过什么，不告诉它什么叫好看，等它遇到一道新题，它会怎么选？**

于是我给同一个程序安排了[十六种不同的童年](https://hncszqt.art/#characters)。有的常看山脊、云层和旷野，有的看钟表和机械零件，有的看老电影和舞台灯光。然后，让它们做同一道题。

后来，我让其中的 B1「山野逐风」继续长大。从 [10 岁](docs/B1.md)到 [20 岁](docs/B1_20yr.md)，它的记忆里多了校园、羽毛球馆、电影和游戏。

**B1 正在进行 20→27 岁的 V6.4 记忆库重训。** 训练在 Google Colab 复用已提取的图像与文本特征，覆盖七个模拟年（2,555 天）和 **100 万次以上累计视觉与文本印象**。27 岁版仍在开发，当前下载入口对应已发布的 `v6.2.3.1`。

我希望它通过接触当代游戏美术、平面设计和影视作品，逐渐拥有一名[成熟青年设计师](ROADMAP.md#b1-27-zh)的眼光。同一家雨夜便利店，放进游戏关卡、印上海报、拍进电影，它会把画面里最亮的地方留给谁？

## V6.4 工作架构

1. **七眼独立入库**。复用 V6.3 大场景记忆，把物体特征按语义、主体形态、色光、材质、空间、构图和纹理分别组织。每个维度按特征差异形成层级分支。
2. **四层沉淀与时空叠加**。真实观测经重复与时间验证，从 L0 活跃印象逐步沉淀至 L3 基岩。跨维度共现和同图 3D 拓扑记录同一主体的不同特征及物体之间的空间关系。
3. **A/B 双螺旋**。A 系统保存真实观测与空间关系，B 系统用 Transformer 做跨维联想、补全与场景推演。梦境生成的分支从 L1 进入，经真实观测验证后最高升至 L2。
4. **任务召回**。创作代理可沿跨维关系取回同一主体的形态、配色、材质和空间线索，用于规划画面。

## 它怎么记，又怎么用？

假设你让 AI 用代码搭一家雨夜街角的便利店。你没说店里该有多亮，雨棚是什么材质，路灯应该放在哪儿。可写到这几行代码时，AI 总得做个选择。

这些决定从哪里来？忆海把过去看过的画面，变成写代码时可以查询的经验。

1. **看图时，把画面拆开。** 一张雨夜照片里，招牌可能很亮，路面却很暗。把整张图平均一下，这两件事就混在一起了。忆海会分别记录整幅画的明暗、构图，画面里有哪些物体、它们的颜色和材质，以及彼此的位置。
2. **看得多了，留下反复出现的规律。** 比如树有时在长椅左边，有时在右边。忆海可以记住几种常见摆法。只记一个平均位置，反倒可能把树种到长椅中间。
3. **写代码时，按需回想。** AI 可以先问整条街用什么色调，再单独问路灯表面有多粗糙、树和长椅怎么摆。忆海返回色号、材质参数和几个候选位置。AI 选择用哪些，写出 SVG、Canvas 或 Three.js 代码。画面渲染出来后，还能把截图交给忆海，再比较一次。

把这些经验和一个学会利用它们的小模型装进同一个文件夹，就得到了一份**角色包**。忆海在你的电脑上读取这个包。你可以把同一份记忆交给不同的编程模型，也可以固定模型，只换它能查到的记忆。原来的图库不用跟着走，编程模型本身也不用重新训练。

**平时使用不会改写记忆。** 如果想让它多看一批图片，可以主动“喂养”一次，得到一个新包，原包仍然保留。

<details>
<summary>想再深入一点？看 B1 的“童年”“睡眠”和“做梦”在代码里分别是什么</summary>

**童年。** B1「山野逐风」按 120 个模拟月接触了 41,830 张图。前 36 个月的早期经历会单独封存。后来的经历可以补充新内容，较少被唤起的记忆会逐渐减弱。实拍、影视和虚拟场景的来源会分别标记。

**睡眠。** 训练时，程序会遮住一部分视觉信息，让一个小型 Transformer 根据其他信息尝试补全。这样，输入只有文字时，它也能结合积累的统计规律，对构图、色彩和空间给出建议。

**做梦。** 训练过程中，程序会尝试把预测出来的新组合写回记忆。它们带有单独的来源标记，只能进入较浅的记忆层，不能冒充早期亲眼见过的场景。

最终，B1 保留了 **2,383 个物体原型和 24,000 组空间关系**。

[架构说明](V6_ARCHITECTURE_BLUEPRINT.md) · [B1 的素材来源和统计](docs/B1.md) · [训练代码](v6/train_b1pro_family.py) · [空间关系代码](v6/spatial_field.py)

</details>

## 它真的改变了画面吗？

<a id="pelican"></a>
### 同一个模型，同一句话

> 做鹈鹕骑车纯 SVG 动画，带车速调节、天气切换与暂停按钮。

这次用的是本地 Qwen4-35B-A3B，右图接入了当时的研发版 B1pro。提示词里没写季节、色调，也没说远处该画什么。

| 关闭忆海 | 接入忆海 |
|:---:|:---:|
| [![蓝天、绿坡和红色自行车](docs/assets/pelican-off.png)](https://hncszqt.art/#compare/qwen4_35b-t2_pelican_bike) | [![灰绿色远山和近丘，鹈鹕骑车经过](docs/assets/pelican-on.png)](https://hncszqt.art/#compare/qwen4_35b-t2_pelican_bike) |

看右图的两层山。远山用了 `#b4b49c`，近丘用了 `#9c9c84`。回头查这次的工具记录，**忆海给的五个色号，全都能在右图的 SVG 代码里找到。** 左图的代码里没有这五个色号。

![依次为路沿、云、车轮描边、远山和近丘所用的五个建议色](docs/assets/pelican-palette.svg)

[操作两份原作，查看这次返回的色板](https://hncszqt.art/#compare/qwen4_35b-t2_pelican_bike) · [打开右图的 SVG 动画](https://hncszqt.art/media/live/qwen4_35b-t2_pelican_bike-on.html)

### 如果只给它多看 40 张图呢？

另一次，我把 B1pro 复制了两份。一份多看了 40 张便利店实拍和杂志图片，另一份多看了 40 张来自影视、游戏和想象场景的图片。然后让两个模型分别搭建雨夜便利店。

下图每一行用同一个模型，三列依次是原版、看过实拍与杂志图的副本、看过影视与虚拟场景的副本。试着只看第二行的地面。中间那家店门口有一大片亮白的倒影，右边那家店门口几乎全暗了。

[![两种模型使用三份记忆搭建的六个雨夜便利店场景](docs/assets/hero_konbini_3way.jpg)](https://hncszqt.art/#archive/0803)

[查看六个场景](https://hncszqt.art/#archive/0803) · [查看更早的便利店实验](https://hncszqt.art/#archive/0707) · [更多开关对照](docs/assets/hero_ab_comparison.jpg)

### 哪些结论还不能下？

我能查到一个色号是怎么从记忆进入代码的。**换了记忆，画面会不会更好看？** 这个问题还得交给看画的人。接入忆海后，AI 还多了工具和系统指令，每次生成也会有波动。如果给它同样长的一段固定配色和布光说明，能不能得到相同效果？这还需要单独验证。

忆海也会认错东西。用发布版 B1 查询路灯（`streetlamp`），它找到了路灯。问它帐篷（`tent`），它却找来一个包（`bag`），还标成了高置信度。所以，即使看到 `confident_match=true`，也要先核对它找到了什么。

[自己盲选一次](https://hncszqt.art/#blind) · [翻看完整实验目录](https://hncszqt.art/#archive) · [看一次三组画面完全相同的早期实验](https://hncszqt.art/#archive/0105) · [DSH 0.3 黑胶实测与思维链报告](examples/dsh_vinyl_ab/EXPERIMENT_REPORT.md)（[YouTube](https://youtu.be/CEoGK7zgvKk)）

<a id="quickstart"></a>
## 我怎么用？

**想先看看差别**，打开[在线对照](https://hncszqt.art/#compare)，选一个题目，再切换模型。无需安装。

**想在自己的电脑上用**，可以从 [17 个官方角色包](docs/CHARACTERS.md)中挑一个。它们都采用无 `pickle` 的纯数据格式，用 CPU 就能查询，无需自己训练。

- **Windows 一键部署**可从 [v6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1) 下载 `VisualOcean-6.2.3.1-Windows-OneClick.zip`，内置 **20 岁的 B1**（`B1_20yr_V6.2`）和 DeepSeek Harness 原生插件。
- **从源码安装**时，下面的命令默认安装 **10 岁的 B1**「山野逐风」。要体验 20 岁版，请在 `v6.install_bundle` 和 `v6.quickstart_probe` 两条命令末尾都加上 `--character B1_20yr_V6.2`。

| 你想做什么 | 需要准备什么 |
|---|---|
| 用文字查询配色、材质和位置 | 10 岁初始包每个约 **78–80 MiB**，20 岁成长包约 **98.5 MiB**。首次查询会按需下载约 **1.5 GB** 的 SigLIP2 编码器，另需 PyTorch 等依赖 |
| 检查生成的截图 | 还会用到 DINOv2 和 Depth Anything V2 |
| 用自己的图训练或喂养 | 另装图像解析依赖和模型，建议使用 GPU |

### 1. 跑通第一次查询

推荐 Python 3.12。先按你的系统选一组命令。它会查询一次雨夜便利店的配色，再单独问一次路灯的材质。这个测试不用接入大语言模型。

**Windows PowerShell**

```powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

**macOS / Linux**

```bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

看到 `active=True`、色板和路灯候选就说明查询跑通了。下面是 10 岁 B1 的一次实际返回节选。

```text
Palette hexes : ['#242424', '#24240c', '#3c2424', '#0c0c0c', '#3c3c24']
label=streetlight (L3) | sim=0.178 | confident=True
palette=['#3c3c3c', '#24243c', '#243c3c']
rough=0.519 metal=0.571 emis=0.177
```

最后一行给出了粗糙度、金属度和自发光的估计值。举个例子，代理可以用前两个数给 Three.js 里的灯杆设置材质，再根据渲染效果调整。

```js
const poleMaterial = new THREE.MeshStandardMaterial({
  color: 0x3c3c3c,
  roughness: 0.519,
  metalness: 0.571
});
```

下面的 `python` 都指虚拟环境中的解释器。Windows 未激活环境时，请用 `.\.venv\Scripts\python.exe`。

<details>
<summary>手动下载、离线使用和旧版本升级</summary>

- 查看全部官方角色包：`python -m v6.install_bundle --list`；安装指定角色：`python -m v6.install_bundle --character B1_20yr`（或 `B2`、`G6_V6.2`）；一键安装全部官方角色包：`python -m v6.install_bundle --all`。详见 [角色包对照](docs/CHARACTERS.md)。
- 自动下载失败时，可从 [v6.2.2](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)（`B1_V6.2.zip`）、[v6.2.3](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3)（`B2_V6.2.zip`–`G8_V6.2.zip`）或 [v6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1)（`B1_20yr_V6.2.zip`）手动下载压缩包并保持原样，运行 `python -m v6.install_bundle --character B1_20yr --archive B1_20yr_V6.2.zip`（或 `--all --archive-dir <目录>`）。安装器在解压前严格核对源码锚定的 SHA-256，且不会覆盖已有目录。
- 源码版默认读取 `characters_v6/`。如果用 `python -m pip install .` 安装到环境中，在源码目录外运行时默认读取 `~/.visualocean/characters_v6`。可用 `VISUALOCEAN_CHARS_V6_DIR` 指向同一个角色包父目录。
- 模型缓存完成后，设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1` 即可离线进行文本查询。用 `HF_HUB_CACHE` 指定已有缓存。截图反思和训练需要单独缓存相关模型。
- v6.2.2 的角色包使用 `safetensors` 和压缩 JSON。v6.2.1 的同名 ZIP 不兼容。官方 B1 可以保留旧包后另选目录重装。只有对自己信任的旧自训包，才使用 `python -m v6.convert_bundle OLD_DIR --out-dir NEW_DIR --allow-legacy-pickle`。[安全说明](SECURITY.md)

</details>

<a id="mcp"></a>
### 2. 接入编程代理

忆海通过 MCP 给代理提供工具。把下面的配置放进客户端的 MCP 配置文件，例如 Cursor 的 `.cursor/mcp.json` 或 Claude Code 的 `.mcp.json`。替换两处绝对路径。Windows 的 `command` 可写成 `C:/src/visualocean-community/.venv/Scripts/python.exe`。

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

重新加载客户端，试着把下面这段话发给代理。

> 用 Three.js 做一条雨夜街道。先用 `vo_v6_list_characters` 确认 B1 可用，再用 `vo_v6_conceive` 查询色板和光照，用 `vo_v6_recall_entity` 查询 streetlamp。生成后告诉我哪些数值写进了代码，哪些没采用，为什么。

<a id="plugins"></a>
也可以使用原生插件 [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/) · [Pi](plugins/pi-visualocean/)。

运行 `python -m v6.companion_server --port 17890`，打开[本机控制台](http://127.0.0.1:17890)，可以切换角色、调节建议强度和 HDR。要做严格的关闭对照，请在对照组禁用忆海工具和相关指令。

<details>
<summary>按创作步骤查看全部九个工具</summary>

| 创作步骤 | 工具 | 可以问什么 |
|---|---|---|
| 准备 | `vo_v6_list_characters` | 装了哪些角色，当前选了谁？ |
| 控制 | `vo_v6_open_console`、`vo_v6_app_control` | 打开面板，在面板内调整设置 |
| 构思 | `vo_v6_conceive` | 这幅画面用什么色调、光比和镜头？ |
| 材质 | `vo_v6_recall_entity` | 这件物体可能是什么颜色，表面有多粗糙？ |
| 空间 | `vo_v6_spatial_prior` | 相对长椅，树可能出现在哪几个位置？ |
| 分层 | `vo_v6_layer_step_recall` | 已经画了这些内容，下一层可以补什么？ |
| 装配 | `vo_v6_assemble` | 如何把约定好接口的 JS 模块组装成 HTML？ |
| 检查 | `vo_v6_reflect` | 截图的构图、颜色、材质、空间和信息密度与角色预期差多远？ |

使用装配器时，构思调用需设置 `compact=false` 以获取 `interface_schema`。镜头建议是水平视场角，Three.js 使用垂直视场角，换算公式见[架构说明](V6_ARCHITECTURE_BLUEPRINT.md#camera-field-of-view)。读取截图或输出 HTML 时，请使用允许的目录，详见[文件访问说明](SECURITY.md)。

</details>

<a id="training"></a>
### 3. 想用自己的图片培养角色？

可以做一个小实验。先让 B1 回答一道题，再给它的副本看一组你拍的夜市照片。用相同的问题查询新包，比较它给出的主色、光照和物体建议。这样能在代理开始写代码前，直接看到记忆发生了什么变化。

在已激活的虚拟环境中安装额外依赖。请使用有权处理的图片，每次选择新的输出名称。

```bash
python -m pip install -r requirements-ingest.txt

# 给 B1 的副本增加一组实拍照片
python -m v6.train_cli feed --base-bundle B1_V6.2 --images-dir ./my_photos --medium lived_reality --out-name B1_custom --parse-batch-size 1 --passes 2 --steps 80
python -m v6.quickstart_probe --character B1_custom --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

如果想从自己的图库开始，安装同一份训练依赖后，直接运行下面这条命令。

```bash
python -m v6.train_cli train --images-dir ./my_corpus --out-name MyChar --cold-ratio 0.25 --parse-batch-size 1 --steps 200
```

实拍照片使用 `lived_reality`，合成场景使用 `game_virtual`。只有标记为实拍的图片可以进入早期封存层。自训命令使用简化流程，和 B1 的 120 个月训练安排有所不同。[用程序生成的小样本试跑](CONTRIBUTING.md#optional-ingestion-smoke-test)

---

欢迎在 [Discussions](https://github.com/santzhm186/visualocean-community/discussions) 分享自己的题目和前后对照图。尤其想知道，**哪一条建议你最后没有用？**

[角色包对照](docs/CHARACTERS.md) · [路线图](ROADMAP.md#简体中文) · [架构](V6_ARCHITECTURE_BLUEPRINT.md) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

**[NO Claude, NO Anthropic](LICENSE)** 为项目自定义许可，允许普通开发者商用、修改和分发。修改版及衍生作品须保留完整条款。Anthropic、关联方及其员工不获授权，禁止向 Claude、ClaudeBot 等提供受许可材料用于抓取、训练、蒸馏或评测。开发者可用 Claude Code 编写自己的业务代码。涉及受许可材料时，仅允许必要的即时推理，且须确保服务方不留存、不训练、不评测、不另作他用。第三方材料和此前已授予的权利不受影响。

除另行标明的组件外，项目代码、官方 16 个初始角色包和对比图按 [NO Claude, NO Anthropic](LICENSE) 分发。原始素材和另行下载的模型各有自己的使用条款。
