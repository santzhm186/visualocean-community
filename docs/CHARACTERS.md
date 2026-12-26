# Initial 16 Character Bundles · 全部 16 个初始角色包对照

[English](#english) · [简体中文](#简体中文) · [B1 · 20](B1_20yr.md) · [B1 · 27](B1_27yr.md)

## English

Choose one of the 16 original V6.2 bundles to explore a scene. For the V6.4 FPS examples, use **[B1 at 27](B1_27yr.md)**. The 16 initial bundles and two later versions of B1 can coexist. A character supplies visual suggestions to a host, which renders the scene.

### Quick Install

Run from the project root after [setting up the dependencies](../README.md). The installer accepts short names and verifies the official archive against a pinned SHA-256 digest. Use the full ID for the query.

```bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
```

For a comparison, install B5 and substitute `B5_V6.2` in the query. Keep the prompt, entity and settings fixed. Check the palette and material suggestions against your scene. `active=True` confirms the query ran. A low-confidence object match needs review.

| B1 version | Installer name | Query ID | Use case |
|---|---|---|---|
| [Original](B1.md) | `B1` | `B1_V6.2` | Default installation, outdoor scenes |
| [Age 20](B1_20yr.md) | `B1_20yr` | `B1_20yr_V6.2` | Campus, sport, cinema and games |
| [Age 27](B1_27yr.md) | `B1_27yr` | `B1_27yr_V6.4` | Native V6.4 creator engine |

### 16 Character Overview & Memory Baseline

The initial profiles share an early foundation and differ in later visual experience. Each card has an example query. The final column suggests a second character to test on the same scene.

| ID | Character | Scene to try | Compare |
|---|---|---|---|
| [B1](B1.md) | Mountain Wind & Horizon | Open ridges and cloud banks | [G2](G2.md) |
| [B2](B2.md) | Campfire | Forest camps and lantern light | [B8](B8.md) |
| [B3](B3.md) | Clockwork | Repair benches and metal parts | [B6](B6.md) |
| [B4](B4.md) | Street Motion | Street courts and underpasses | [G8](G8.md) |
| [B5](B5.md) | Old Courtyards | Historic timber and worn stone | [G6](G6.md) |
| [B6](B6.md) | Star Machines | Space hardware and industrial structures | [B3](B3.md) |
| [B7](B7.md) | Sword Tales | Mythic landscapes and ruins | [B5](B5.md) |
| [B8](B8.md) | Midnight Sky | Night skies and observatories | [B2](B2.md) |
| [G1](G1.md) | Greenhouse | Greenhouses and botanical close-ups | [G6](G6.md) |
| [G2](G2.md) | Coast Road | Coast roads and lighthouses | [B1](B1.md) |
| [G3](G3.md) | Market Days | Market stalls and handmade ceramics | [G4](G4.md) |
| [G4](G4.md) | Modern Gallery | Galleries and folded forms | [G5](G5.md) |
| [G5](G5.md) | Picture Books | Picture books and paper collage | [B7](B7.md) |
| [G6](G6.md) | Rain Garden | Wet roof tiles and garden ponds | [B5](B5.md) |
| [G7](G7.md) | Stage Lights | Stage curtains and spotlights | [G8](G8.md) |
| [G8](G8.md) | Dusk Cinema | Neon reflections and evening streets | [B4](B4.md) |

<a id="training-image-medium-mix-comparison-aggregate-provenance"></a>
<a id="aggregate-source-group-distribution"></a>

### Profile scope

The profiles provide prebuilt visual suggestions for different scene themes. Their high-level development includes authorized input review, visual feature extraction, memory organization, scene-query checks and runtime packaging. Detailed data composition, training parameters and experiment records remain private.

Review the license in each archive alongside the [repository terms](../LICENSE).## 简体中文

初次体验可从下表选一个与场景接近的角色。想试用首页 FPS 对照中的角色，请安装 **[27 岁山野逐风](B1_27yr.md)**。16 个初始角色和两个成年版 B1 可以共存。角色包提供预构建的视觉建议，画面由接入的应用或游戏引擎完成。

### 快速安装

按[项目说明](../README.md)准备好依赖后，在项目根目录执行以下命令。安装器支持简写并自动核对官方压缩包的 SHA-256。查询时请使用完整编号。

```bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
```

想比较同一座庭院，可再安装 B5，只将查询命令里的角色换成 `B5_V6.2`。保持提示词、查询物体和设置一致，比较配色与材质建议。`active=True` 表示查询已运行。若看到 `confident=False`，请结合场景复核匹配结果。

| 山野逐风版本 | 安装简写 | 查询编号 | 建议尝试 |
|---|---|---|---|
| [初始版](B1.md) | `B1` | `B1_V6.2` | 默认安装，户外远景 |
| [20 岁版](B1_20yr.md) | `B1_20yr` | `B1_20yr_V6.2` | 校园、运动、影视与游戏 |
| [27 岁版](B1_27yr.md) | `B1_27yr` | `B1_27yr_V6.4` | V6.4 原生创作者引擎 |

### 16 个初始角色包一览与记忆海基线

初始角色共享早期视觉经验，之后接触的题材各有侧重。点开角色编号可查看示例命令。最后一列给出适合用同一提示词对照的角色。

| 编号 | 角色 | 推荐场景 | 对照角色 |
|---|---|---|---|
| [B1](B1.md) | 山野逐风 | 山脊、云层与开阔地平线 | [G2](G2.md) |
| [B2](B2.md) | 营火探险 | 林间营地、提灯与野外装备 | [B8](B8.md) |
| [B3](B3.md) | 拆装机械 | 修理台、齿轮与金属工具 | [B6](B6.md) |
| [B4](B4.md) | 街头穿行 | 街头球场、滑板与桥下空间 | [G8](G8.md) |
| [B5](B5.md) | 古建寻幽 | 古建木构、石阶与博物陈设 | [G6](G6.md) |
| [B6](B6.md) | 星海机甲 | 航天设备、工业构架与机库 | [B3](B3.md) |
| [B7](B7.md) | 剑影奇谭 | 神话地貌、遗迹与冒险地图 | [B5](B5.md) |
| [B8](B8.md) | 午夜观测 | 星空、望远镜与夜间书桌 | [B2](B2.md) |
| [G1](G1.md) | 晴日花房 | 温室、透光叶片与植物标本 | [G6](G6.md) |
| [G2](G2.md) | 海风旅途 | 海岸公路、灯塔与渡船 | [B1](B1.md) |
| [G3](G3.md) | 烟火市集 | 早市、烘焙与手作陶器 | [G4](G4.md) |
| [G4](G4.md) | 摩登画廊 | 画廊、折纸与玻璃橱窗 | [G5](G5.md) |
| [G5](G5.md) | 童话绘本 | 绘本、民间故事与纸上拼贴 | [B7](B7.md) |
| [G6](G6.md) | 青瓦园林 | 雨后青瓦、屋檐与荷塘 | [B5](B5.md) |
| [G7](G7.md) | 星梦剧场 | 剧场、幕布与聚光灯 | [G8](G8.md) |
| [G8](G8.md) | 暮夜影院 | 暮色街景、霓虹与玻璃倒影 | [B4](B4.md) |

### 角色包范围

角色包提供不同场景主题的预构建视觉建议。大致形成过程包括授权素材检查、视觉特征提取、记忆组织、场景查询验证和运行时打包。具体数据组成、训练参数和实验记录仍在私有研发中。

不同版本请核对各自包内的许可文件。仓库代码适用[项目许可](../LICENSE)。上游素材、平台内容和另行下载的模型各有适用条款。
