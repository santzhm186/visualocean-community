# Visual configuration catalog

[English](#english) · [简体中文](#简体中文)

## English

The repository includes several prebuilt visual configurations for exploratory use. Each configuration stores callable visual guidance for a group of scene themes. The host application or game engine still renders the scene.

The labels and file names below are retained for command-line compatibility. Public prose uses **visual configuration** instead of the internal term **character**.

### Source deployment example

Run these commands from the project root after [setting up the dependencies](../README.md#quickstart-zh).

~~~bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
~~~

The identifier passed to **--character** is the visual configuration ID. A successful query confirms that the local runtime can answer a request. It does not measure the quality of a generated scene.

### Available configurations

| ID | Public description | Example scene | Comparison |
|---|---|---|---|
| [B1](B1.md) | Mountain wind and horizon | Open ridges and cloud banks | [G2](G2.md) |
| [B2](B2.md) | Campfire and field equipment | Forest camps and lantern light | [B8](B8.md) |
| [B3](B3.md) | Workshop mechanics | Repair benches and metal parts | [B6](B6.md) |
| [B4](B4.md) | Street movement | Street courts and underpasses | [G8](G8.md) |
| [B5](B5.md) | Historic courtyards | Timber, stone, and museum displays | [G6](G6.md) |
| [B6](B6.md) | Space and industrial structures | Space hardware and hangars | [B3](B3.md) |
| [B7](B7.md) | Mythic landscapes | Ruins and adventure maps | [B5](B5.md) |
| [B8](B8.md) | Night observation | Night skies and observatories | [B2](B2.md) |
| [G1](G1.md) | Greenhouse studies | Greenhouses and botanical details | [G6](G6.md) |
| [G2](G2.md) | Coast roads | Lighthouses and ferry landings | [B1](B1.md) |
| [G3](G3.md) | Market scenes | Stalls and handmade ceramics | [G4](G4.md) |
| [G4](G4.md) | Modern gallery forms | Galleries and folded materials | [G5](G5.md) |
| [G5](G5.md) | Picture-book forms | Paper collage and story scenes | [B7](B7.md) |
| [G6](G6.md) | Rain gardens | Wet roof tiles and garden ponds | [B5](B5.md) |
| [G7](G7.md) | Stage lighting | Curtains and spotlights | [G8](G8.md) |
| [G8](G8.md) | Evening cinema | Neon reflections and evening streets | [B4](B4.md) |

### Additional versions

The repository also contains two maintained variants of the B1 configuration.

| Public description | Package name | Query ID | Intended use |
|---|---|---|---|
| Compact visual configuration | B1_20yr | B1_20yr_V6.2 | Smaller download for palette, material, and placement queries |
| Extended visual configuration | B1_27yr | B1_27yr_V6.4 | Broader scene and object planning checks |

These labels describe released package variants. They do not indicate a general ranking or a proven quality difference.

### Scope and limitations

The configurations are technical-validation artifacts. Their high-level preparation includes authorization review, visual feature extraction, organization of aesthetic relationships, scene-query checks, and runtime packaging. Detailed data composition, training parameters, and experiment records remain private.

Suggestions can vary with the scene, model, host application, and deployment configuration. Review the license in each downloaded archive together with the [repository license](../LICENSE).

## 简体中文

仓库中包含多个用于技术验证的预构建视觉配置。每个配置为一组场景主题提供可调用的视觉指导，最终画面仍由接入的应用或游戏引擎完成。

为保持命令行兼容，部分标签和文件名仍保留旧命名。公开说明统一使用“视觉配置”，不再使用研发阶段的“角色”称呼。

### 源码部署示例

完成[依赖安装](../README.md#quickstart-zh)后，在项目根目录执行：

~~~bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
~~~

**--character** 后的值是视觉配置 ID。查询成功只能说明本地运行时能够返回结果，不能代表生成画面的质量。

### 可用配置

| ID | 对外描述 | 示例场景 | 可对照 |
|---|---|---|---|
| [B1](B1.md) | 山野与地平线 | 山脊、云层和开阔地 | [G2](G2.md) |
| [B2](B2.md) | 营火与野外装备 | 林间营地和提灯 | [B8](B8.md) |
| [B3](B3.md) | 工坊机械 | 修理台、齿轮和金属工具 | [B6](B6.md) |
| [B4](B4.md) | 街头穿行 | 球场、滑板和桥下空间 | [G8](G8.md) |
| [B5](B5.md) | 古建庭院 | 木构、石阶和博物陈设 | [G6](G6.md) |
| [B6](B6.md) | 航天与工业结构 | 航天设备和机库 | [B3](B3.md) |
| [B7](B7.md) | 神话地貌 | 遗迹和冒险地图 | [B5](B5.md) |
| [B8](B8.md) | 夜间观测 | 星空和观测台 | [B2](B2.md) |
| [G1](G1.md) | 温室植物 | 温室和植物细节 | [G6](G6.md) |
| [G2](G2.md) | 海岸公路 | 灯塔和渡船码头 | [B1](B1.md) |
| [G3](G3.md) | 市集场景 | 摊位和手作陶器 | [G4](G4.md) |
| [G4](G4.md) | 现代画廊 | 画廊和折叠材质 | [G5](G5.md) |
| [G5](G5.md) | 绘本形式 | 纸上拼贴和故事场景 | [B7](B7.md) |
| [G6](G6.md) | 雨后园林 | 青瓦和庭院水面 | [B5](B5.md) |
| [G7](G7.md) | 舞台灯光 | 幕布和聚光灯 | [G8](G8.md) |
| [G8](G8.md) | 暮色影院 | 霓虹和街景倒影 | [B4](B4.md) |

### B1 的两个公开版本

仓库还保留 B1 的两个已发布配置版本。

| 对外描述 | 包名称 | 查询 ID | 适用范围 |
|---|---|---|---|
| 紧凑视觉配置 | B1_20yr | B1_20yr_V6.2 | 适合先测试配色、材质和位置关系 |
| 扩展视觉配置 | B1_27yr | B1_27yr_V6.4 | 适合进行更完整的场景和对象规划检查 |

这些名称只表示已发布的包版本，不表示普遍排名，也不代表已经证明存在稳定的质量差异。

### 范围与限制

这些配置属于技术验证产物。高层形成过程包括授权检查、视觉特征提取、审美关系组织、场景查询检查和运行时封装。具体数据组成、训练参数和实验记录仍在私有研发中。

实际建议会受到场景、模型、宿主应用和部署配置影响。使用时请同时查看下载包内的许可文件和[仓库许可](../LICENSE)。
