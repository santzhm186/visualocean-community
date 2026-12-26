# Initial 16 Character Bundles · 全部 16 个初始角色包对照

[English](#english) · [简体中文](#简体中文)

All 16 initial character bundles (`B1_V6.2`–`B8_V6.2`, `G1_V6.2`–`G8_V6.2`) ship in the
100% pickle-free `v6_safetensors_v1` pure-data format (`safetensors` + bounded `json.gz`),
with source-pinned SHA-256 verification in [v6/install_bundle.py](../v6/install_bundle.py).
Every bundle grows along a 120-simulated-month developmental tree (0–10 yr) sharing the
same physical cold-pool foundation (`ROOT_COLD`, months 1–36) before diverging across
branching visual experiences.

---

## English

### Quick Install

```bash
# List all 18 official character bundles and install status
python -m v6.install_bundle --list

# Install any character by shorthand or full ID
python -m v6.install_bundle --character B1_27yr
python -m v6.install_bundle --character B2
python -m v6.install_bundle --character G6_V6.2

# Install all 18 official bundles (16 initial + B1_20yr + B1_27yr; skips any already installed)
python -m v6.install_bundle --all
```

### 16 Character Overview & Memory Baseline

| ID | Name | Theme | Entities (L3 Sealed) | Spatial Pairs (Kept / Trained) | Median Luma | Warm/Cool | Mean Roughness | Zip Size | Release |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [`B1`](B1.md) | Mountain Wind | Clouds, ridgelines and open horizons | 2,383 (1,458) | 24,000 / 24,638 | 42.2 | +0.23 | 0.512 | 78.4 MiB | `v6.2.2` |
| [`B2`](B2.md) | Campfire | Camping, insects and forest life | 2,363 (1,458) | 24,000 / 24,720 | 42.6 | +0.23 | 0.512 | 78.8 MiB | `v6.2.3` |
| [`B3`](B3.md) | Clockwork | Bikes, watches and mechanical models | 2,400 (1,458) | 24,000 / 26,589 | 42.4 | +0.24 | 0.512 | 78.8 MiB | `v6.2.3` |
| [`B4`](B4.md) | Street Motion | Street courts, skating and underpasses | 2,347 (1,458) | 24,000 / 24,472 | 42.5 | +0.23 | 0.511 | 79.0 MiB | `v6.2.3` |
| [`B5`](B5.md) | Old Courtyards | Museums, architecture and antique catalogues | 2,378 (1,458) | 24,000 / 26,646 | 42.6 | +0.24 | 0.510 | 79.4 MiB | `v6.2.3` |
| [`B6`](B6.md) | Star Machines | Spaceflight documentaries and machines | 2,350 (1,458) | 24,000 / 27,256 | 42.7 | +0.24 | 0.511 | 79.0 MiB | `v6.2.3` |
| [`B7`](B7.md) | Sword Tales | Myths, imaginary maps and adventure | 2,343 (1,458) | 24,000 / 25,354 | 42.6 | +0.23 | 0.511 | 78.7 MiB | `v6.2.3` |
| [`B8`](B8.md) | Midnight Sky | Constellations, lunar eclipses and mysteries | 2,341 (1,458) | 24,000 / 25,187 | 42.7 | +0.23 | 0.510 | 78.9 MiB | `v6.2.3` |
| [`G1`](G1.md) | Greenhouse | Greenhouses, specimens and botanical detail | 2,383 (1,458) | 24,000 / 27,301 | 43.0 | +0.25 | 0.513 | 79.6 MiB | `v6.2.3` |
| [`G2`](G2.md) | Coast Road | Lighthouses, coastlines and road trips | 2,366 (1,458) | 24,000 / 27,495 | 43.0 | +0.26 | 0.514 | 79.1 MiB | `v6.2.3` |
| [`G3`](G3.md) | Market Days | Kitchens, baking and handmade pottery | 2,347 (1,458) | 24,000 / 26,672 | 43.0 | +0.25 | 0.512 | 79.8 MiB | `v6.2.3` |
| [`G4`](G4.md) | Modern Gallery | Origami, architecture and shop windows | 2,356 (1,458) | 24,000 / 27,122 | 43.1 | +0.25 | 0.513 | 79.1 MiB | `v6.2.3` |
| [`G5`](G5.md) | Picture Books | Picture books, folk tales and collage | 2,378 (1,458) | 24,000 / 26,324 | 43.0 | +0.26 | 0.512 | 79.0 MiB | `v6.2.3` |
| [`G6`](G6.md) | Rain Garden | Courtyards, roof tiles and rainy ponds | 2,375 (1,458) | 24,000 / 27,491 | 43.0 | +0.26 | 0.512 | 79.6 MiB | `v6.2.3` |
| [`G7`](G7.md) | Stage Lights | Theatre, music and stage lighting | 2,387 (1,458) | 24,000 / 26,559 | 43.2 | +0.25 | 0.513 | 79.1 MiB | `v6.2.3` |
| [`G8`](G8.md) | Dusk Cinema | Film, prisms and reflected neon | 2,369 (1,458) | 24,000 / 27,033 | 43.2 | +0.26 | 0.511 | 78.8 MiB | `v6.2.3` |
| [`B1_20yr`](B1_20yr.md) | Mountain Wind (20yr) | 20-year adolescent growth from `B1` (campus, cinema, games, badminton & hyperreal optics) | 2,391 (1,458) | 24,000 / 24,000 | 41.8 | +0.19 | 0.518 | 98.5 MiB | `v6.2.3.1` |
| [`B1_27yr`](B1_27yr.md) | Mountain Wind (27yr V6.4) | 27-year seven-eye adult ocean (`1,036,901` impressions across 2,555 days; `1,689,567` 7-eye nodes, 0 orphans) | 16,000 compat / 1,689,567 7-eye | 212,500 7-eye / 21,487 compat | multi-peak P7 | multi-peak P7 | empirical PBR | 1,365 MiB | `v6.4.0` |

### Training Image Medium Mix Comparison (Aggregate Provenance)

Each character's 120-month lineage contains ~41.2k–41.9k distinct visual asset IDs drawn
from a shared developmental tree (`141,219` unique images in union across all 16 lineages;
no raw images, captions, or filenames are redistributed). Notice how real-world photography
remains the grounding majority (`78.7%`–`82.8%`) for every character, while medium emphasis
shifts systematically by personality branch—e.g. higher print/illustration share for `G5`/`G6`,
higher cinema share for `G7`/`G8`, and higher virtual-scene share for `B6`/`B7`/`G7`.

| ID | Unique Images | Real-World Photography | Print & Illustration | Film & Television | Virtual Scenes |
|---|---:|---:|---:|---:|---:|
| [`B1`](B1.md) | 41,830 | 34,505 (82.5%) | 3,626 (8.7%) | 2,294 (5.5%) | 1,405 (3.4%) |
| [`B2`](B2.md) | 41,749 | 34,587 (82.8%) | 3,544 (8.5%) | 2,297 (5.5%) | 1,321 (3.2%) |
| [`B3`](B3.md) | 41,893 | 34,354 (82.0%) | 3,521 (8.4%) | 2,260 (5.4%) | 1,758 (4.2%) |
| [`B4`](B4.md) | 41,821 | 34,593 (82.7%) | 3,463 (8.3%) | 2,297 (5.5%) | 1,468 (3.5%) |
| [`B5`](B5.md) | 41,691 | 33,850 (81.2%) | 3,796 (9.1%) | 2,270 (5.4%) | 1,775 (4.3%) |
| [`B6`](B6.md) | 41,598 | 32,807 (78.9%) | 3,717 (8.9%) | 2,696 (6.5%) | 2,378 (5.7%) |
| [`B7`](B7.md) | 41,456 | 32,807 (79.1%) | 3,858 (9.3%) | 2,703 (6.5%) | 2,088 (5.0%) |
| [`B8`](B8.md) | 41,319 | 33,613 (81.3%) | 3,753 (9.1%) | 2,385 (5.8%) | 1,568 (3.8%) |
| [`G1`](G1.md) | 41,822 | 34,605 (82.7%) | 3,755 (9.0%) | 2,249 (5.4%) | 1,213 (2.9%) |
| [`G2`](G2.md) | 41,864 | 34,442 (82.3%) | 3,804 (9.1%) | 2,249 (5.4%) | 1,369 (3.3%) |
| [`G3`](G3.md) | 41,783 | 34,385 (82.3%) | 3,737 (8.9%) | 2,352 (5.6%) | 1,309 (3.1%) |
| [`G4`](G4.md) | 41,834 | 33,989 (81.2%) | 3,841 (9.2%) | 2,155 (5.2%) | 1,849 (4.4%) |
| [`G5`](G5.md) | 41,235 | 33,103 (80.3%) | 4,270 (10.4%) | 2,490 (6.0%) | 1,372 (3.3%) |
| [`G6`](G6.md) | 41,328 | 33,415 (80.9%) | 4,119 (10.0%) | 2,302 (5.6%) | 1,492 (3.6%) |
| [`G7`](G7.md) | 41,672 | 32,808 (78.7%) | 3,707 (8.9%) | 3,060 (7.3%) | 2,097 (5.0%) |
| [`G8`](G8.md) | 41,535 | 33,114 (79.7%) | 3,843 (9.3%) | 3,047 (7.3%) | 1,531 (3.7%) |

### Aggregate Source-Group Distribution

| ID | COCO + Open Images | Unsplash Lite | WikiArt + CMA + Storybooks | Movie Stills + Classic + Blender | TartanAir2 + Steam | NASA/Wikimedia + Prior Collection |
|---|---:|---:|---:|---:|---:|---:|
| [`B1`](B1.md) | 29,450 | 3,721 | 2,789 | 2,042 | 1,405 | 2,423 |
| [`B2`](B2.md) | 29,733 | 3,518 | 2,798 | 2,080 | 1,321 | 2,299 |
| [`B3`](B3.md) | 30,000 | 2,822 | 2,965 | 2,059 | 1,758 | 2,289 |
| [`B4`](B4.md) | 30,316 | 2,728 | 2,941 | 2,139 | 1,468 | 2,229 |
| [`B5`](B5.md) | 29,238 | 3,091 | 3,100 | 2,096 | 1,775 | 2,391 |
| [`B6`](B6.md) | 28,073 | 3,287 | 2,878 | 2,280 | 2,378 | 2,702 |
| [`B7`](B7.md) | 27,868 | 3,577 | 3,050 | 2,423 | 2,088 | 2,450 |
| [`B8`](B8.md) | 29,214 | 2,996 | 3,026 | 2,200 | 1,568 | 2,315 |
| [`G1`](G1.md) | 27,942 | 5,399 | 2,861 | 2,118 | 1,213 | 2,289 |
| [`G2`](G2.md) | 28,287 | 4,920 | 2,866 | 2,120 | 1,369 | 2,302 |
| [`G3`](G3.md) | 29,147 | 3,783 | 3,062 | 2,223 | 1,309 | 2,259 |
| [`G4`](G4.md) | 28,880 | 3,689 | 3,185 | 2,052 | 1,849 | 2,179 |
| [`G5`](G5.md) | 27,377 | 4,346 | 3,502 | 2,388 | 1,372 | 2,250 |
| [`G6`](G6.md) | 27,866 | 4,074 | 3,423 | 2,198 | 1,492 | 2,275 |
| [`G7`](G7.md) | 27,633 | 3,937 | 2,896 | 2,921 | 2,097 | 2,188 |
| [`G8`](G8.md) | 28,098 | 3,893 | 2,893 | 2,936 | 1,531 | 2,184 |

> **Provenance & privacy boundaries**: As documented in each individual character card
> ([B1.md](B1.md)–[G8.md](G8.md)), upstream corpora mix openly licensed datasets
> (COCO 2017, Open Images V7, WikiArt, Cleveland Museum of Art, NASA, Wikimedia, Blender
> open movies, TartanAir2) with reference imagery subject to platform or copyright terms
> (Unsplash Lite, movie stills, Steam frames, prior project collections). Bundles contain
> only non-pixel aggregate statistics, prototype centroids, spatial distributions, and FP16
> query weights—never raw images, captions, filenames, or personal identifiers.

---

## 简体中文

### 快速安装

```bash
# 查看全部 18 个官方角色包与本机安装状态
python -m v6.install_bundle --list

# 按简写或完整编号安装任意角色包（自动核对源码锚定的 SHA-256）
python -m v6.install_bundle --character B1_27yr
python -m v6.install_bundle --character B2
python -m v6.install_bundle --character G6_V6.2

# 一键安装全部 18 个官方角色包（16 个初始角色 + B1_20yr + B1_27yr；自动跳过已安装项）
python -m v6.install_bundle --all
```

### 16 个初始角色包一览与记忆海基线

| 编号 | 角色名 | 成长主题 | 实体原型（含 L3 封存） | 空间关系（保存 / 训练） | 中位亮度 | 冷暖倾向 | 平均粗糙度 | 压缩包体积 | 发布版本 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [`B1`](B1.md) | 山野逐风 | 云层、山脊与开阔的视野 | 2,383（1,458） | 24,000 / 24,638 | 42.2 | +0.23 | 0.512 | 78.4 MiB | `v6.2.2` |
| [`B2`](B2.md) | 营火探险 | 野营、昆虫与森林生态 | 2,363（1,458） | 24,000 / 24,720 | 42.6 | +0.23 | 0.512 | 78.8 MiB | `v6.2.3` |
| [`B3`](B3.md) | 拆装机械 | 拆修自行车、钟表与机械模型 | 2,400（1,458） | 24,000 / 26,589 | 42.4 | +0.24 | 0.512 | 78.8 MiB | `v6.2.3` |
| [`B4`](B4.md) | 街头穿行 | 街头球场、滑板与桥下的身影 | 2,347（1,458） | 24,000 / 24,472 | 42.5 | +0.23 | 0.511 | 79.0 MiB | `v6.2.3` |
| [`B5`](B5.md) | 古建寻幽 | 博物馆、古建与旧物图录 | 2,378（1,458） | 24,000 / 26,646 | 42.6 | +0.24 | 0.510 | 79.4 MiB | `v6.2.3` |
| [`B6`](B6.md) | 星海机甲 | 航天纪录片与未来机械 | 2,350（1,458） | 24,000 / 27,256 | 42.7 | +0.24 | 0.511 | 79.0 MiB | `v6.2.3` |
| [`B7`](B7.md) | 剑影奇谭 | 神话、幻想地图与冒险故事 | 2,343（1,458） | 24,000 / 25,354 | 42.6 | +0.23 | 0.511 | 78.7 MiB | `v6.2.3` |
| [`B8`](B8.md) | 午夜观测 | 星座、月食与推理漫画 | 2,341（1,458） | 24,000 / 25,187 | 42.7 | +0.23 | 0.510 | 78.9 MiB | `v6.2.3` |
| [`G1`](G1.md) | 晴日花房 | 花房、标本与植物的细节 | 2,383（1,458） | 24,000 / 27,301 | 43.0 | +0.25 | 0.513 | 79.6 MiB | `v6.2.3` |
| [`G2`](G2.md) | 海风旅途 | 灯塔、海岸与公路旅行 | 2,366（1,458） | 24,000 / 27,495 | 43.0 | +0.26 | 0.514 | 79.1 MiB | `v6.2.3` |
| [`G3`](G3.md) | 烟火市集 | 厨房、烘焙与手工陶艺 | 2,347（1,458） | 24,000 / 26,672 | 43.0 | +0.25 | 0.512 | 79.8 MiB | `v6.2.3` |
| [`G4`](G4.md) | 摩登画廊 | 几何折纸、建筑与橱窗 | 2,356（1,458） | 24,000 / 27,122 | 43.1 | +0.25 | 0.513 | 79.1 MiB | `v6.2.3` |
| [`G5`](G5.md) | 童话绘本 | 绘本、童话与纸上拼贴 | 2,378（1,458） | 24,000 / 26,324 | 43.0 | +0.26 | 0.512 | 79.0 MiB | `v6.2.3` |
| [`G6`](G6.md) | 青瓦园林 | 园林、青瓦与雨中的荷塘 | 2,375（1,458） | 24,000 / 27,491 | 43.0 | +0.26 | 0.512 | 79.6 MiB | `v6.2.3` |
| [`G7`](G7.md) | 星梦剧场 | 剧场、音乐与舞台灯光 | 2,387（1,458） | 24,000 / 26,559 | 43.2 | +0.25 | 0.513 | 79.1 MiB | `v6.2.3` |
| [`G8`](G8.md) | 暮夜影院 | 胶片、棱镜与霓虹倒影 | 2,369（1,458） | 24,000 / 27,033 | 43.2 | +0.26 | 0.511 | 78.8 MiB | `v6.2.3` |
| [`B1_20yr`](B1_20yr.md) | 山野逐风（20岁成长版） | 在 `B1` 10 岁基底上跨越 11–20 岁 360 轮成长（日常通勤校园、羽毛球馆、院线影像与游戏经验） | 2,391（1,458） | 24,000 / 24,000 | 41.8 | +0.19 | 0.518 | 98.5 MiB | `v6.2.3.1` |
| [`B1_27yr`](B1_27yr.md) | 山野逐风（27岁七眼完全体） | 在 20 岁版上跨越 21–27 岁 2,555 天、103.6 万次印象与 168.9 万七眼独立节点（0 孤儿、100% L3 留存） | 16,000 兼容 / 1,689,567 七眼 | 212,500 七眼 / 21,487 兼容 | P7 多峰 | P7 多峰 | 经验 PBR | 1,365 MiB | `v6.4.0` |

### 大致训练图片媒介与来源构成对照说明

- 全部 16 个初始角色包均沿 120 个模拟月（0–10 岁）的共享发育树成长（前 36 个月共享同一现实物理冷池 `ROOT_COLD`，之后按分叉路径分化；16 条谱系并集共 141,219 张去重图片）。
- 所有角色均以现实摄影为主体底座（`78.7%`–`82.8%`），同时按成长路线形成清晰媒介侧重：例如 `G5`/`G6` 的绘本与艺术印刷占比最高（`10.0%`–`10.4%`），`G7`/`G8` 的影视剧照占比最高（`7.3%`），`B6`/`B7`/`G7` 的三维虚拟场景占比更高（`5.0%`–`5.7%`）。
- 上方英文表已按完全一致的非原图聚合口径列出各角色包在 4 大媒介与 6 大来源组的精确数量；每个角色包的细粒度来源拆分见各自数据卡（[B1.md](B1.md)–[G8.md](G8.md)）。包内不分发任何原图、文字说明、原始文件名或个人身份信息，所有包均以 NO Claude, NO Anthropic 分发。
