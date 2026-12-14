# Roadmap · 路线图

[English](#english) · [简体中文](#简体中文)

This roadmap covers releases through `v6.2.3` and plans beyond. Priorities may shift based on community testing and issue reports. No fixed release dates are promised.

---

## English

### Released · `v6.2.1`

- Local CPU-capable MCP server (`visualocean-mcp`), companion console (`visualocean-companion`), and native host plugins (Antigravity, DeepSeek Harness, Pi).
- First official character bundle **B1 (`Mountain Wind`)** with SHA-256 verification and [input provenance notes](docs/B1.md).
- Public training and incremental feeding CLI (`python -m v6.train_cli`) for user-authorized local images.

### Released · [`v6.2.2`](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2) (Security Hardening & Pickle-Free B1)

1. **Pickle-free pure-data bundle format (`safetensors` + `json.gz`)**
   - Replace `pickle` ocean files (`*.pkl.gz`) and `torch.load` checkpoints with pure-data `safetensors` + bounded `json.gz` bundles (`v6_safetensors_v1`), eliminating arbitrary code execution on bundle load while keeping full `train_cli` training/feeding parity.
   - Re-package **B1 (`B1_V6.2`)** in the pickle-free format with source-pinned SHA-256 verification (without altering `v6.2.1` release artifacts).
   - Ship a local migration CLI (`python -m v6.convert_bundle --allow-legacy-pickle`) so existing `v6.2.1` users can convert trusted local bundles losslessly without retraining.
2. **Security & supply-chain hardening**
   - Sanitize bundle-derived labels and hex palettes before entering agent context (mitigating indirect prompt injection).
   - Add per-session random token protection, `Sec-Fetch-Site`, and CSP headers to the local companion console (`127.0.0.1:17890`).
   - Enforce path/extension/symlink boundaries and `</script>` escaping in `vo_v6_reflect` and `vo_v6_assemble`, bounded decompression and symlink rejection in `install_bundle`, PIL pixel limits against decompression bombs, `trust_remote_code=False` with optional HF revision pinning, CI `pip-audit` + Dependabot, and explicit third-party model license notices (confirming `Depth-Anything-V2-Small-hf` is Apache-2.0).
3. **Framework compatibility & host plugin updates**
   - Update deprecated `dtype` loading arguments for `transformers` / `diffusers` forward compatibility and prepare compatibility fixes for ingestion/inference models.
   - Include updated DeepSeek Harness (`dsh-visual-ocean`) plugin integration and early community fixes.

### Released · [`v6.2.3`](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3) (Complete 16 Initial Bundles & Provenance Comparison)

1. **Complete 16 initial character bundles (`B1`–`B8`, `G1`–`G8`)**
   - Upgraded the remaining 15 initial profiles (`B2`–`B8`, `G1`–`G8`) to V6 and delivered the full set of 16 initial bundles in the pickle-free `v6_safetensors_v1` format (`< 100 MB` each, 100% L3 retention), with all 16 SHA-256 checksums source-pinned in `v6/install_bundle.py` (`--list`, `--character`, `--all`). `B1_V6.2` remains unchanged from `v6.2.2`.
2. **High-level training image category comparison**
   - Published [docs/CHARACTERS.md](docs/CHARACTERS.md) comparing aggregate training medium mix, source groups, entity/spatial counts, and optical PBR baselines across all 16 initial bundles, alongside individual data cards ([docs/B1.md](docs/B1.md)–[docs/G8.md](docs/G8.md)) without redistributing raw source images.

#### The 16 initial profiles

| ID | Name | Theme | Status |
|---|---|---|---|
| `B1` | Mountain Wind | Clouds, ridgelines and open horizons | Released in `v6.2.1` · pickle-free re-pack in `v6.2.2` (unchanged) |
| `B2` | Campfire | Camping, insects and forest life | Released in `v6.2.3` (`B2_V6.2`) |
| `B3` | Clockwork | Bikes, watches and mechanical models | Released in `v6.2.3` (`B3_V6.2`) |
| `B4` | Street Motion | Street courts, skating and underpasses | Released in `v6.2.3` (`B4_V6.2`) |
| `B5` | Old Courtyards | Museums, architecture and antique catalogues | Released in `v6.2.3` (`B5_V6.2`) |
| `B6` | Star Machines | Spaceflight documentaries and machines | Released in `v6.2.3` (`B6_V6.2`) |
| `B7` | Sword Tales | Myths, imaginary maps and adventure | Released in `v6.2.3` (`B7_V6.2`) |
| `B8` | Midnight Sky | Constellations, lunar eclipses and mysteries | Released in `v6.2.3` (`B8_V6.2`) |
| `G1` | Greenhouse | Greenhouses, specimens and botanical detail | Released in `v6.2.3` (`G1_V6.2`) |
| `G2` | Coast Road | Lighthouses, coastlines and road trips | Released in `v6.2.3` (`G2_V6.2`) |
| `G3` | Market Days | Kitchens, baking and handmade pottery | Released in `v6.2.3` (`G3_V6.2`) |
| `G4` | Modern Gallery | Origami, architecture and shop windows | Released in `v6.2.3` (`G4_V6.2`) |
| `G5` | Picture Books | Picture books, folk tales and collage | Released in `v6.2.3` (`G5_V6.2`) |
| `G6` | Rain Garden | Courtyards, roof tiles and rainy ponds | Released in `v6.2.3` (`G6_V6.2`) |
| `G7` | Stage Lights | Theatre, music and stage lighting | Released in `v6.2.3` (`G7_V6.2`) |
| `G8` | Dusk Cinema | Film, prisms and reflected neon | Released in `v6.2.3` (`G8_V6.2`) |

### Following Milestone · New Character Bundle

- **20-year-old "Academic Arthouse Gamer" aesthetic bundle**
  - Train a new, more mature persona shaped around academic fine-arts sensibilities, arthouse visual culture, and stylized/authored games—exploring a longer growth arc beyond the 16 initial profiles.

### Longer-Term Directions

- **Release provenance**: signed Git tags and GitHub Artifact Attestations for official bundles.
- **Ecosystem & evaluation**: broader MCP host support and cleaner, reproducible community comparison workflows.

---

## 简体中文

本路线图列出截至 `v6.2.3` 已完成交付的功能和后续方向。具体优先级会随社区实测反馈调整，不预设固定发布日期。

### 已发布 · `v6.2.1`

- 本地 CPU 可运行的 MCP 服务（`visualocean-mcp`）、本机控制台（`visualocean-companion`）与原生宿主插件（Antigravity、DeepSeek Harness、Pi）。
- 首个官方角色包 **B1（山野逐风）**，附带 SHA-256 校验安装器与 [数据来源说明](docs/B1.md)。
- 公开训练与增量喂养入口（`python -m v6.train_cli`），支持使用用户有权处理的本地图片自行训练。

### 已发布 · [`v6.2.2`](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)（无 `pickle` 纯数据包、安全加固与 DSH 插件更新）

1. **完全脱离 `pickle` 的纯数据角色包格式（`safetensors` + `json.gz`）**
   - 将记忆海文件（原 `*.pkl.gz`）与查询权重（原 `.pt`）全面迁移至 `safetensors` + 限大小 `json.gz` 纯数据格式（`v6_safetensors_v1`），从根本上消除加载期任意代码执行风险，同时 100% 保留 `train_cli` 训练与增量喂养能力。
   - 重新打包发布纯数据版 **B1（`B1_V6.2`）** 并在源码内锚定新 SHA-256（原 `v6.2.1` 发布包保持不动）。
   - 提供本地无损迁移工具（`python -m v6.convert_bundle --allow-legacy-pickle`），方便已有 `v6.2.1` 旧包或旧自训包的用户一键转换并继续训练。
2. **安全与供应链全面加固**
   - 对返回给代理上下文的实体名、色板等字段做白名单与长度清洗，缓解间接提示注入风险。
   - 为本地控制台（`127.0.0.1:17890`）补会话随机令牌、`Sec-Fetch-Site` 与 CSP 防护；为 `vo_v6_reflect` / `vo_v6_assemble` 增加目录/后缀/软链接边界与 `</script>` 转义；为安装器补符号链接与解压炸弹上限、入库路径补 PIL 像素上限、CI 接入 `pip-audit` 与 Dependabot，并在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 明确列出按需下载模型的许可证（确认仅使用 Apache-2.0 的 `Depth-Anything-V2-Small-hf`）。
3. **框架兼容改进与宿主插件更新**
   - 适配 `transformers` / `diffusers` 的 `dtype` 传参，显式禁用 `trust_remote_code` 并支持固定 Hugging Face 模型 `revision`。
   - 同步合入 DeepSeek Harness（`dsh-visual-ocean`）插件更新与首批社区试跑修复。

### 已发布 · [`v6.2.3`](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3)（完整 16 个初始角色包交付与数据对照）

1. **完整 16 个初始角色包交付（`B1`–`B8`、`G1`–`G8`）**
   - 已将其余 15 个初始角色包（`B2`–`B8`、`G1`–`G8`）全面升级至 V6 并统一采用无 `pickle` 纯数据格式（`v6_safetensors_v1`，单包 `< 100 MB`，L3 保留率 100%）交付，全部 16 个角色包的 SHA-256 均锚定进 `v6/install_bundle.py`（支持 `--list` / `--character` / `--all`）。`B1_V6.2` 保持 `v6.2.2` 归档与校验和不动。
2. **大致训练图片分类对照**
   - 已发布 [docs/CHARACTERS.md](docs/CHARACTERS.md) 对比全部 16 个初始角色包的训练图片媒介构成、来源组分布、实体/空间规模与光学 PBR 基线，并配套提供各角色独立数据卡（[docs/B1.md](docs/B1.md)–[docs/G8.md](docs/G8.md)，不分发原始素材）。

#### 16 个初始角色包一览

| 编号 | 角色名 | 成长主题 | 当前状态 |
|---|---|---|---|
| `B1` | 山野逐风 | 云层、山脊与开阔的视野 | `v6.2.1` 已发布 · `v6.2.2` 纯数据重打包（保持不变） |
| `B2` | 营火探险 | 野营、昆虫与森林生态 | `v6.2.3` 已发布（`B2_V6.2`） |
| `B3` | 拆装机械 | 拆修自行车、钟表与机械模型 | `v6.2.3` 已发布（`B3_V6.2`） |
| `B4` | 街头穿行 | 街头球场、滑板与桥下的身影 | `v6.2.3` 已发布（`B4_V6.2`） |
| `B5` | 古建寻幽 | 博物馆、古建与旧物图录 | `v6.2.3` 已发布（`B5_V6.2`） |
| `B6` | 星海机甲 | 航天纪录片与未来机械 | `v6.2.3` 已发布（`B6_V6.2`） |
| `B7` | 剑影奇谭 | 神话、幻想地图与冒险故事 | `v6.2.3` 已发布（`B7_V6.2`） |
| `B8` | 午夜观测 | 星座、月食与推理漫画 | `v6.2.3` 已发布（`B8_V6.2`） |
| `G1` | 晴日花房 | 花房、标本与植物的细节 | `v6.2.3` 已发布（`G1_V6.2`） |
| `G2` | 海风旅途 | 灯塔、海岸与公路旅行 | `v6.2.3` 已发布（`G2_V6.2`） |
| `G3` | 烟火市集 | 厨房、烘焙与手工陶艺 | `v6.2.3` 已发布（`G3_V6.2`） |
| `G4` | 摩登画廊 | 几何折纸、建筑与橱窗 | `v6.2.3` 已发布（`G4_V6.2`） |
| `G5` | 童话绘本 | 绘本、童话与纸上拼贴 | `v6.2.3` 已发布（`G5_V6.2`） |
| `G6` | 青瓦园林 | 园林、青瓦与雨中的荷塘 | `v6.2.3` 已发布（`G6_V6.2`） |
| `G7` | 星梦剧场 | 剧场、音乐与舞台灯光 | `v6.2.3` 已发布（`G7_V6.2`） |
| `G8` | 暮夜影院 | 胶片、棱镜与霓虹倒影 | `v6.2.3` 已发布（`G8_V6.2`） |

### 后续规划 · 新角色养成

- **20 岁「学院派文艺游戏佬」审美包**
  - 在 16 个初始角色包之后，面向更长成长周期定向养成一个 20 岁的新审美角色包，融合学院派美术、文艺影像与风格化游戏视觉经验。

### 中长期探索方向

- **发布溯源增强**：为官方角色包补充签名 Git Tag 与 GitHub Artifact Attestations。
- **宿主生态与评测**：适配更多编程代理宿主，并完善社区可复现的对照实验流程。
