# VisualOcean (忆海) v6.2.2 × DeepSeek Harness A/B 实测实验报告

**副标题**：同一句零风格词提示词下，视觉记忆先验如何改变 DeepSeek Flash 的前端审美落点、思维链路径与 Token 成本结构  
**实验环境**：官方 DeepSeek Harness `0.3.0-rc.1` · `deepseek-account / deepseek-flash` · `dsh-visual-ocean@6.2.2` · 社区公开角色包 `B1_V6.2`（`v6_safetensors_v1`，零 pickle）  
**测试日期**：2026-12-13  

> **核心结论**：在完全相同的零风格词任务下，开启忆海 `B1_V6.2 (85%)` 后，模型在**首轮无命令自动触发** 1 次仅 **2,092 字符（约 700 tokens）** 的 `vo_v6_conceive`，就把前端成品从“冷蓝黑 + 霓虹橘”的常规 AI 暗色模板，整体拉升为胡桃木、古铜与羊皮纸体系的「暮色唱片室」。  
> **但本报告同样如实揭示**：ON 组总 Token 达 `9.03M`（OFF 为 `2.72M`），且本轮存在 Windows 沙箱 ACL 阻断 `pwsh`、工作目录名泄漏与技能加载差异等混淆项——我们在下文全盘拆解，并给出下一轮严格受控的公平对照实验方案。

---

## 一、实验设计与受控参数

| 维度 | OFF 组（基线对照） | ON 组（忆海介入） |
|---|---|---|
| **宿主与模型** | DeepSeek Harness `0.3.0-rc.1` / `deepseek-flash` | DeepSeek Harness `0.3.0-rc.1` / `deepseek-flash` |
| **运行 Profile** | 隔离 Profile `vo-vinyl-demo`（无人工干预） | 隔离 Profile `vo-vinyl-demo`（无人工干预） |
| **用户提示词（逐字一致）** | `在当前目录写 index.html，做一个网页版黑胶唱片播放器，带唱片转动、唱臂切换、音量旋钮、曲目列表与实时频谱。` | 同左（**零风格词、零配色词、零手动插件命令**） |
| **忆海插件状态** | `enabled = false` · `interference_strength = 0%`（休眠静默态） | `enabled = true` · `active_character = B1_V6.2` · `strength = 85%` · `hdr = auto` |
| **交付物（单文件无外链）** | `./vinyl_off/index.html`（58.9 KB · 1,497 行） | `./vinyl_on/index.html`（91.7 KB · 2,950 行）+ `docs/code-conventions.md` |
| **真机 Chrome 1080p 检验** | 正常渲染与发声，**0 条 JS 运行时报错**（仅 2 条 `/favicon.ico` 404） | 正常渲染与发声，**0 条 JS 运行时报错**（仅 2 条 `/favicon.ico` 404） |

---

## 二、直观视觉对照与真机交互检验

### 2.1 全屏 1920×1080 播放态并排对照

![1920x1080 播放态并排对照](./report_assets/01_ab_overview_1080p.jpg)

### 2.2 局部微距细节对照（底座材质、中标、频谱与控件）

![局部微距对照：底座材质、唱片中标、频谱与控件细节](./report_assets/02_detail_crops_compare.jpg)

- **材质与触感**：OFF 组底座为冷灰渐变（`#1a1c22 → #0c0d11`）配单银色直臂，唱片中标为高饱和亮橘色且英文标题出现断词（`Midnigh / t Groove`）；ON 组底座做出了纵向胡桃木纹、四角古铜螺钉、古铜拉丝盘沿与象牙羊皮纸中标（`午夜压片 · SIDE A · 01`），并在全局叠加内联 SVG `feTurbulence` 胶片噪点以压制大块渐变的塑料感。
- **光效克制与排版**：OFF 组沿用常见 AI 暗色面板套路（强发光橘色播放键与 33.3 RPM 指示灯、珊瑚粉橘频谱）；ON 组彻底克制霓虹发光，改用衬线宋体杂志级层级排版与古铜暗金实时频谱（带 `LIVE` 徽章）。
- **机械与控件结构**：OFF 组右侧采用常规竖排面板；ON 组在底部独立出完整的 Hi-Fi 控制坞，包含拉丝古铜主控钮、**SME 3009 双唱臂切换器（A 曲臂 / B 直臂）** 以及带外圈刻度的黄铜音量旋钮。

### 2.3 ON 组多状态实机交互检验

![ON 组实机交互三态检验](./report_assets/03_on_interactive_states.jpg)

> 实测体验补充：ON 组采用 `OfflineAudioContext` 预渲染 8 小节（约 22–27 秒）合成循环缓冲（含低音八度实体与 `ConvolverNode` 空间混响），因此**首次点击播放会有约 1–2 秒显示 `PREPARING`**，随后切入 `ON AIR` 并流畅驱动 60fps 频谱。

---

## 三、核心发现一（机制层）与二（思维链层）：为什么画面在 Step 1→4 瞬间分道扬镳？

![机制与思维链解剖：为什么两套画面在 Step 1→4 瞬间分道扬镳](./report_assets/04_mechanism_palette_cot.jpg)

### 发现 1：OFF 组的「语言意图暖、像素落点冷」塌缩现象
翻看 OFF 组 Step 3 的原始思维链（`./vinyl_off/thinking_dump.txt` 第 65 行），模型其实**口头上也想要“深色、温暖、奢华”**：
> `"Layout: dark, warm, luxurious. Grid: left = turntable (plinth, platter, record, tonearm, 33/45 buttons, start/stop), right = panel..."`

但因为没有具体的色彩坐标、明度区间与材质粗糙度锚点，模型一落笔写 CSS `:root`，还是本能滑回了大模型最熟悉的“默认暗色 SaaS 均值分布”：冷蓝黑底（`#08090c`）、高饱和霓虹四色（`#ffb266` / `#ff6b6b` / `#f45ba6` / `#5fe3d0`），甚至连品牌名都顺手抄了工作目录名 `"VINYL OFF"`。  
**机制启示**：仅靠抽象语言形容词（`warm, luxurious`）约束编码模型，很难对抗其预训练默认视觉分布；**语言意图与像素落点之间存在明显的“审美漂移”**。

### 发现 2：2,092 字符低维感官坐标触发「物理材质多米诺骨牌」
反观 ON 组，在没有任何用户口令干预的情况下，Step 1 直接并行调用 `vo_v6_conceive(modality="web")`，拿到 `B1_V6.2 (85%)` 返回的仅 **2,092 字符** 轻量化 JSON：
- **5 色板**：`["#6c543c", "#0c0c0c", "#3c240c", "#ccccb4", "#9c9c84"]`（胡桃褐、炭黑、深红木、旧羊皮纸、冷灰绿）
- **物理与光比标量**：`luma: 49.7`、`warm_cool: +0.16`、`rough: 0.52`、`emis_share: 0.197`、`hdr: auto_sdr_balanced`

在紧接着的 Step 4 思维链里（`./vinyl_on/thinking_dump.txt` 第 27 行），模型直接对着这几个数值完成了教科书级的**感官翻译**：
> `"Dark audiophile listening room, warm brass, deep charcoal, HDR-ish lighting. Palette from VO: #6c543c, #0c0c0c, #3c240c, #ccccb4, #9c9c84; warm-cool +0.16, roughness .52, emis .197. We can use warm amber accent #d6a35c, parchment #e7dcc4, deep brown black #0b0908, sage #9c9c84..."`

这组数值立刻引发了一连串高度一致的具象设计推导：
1. `#6c543c / #3c240c` + `roughness 0.52` → 胡桃木纹底座 + 铜螺钉 + 内联 SVG `feTurbulence` 细颗粒（代码注释亲笔写着 *“压住大块渐变的塑料感”*）；
2. `#ccccb4` → 弃用亮橘色唱片中标，改用旧羊皮纸底色（`#d8c4a0`）与宋体衬线排版；
3. `emis_share 0.197` + `auto_sdr_balanced` → 压制高饱和霓虹发光，所有指示灯与频谱收束至古铜暗金（`#d5a45f`）；
4. **首版即定型**：上述整套视觉世界观与工业材质体系在 **Step 4 首次写入 `index.html` 时就已完全成型**，并非依靠后续几十步打补丁“碰巧磨出来”。

---

## 四、核心发现三（Token、轮次与步数）与四（与记忆对话）

### 4.1 精确遥测数据对比（摘自 `dsh_trace.jsonl` 每步 `usage`）

| 指标 | OFF 组（0% 休眠态） | ON 组（`B1_V6.2 · 85%`） | 倍率 / 差值 |
|---|---:|---:|---|
| **用户对话轮次（Turns）** | `1` | `1` | 均为单轮无干预交付 |
| **Agent 内部执行步数（Steps）** | `28` | `61` | ON 多 33 步（全部在 Step 5 后） |
| **总耗时（Wall-clock）** | `446.4 s`（约 7.4 分钟） | `~641 s`（约 10.7 分钟） | `+44%` |
| **总 Token（含缓存读取）** | `2,715,941` | `9,030,400` | `3.32×` |
| ↳ 其中 Prefix Cache 读取 | `2,571,776`（94.7%） | `8,802,944`（97.5%） | `3.42×`（多步上下文复读） |
| ↳ 其中新 Input Tokens | `49,764` | `62,865` | `+26.3%` |
| ↳ 其中纯生成 Output Tokens | `94,401` | `164,591` | `+74.4%` |
| **思维链总长度（Thinking）** | `63,033` 字符（28 段） | `199,803` 字符（61 段） | `3.17×` |
| **工具调用总次数** | `29` 次（`vo = 0`） | `82` 次（`vo = 1`） | `apply_patch`：14 vs 38 |

### 4.2 分阶段拆解：为什么 ON 总 Token 多 3.32×，却不是忆海导致的膨胀？

![Token、轮次与分阶段成本解剖及记忆对话轨迹](./report_assets/05_telemetry_breakdown.jpg)

| 阶段 | OFF 组 Token | ON 组 Token | 核心解读 |
|---|---:|---:|---|
| **阶段一：Step 1–4（审美定型 + 首版落盘）** | **`161,200`**<br>（in 22.1k / out 64.2k / cache 74.9k） | **`140,054`**（**-13.1%**）<br>（in 18.3k / out 75.1k / cache 46.6k） | **决定画面的阶段，ON 反而更省总 Token！** `vo_v6_conceive` 仅 ~700 tokens，占比不足 0.5%。 |
| **阶段二：Step 5–End（静态审计与修补）** | **`2,554,741`**<br>（24 步 · 14 patch + 1 reviewer） | **`8,890,346`**<br>（57 步 · 38 patch + 规范文档） | **98.4% 的 ON Token 消耗发生在阶段二**，由沙箱 ACL 故障与额外加载技能叠加导致。 |

### 4.3 与「忆海记忆」的真实对话轨迹（验证 v6.2.2 去黑话成效）

虽然统计表上 ON 组只显示 `vo_call_count = 1`，但翻看原始思维链，模型在全流程中与忆海工具发生了 **6 次清晰的“隐性对话”**：
- **Step 1**：零命令自动调用 `vo_v6_conceive(modality="web")`，没有任何理解障碍；
- **Step 4**：将 `B1_V6.2` 色板与 PBR 标量精准转译为胡桃木、古铜、羊皮纸与胶片颗粒；
- **Step 8 / Step 35 / Step 42 / Step 46**：模型先后 **4 次主动想调用 `vo_v6_reflect`** 做渲染截图后的审美反思与第二轮精修，全部只因为沙箱拦截 `pwsh`、拿不到截图路径而被迫中止；
- **Step 43**：模型主动权衡是否调用 `vo_v6_recall_entity` 核验 `"black vinyl record"` 材质色值，评估已有色板足够充分后选择不滥刷工具——证明 v6.2.2 清除内部黑话后，模型既读懂了全套工具，又具备健康的按需调用判断力。

---

## 五、坦诚披露：本轮实验的 6 项局限与混淆项

1. **沙箱 ACL 阻断了实机自检与反思闭环**：`E:\` 盘沙箱权限导致双边 `pwsh` 全部失败，既拉高了 ON 组阶段二的纯静态审计 Token，也导致 `vo_v6_reflect` 闭环未能实际触发。
2. **工作目录名泄漏进 OFF 页面**：OFF 组目录命名为 `vinyl_off`，模型直接把 `"VINYL OFF"` 渲染进了页面左上角与唱盘左下角。
3. **内置技能加载未对齐**：OFF 组仅加载 `modern-web-guidance`（1 个技能），ON 组加载了 `modern-web-guidance` + `code-standards` + `diagnose-windows-sandbox-acl`（3 个技能），导致 ON 组尾部额外投入了规范文档同步步数。
4. **「唱臂切换」的题意解构分叉**：OFF 组理解为单银色直臂的“抬针/落针 + 拖动选轨”；ON 组理解为“SME 3009 曲臂 A / 直臂 B 双唱臂切换 + 抬针落针”，属模型同题不同解的采样差异。
5. **色板未完全挂载细节**：`--sage: #9c9c84` 声明在 `:root` 中但未挂载 DOM 样式。
6. **休眠态系统提示词残留**：`dsh-visual-ocean@6.2.2` 在 `enabled=false` 时仍注入了一行休眠提示语；后续版本将改为返回空字符串，实现彻底无感。

---

## 六、后续公平对照实验计划

1. **无阻断沙箱 + 中性目录**：迁移至无 ACL 权限冲突的工作路径，使用中性目录名（`run_a` / `run_b`），确保双边均可正常自检与截屏；
2. **完整验证 `vo_v6_reflect` 闭环**：观测 `vo_v6_conceive → 渲染截屏 → vo_v6_reflect → Candidate A/B` 的真实二轮闭环收益与 Token 成本；
3. **对齐技能与静默基线**：双边内置技能严格一致，OFF 组系统提示词零痕迹；
4. **多任务 × 多种子 × 跨模型盲评**：扩展至 2D Canvas / 3D Three.js / SVG 交互组件，并公开全部原始 trace、HTML 成品与分析脚本。
