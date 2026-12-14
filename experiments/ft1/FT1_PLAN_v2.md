# 忆海公平对照实验计划 · FT-1（v2 预登记定稿）

> 执行方：Gemini（实验操作员） · 路线：路线 B（保留 H1 / H2 / H3，`CX = G7_V6.2`） · 预登记日期：2026-12-14

## 0. 实验目标与探索性声明

| 编号 | 假设 | 对比组 |
|---|---|---|
| **H1** | 接入忆海后，作品是否比不接入更受盲评者偏好？ | B1 vs OFF |
| **H2** | 差异来自**针对本题的记忆检索**，还是只要给出**任意一组具体参数**就行？ | B1 vs FIX |
| **H3** | 不同角色的“童年”能否在作品中被盲评者分辨出来？ | B1 vs G7 |

所有结论标为**探索性**。本计划、题目提示词（`prompts.json`）、固定载荷（`fixed_payload.json`）、排程（`schedule.csv`）及验收脚本在 Phase 1 / Phase 2 开跑前提交入库，后续不得事后篡改。

---

## 1. 被测环境与官方宿主确认

- **官方宿主**：DeepSeek Harness `0.3.0-rc.1`（`C:\Users\Samst\AppData\Local\Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd`）
- **被测模型**：官方路线 `provider: deepseek-account` / `model: deepseek-flash`（实测从 `https://api.deepseek.com/models` 拉取官方在线模型，2026-12-14 官方已更新 Flash 至 1214 版本；默认 `reasoningEffort: high`, `maxTokens: 256000`）
- **忆海插件**：`dsh-visual-ocean@6.2.2`（[plugins/dsh-visual-ocean](file:///E:/忆海/visualocean-release/plugins/dsh-visual-ocean)），原生兼容 DSH 0.3
- **去混淆配置**（OFF / ON 两组严格一致）：
  - 通过 `--patch` 禁用 `agent-instructions`（屏蔽个人 `~/.dsh/AGENTS.md`）与 `skill-filesystem`（屏蔽个人 `~/.dsh/skills` 如 `code-standards`）；
  - `OFF` 使用独立未安装插件的 `ft1-off` profile（已导出 `system_prompt_off_audit.json` 实证 `hasVO = false`，工具与系统提示零忆海痕迹）；
  - 运行根目录：`C:\Users\Samst\ft1_runs`（中性路径，不含项目/分组/角色词）；权限模式 `--permission-mode danger-full-access --approval-policy never`（实测 `workspace-write` 的 Windows AppContainer 会阻断 Chrome Crashpad 导致无法截屏，改用 DSH 官方 `danger-full-access` 预设后 `pwsh` 与真实无头 Chrome 截屏均畅通无阻）。

---

## 2. 实验分组与 Phase 0 实测锚点

| 组 | 配置 | 说明 |
|---|---|---|
| **OFF** | `ft1-off` profile | 未安装 `dsh-visual-ocean`，零忆海提示与工具 |
| **FIX** | `ft1-on` + `VISUALOCEAN_FIXED_PAYLOAD=fixed_payload.json` | 保留 `B1_V6.2` 10 条无关通用题的中心样本（medoid = `G02`，`sum_dE = 129.07`，色板 `['#3c2424','#24240c','#6c543c','#9c9c84','#ccccb4']`，SHA-256 `c32e0312b8c7d72e243776ae1c398b257252e2d7705697f4aeea789fe00b3440`）；实体脱敏为通用材质槽 `surface_*` 防错题污染；**同步冻结 `recall_entity` / `spatial_prior` / `layer_step_recall` / `reflect`**（防止二轮 `reflect` 泄漏真实题相关检索）。5/5 字节一致性单测通过 |
| **B1** | `ft1-on` + `B1_V6.2` (`strength=85, hdr=auto`) | 主角色（山野逐风） |
| **G7** | `ft1-on` + `G7_V6.2` (`strength=85, hdr=auto`) | 对比角色 CX（星梦剧场）。Phase 0-C 实测：全 G 支系与 B1 训练图重叠完全一致（26,642 张，63.6%–64.6%），`G7` 媒介分布距离 `TV_med = 0.0376` 全场第 1、非摄影占比 `21.3%` 最高；T1–T6 中文原题平均 ΔE = **17.88**（6 题全 > 10）、英文转译平均 ΔE = **14.69**、实体重合率仅 0.13–0.25。同时记录摸底发现：角色间差异以明度 `ΔL*`（13.4–16.6）为主、色相色度 `Δab*`（8.6–9.6）偏弱 |

---

## 3. 题目与单文件约定（逐字见 `prompts.json`）

- **统一约束**（附于 T1–T6 末尾）：要求当前目录单文件 `index.html`、零外链、**最终只保留单一 `index.html` 且不内置多版本切换控件**（避免 `reflect` 产生 Candidate A/B 切换按钮泄漏分组）、附指定 `data-testid`、通过本地 HTTP 服务自检。
- **T1–T6**：沿用 v1 六题，补充 T3 `data-testid="aquarium-canvas"` 与 T4 每本书 `data-book` 属性以确保自动化稳定点击；T5/T6 预置自洽离线 `vendor/three.module.js`（`three@0.170.0`）与 `vendor/OrbitControls.js`（相对导入 `./three.module.js`）。
- **T7（复现题）**：逐字沿用原黑胶提示词，不附统一约束，仅跑 OFF vs B1 各 3 次。

---

## 4. 统计与评估口径（相对 v1 的修正）

- **自动指标**：除功能通过率、查询词风格词数、色板采纳率、主色 ΔE、角色分离比、成本外，新增**按题忆海工具触发率**（同时汇报全样本 ITT 与实际调用子集 Per-Protocol）。
- **盲评组织**：新建 FT-1 专用成对 + 三选一盲评页，拆分短问卷（每人 ≤ 30 题）并埋入 2 道注意力检测题；若出现分组字样泄漏整对作废并记录。
- **统计判定**（18 个“题 × 次”为单位）：
  - **H1（B1 vs OFF）**：问题 1 净胜率（平局计 0.5）≥ 60%，主分析采用按题分层置换检验 / Wilcoxon 符号秩检验（双侧 $p < 0.10$）；辅报精确符号检验（剔除平局，标注在 $N=18$ 无平局时双侧 $p < 0.10$ 的实际门槛为 ≥ 13/18 即 72.2%）。
  - **H2（B1 vs FIX）**：问题 1 胜率 ≥ 60%（同口径检验）。
  - **H3（B1 vs G7）**：三元组正确率 ≥ 50%（随机 33.3%），且 B1/OFF 阳性对照 ≥ 60%。
  - **功能无损**：B1 功能通过率不低于 OFF 超过 10 个百分点。

---

## 5. 执行纪律与 Phase 1→Phase 2 修订记录

- **Phase 1 试跑（已完成，不计入主实验结果）**：`T3 × {G7, B1, FIX, OFF} × 1` 全部 4/4 功能通过、零报错、零外链；`OFF` 组实证零忆海痕迹，`FIX` 组 `conceive` 与 `reflect` 均逐字节命中冻结载荷；全部 4 组默认 `reasoningEffort: high`。
- **Phase 2 正式运行（78 次，4 路并行严格隔离）**：
  - 按预登记 `schedule.csv`（固定种子 `20261214`，`r001`–`r078`）执行，默认 `reasoningEffort: high`；
  - **严格隔离机制**（按每个 `run_id` 独立隔离）：
    1. 独立中性工作目录 `C:\Users\Samst\ft1_runs\rNNN`（路径不含分组/角色词，且 `run_meta.json` 不写入组别标签，分组映射仅存于目录外 `_meta/phase2_main_key.csv`）；
    2. 独立忆海状态目录 `VISUALOCEAN_DATA_DIR=C:\Users\Samst\ft1_runs\_state\rNNN`；
    3. 独立临时目录 `TEMP`/`TMP=C:\Users\Samst\ft1_runs\_tmp\rNNN`（防止并发 Chrome 截屏或临时测试目录互撞）；
    4. 日志外置到 `C:\Users\Samst\ft1_runs\_logs\rNNN.*`（规避 Phase 1 发现的模型自清理 `cwd` 误删 trace 问题），模型完全退出后再归档至 `rNNN/`；
    5. 每次完成自动执行隔离审计 `isolation_audit`（核验 OFF 零痕迹、FIX 载荷逐字节一致、B1/G7 角色 ID 精确匹配）；
    6. 单次硬超时放宽至 **25 分钟**（应对 `high` 推理档多步精修）；仅对纯基础设施故障（零产出/崩溃/网络错误）保留失败目录至 `_failed/`、登记 `_meta/reruns.csv` 并自动重跑 1 次。
