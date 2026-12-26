---
name: visualocean
description: 忆海 VisualOcean 6.4.0 的七眼记忆、六步创作者引擎、骨架拆解、材质空间查询与闭环视觉评估。
---

# 忆海 V6.4 工作流

先用 `vo_v6_list_characters` 检查可用角色与档位设置。尊重用户选择的角色、强度和创作档位。服务休眠、`creator_mode="off"`、强度为零或没有安装角色包时，直接创作，绝不要自行调用控制工具开启。

- `vo_v6_conceive` 默认按 V6.4 六步顺序返回构思与冻结计划（先 3D/2D 空间构图，再白模/PBR，再 P7 多峰光照含 `alternative_peaks`，最后色板与可读 `design_tokens`；在 ProMAX / ProMAAAAAAX / No Mercy 下还会附带七眼结构蓝图、自发游戏画面 HUD 与三频段空间频率谱）。多角色分模块时传 `scope` 隔离，或传 `tokens_out_path` 输出零品牌词 W3C `design-tokens.json`；调用前只传用户原始客观题材与功能描述，切勿自行脑补未提及的风格词或默认配色。
- `vo_v6_decompose_archetype` 对关键建筑、主体、结构或道具做七眼 SAM2 层级骨架拆解；`vo_v6_recall_entity` 与 `vo_v6_spatial_prior` 按需查询物体材质与 3D 相对位置。
- `vo_v6_layer_step_recall` 只需要已完成层的可见代码或摘要。
- 多文件工程（如 Godot、多脚本游戏或前端组件工程）请尽早把 `vo_v6_conceive` 返回的主色板与 `design_tokens`（高对比文字色、强调色与状态信号色）、明暗光比及材质基调写入共享主题或常量模块（不要用模型默认青橙/霓虹配色替代），供世界场景、UI/HUD、着色器与子模块统一复用；单文件作品可直接使用 `design_tokens`。
- 多模块装配时，向 `vo_v6_conceive` 传 `compact=false`，再将 `interface_schema` 和可选的 `scene_params` 传给 `vo_v6_assemble`。
- 生成后将单视图渲染截图 `image_path` 和/或源码目录 `code_paths` 传给 `vo_v6_reflect`（同时支持 2D HUD 自动遮罩的 3D 七眼反思、三频段微纹理/微距审计、退步刹车与通用代码色差扫描）。若 `needs_revision` 为 true，针对短板继续修复复审；当用户主动开启 `No Mercy` 档时，必须满足所有硬规则阻塞项。修改用户已有文件前先征询用户。
- 严禁品牌名泄漏：忆海（VisualOcean）仅作幕后视觉参考，除非用户明确要求，切勿将「忆海」「VisualOcean」或角色包 ID 写入成品的品牌名、标题或界面文案。
