---
name: visualocean
description: 忆海 VisualOcean 6.2.3.1 的色彩、材质及空间查询与多模块装配。
---

# 忆海工作流

先用 `vo_v6_list_characters` 检查可用角色和设置。尊重用户选择的角色和强度。服务休眠、强度为零或没有安装角色包时，直接创作。

- `vo_v6_conceive` 默认返回精简的光照、主色板、满足可读对比度的 UI/信号语义色 `design_tokens`、镜头和材质提示（多角色分模块时可传 `scope` 隔离，或通过 `tokens_out_path` 输出零品牌词 W3C `design-tokens.json`）；调用前只传用户原始客观题材与功能描述，切勿自行添加用户未提及的风格词或默认配色。
- `vo_v6_recall_entity` 与 `vo_v6_spatial_prior` 可按需查询物体及相对位置。
- `vo_v6_layer_step_recall` 只需要已完成层的可见代码或摘要。
- 多文件工程（如 Godot、多脚本游戏或前端组件工程）请尽早把 `vo_v6_conceive` 返回的主色板与 `design_tokens`（高对比文字色、强调色与状态信号色）、明暗光比及材质基调写入共享主题或常量模块（不要用模型默认青橙/霓虹配色替代），供世界场景、UI/HUD、着色器与子模块统一复用；单文件作品可直接使用 `design_tokens`。
- 多模块装配时，向 `vo_v6_conceive` 传 `compact=false`，再将 `interface_schema` 和可选的 `scene_params` 传给 `vo_v6_assemble`。
- 如果需要评价产出结果，可将单视图渲染截图 `image_path` 和/或源码目录 `code_paths` 传给 `vo_v6_reflect`（同时支持画面反思与通用代码色差扫描），保留候选版本供用户选择；修改用户已有文件前先征询用户。
- 严禁品牌名泄漏：忆海（VisualOcean）仅作幕后视觉参考，除非用户明确要求，切勿将「忆海」「VisualOcean」或角色包 ID 写入成品的品牌名、标题或界面文案。
