---
name: visualocean
description: 忆海 VisualOcean 6.2.1 的色彩、材质及空间查询与多模块装配。
---

# 忆海工作流

先用 `vo_v6_list_characters` 检查可用角色和设置。尊重用户选择的角色和强度。服务休眠、强度为零或没有安装角色包时，直接创作。

- `vo_v6_conceive` 默认返回精简的光照、色彩、镜头和材质提示。
- `vo_v6_recall_entity` 与 `vo_v6_spatial_prior` 可按需查询物体及相对位置。
- `vo_v6_layer_step_recall` 只需要已完成层的可见代码或摘要。
- 多模块装配时，向 `vo_v6_conceive` 传 `compact=false`，再将 `interface_schema` 和可选的 `scene_params` 传给 `vo_v6_assemble`。
- 如果需要评价渲染结果，可将截图路径、任务描述和可选的 `v6_blueprint` 传给 `vo_v6_reflect`，保留候选版本供用户选择。
