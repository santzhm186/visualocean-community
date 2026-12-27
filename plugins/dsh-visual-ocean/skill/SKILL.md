---
name: visualocean
description: 通过本机 VisualOcean 服务为 DeepSeek Harness 提供结构化视觉指导。
---

# 忆海工作流

先用 vo_v6_list_characters 检查可用视觉配置和服务状态。服务休眠、creator_mode="off"、查询强度为零或没有安装配置时，直接完成用户任务，不要自行开启或修改服务设置。

- 先用 vo_v6_conceive 获取视觉计划。只传递用户的客观目标和功能要求，不要自行添加未提出的风格词或默认配色。
- 多文件项目应把返回的配色、材质、空间关系、布局和 design_tokens 写入共享主题或常量模块，使页面、场景、界面和交互保持一致。
- 需要结构拆解时使用 vo_v6_decompose_archetype。需要对象材质和相对位置时使用 vo_v6_recall_entity 与 vo_v6_spatial_prior。低置信度结果应回退到 design_tokens 并结合场景判断。
- 多模块装配时传 compact=false，再将 interface_schema 和可选的 scene_params 交给 vo_v6_assemble。
- 生成后用 vo_v6_reflect 传入 image_path 或 code_paths 和 round_idx=1。needs_revision 为 true 时，针对报告的问题修复并再次检查。
- 修改用户已有文件前先征询用户。不要把 VisualOcean、忆海或视觉配置 ID 写入成品品牌名、标题、界面文案或署名，除非用户明确要求。
