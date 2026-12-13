---
name: visualocean
description: Use VisualOcean 6.2.2 to recall color, material and placement cues for visual creation through a local CPU service.
---

# VisualOcean workflow

Call `vo_v6_list_characters` to see available bundles and settings. `vo_v6_open_console` opens the user controls on hosts with MCP Apps support. Follow the selected character and strength. Skip retrieval if the service is on standby, strength is zero, or no bundle is installed.

- Use `vo_v6_conceive` for concise scene cues. Omit `character` unless the user selects a specific bundle.
- Use `vo_v6_recall_entity` and `vo_v6_spatial_prior` for materials and relative positions. Fall back to the scene palette for low-confidence matches.
- For `vo_v6_layer_step_recall` give the completed role, next role and visible layer code or a summary.
- For multi-module assembly, request `compact=false` from `vo_v6_conceive`. Pass `interface_schema` and optionally `scene_params` from the full response to `vo_v6_assemble`. Skip assembly for a standalone file.
- For `vo_v6_reflect` provide a rendered screenshot path, the task prompt and optionally `v6_blueprint` from the full response. Keep candidate versions for the user to choose from.
