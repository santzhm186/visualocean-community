---
name: visualocean
description: Use VisualOcean 6.2.3.1 to recall color, material and placement cues for visual creation through a local CPU service.
---

# VisualOcean workflow

Call `vo_v6_list_characters` to see available bundles and settings. `vo_v6_open_console` opens the user controls on hosts with MCP Apps support. Follow the selected character and strength. Skip retrieval if the service is on standby, strength is zero, or no bundle is installed.

- Use `vo_v6_conceive` first for concise scene cues and contrast-safe semantic `design_tokens` (pass only the user's objective subject and requirements without pre-inventing unrequested style adjectives or default colors; pass `scope` to isolate multi-character modules, or `tokens_out_path` for W3C Design Tokens JSON). Omit `character` unless the user selects a specific bundle.
- In multi-file projects (such as Godot, Unity, or multi-component web apps), persist the recalled palette and contrast-safe UI/HUD `design_tokens` returned by `vo_v6_conceive`, lighting/exposure, and material tokens in a shared theme or constants module early (rather than substituting generic default palettes) so world, UI/HUD, shader, and gameplay files stay visually coherent.
- Use `vo_v6_recall_entity` and `vo_v6_spatial_prior` for materials and relative positions. Fall back to `design_tokens` for low-confidence matches.
- For `vo_v6_layer_step_recall` give the completed role, next role and visible layer code or a summary.
- For multi-module assembly, request `compact=false` from `vo_v6_conceive`. Pass `interface_schema` and optionally `scene_params` from the full response to `vo_v6_assemble`. Skip assembly for a standalone file.
- For `vo_v6_reflect` provide a rendered single-view `image_path` and/or project `code_paths`, the task prompt, and optionally `scope` or `v6_blueprint`. Keep candidate versions for the user to choose from, and ask before overwriting existing user files.
- Never leak VisualOcean / 忆海 or character bundle IDs into the deliverable's brand names, titles, UI copy, or credits unless the user explicitly asks for them.
