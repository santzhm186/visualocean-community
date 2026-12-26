# Changelog

## 6.4.0 · 2026-12-25

- **V6.4 6-Step Creator Engine & Seven-Eye Hierarchical Ocean**:
  - Added native V6.4 seven-eye loader (`v6/v64_ocean_loader.py`), resumable SHA-256 audited thinking buffer (`v6/buffer_pool.py`), causal 6-step Creator Engine (`v6/creator_engine_v64.py`: `01_theme → 02_scope → 03_composition [3D space before 2D plane] → 04_objects → 05_forms_details → 06a_lighting → 06b_color`), and scope critique loop (`v6/creator_critique.py`) with zero weak-label interception and full 5/5 Alpha 1.0 frozen core integrity.
  - Added 7 creator modes across MCP (`v6/visualocean_v6_mcp.py`), the Companion Web Console (`v6/ui/visualocean_app.html`), and native host plugins: `off`, `standard`, `pro`, `promax`, `promaaaaaax`, `promaaaaaaaaaax_no_mercy` (`PRO MAAAAAAAAAAX No Mercy`), and `auto`.
  - Added **`vo_v6_decompose_archetype`** (`v6/promax_blueprint.py`) using Top-K SigLIP2 soft-neighbor aggregation across 1.68M seven-eye nodes + SAM2 vertical slices/sub-blobs + `rel_kind=1` attachments, emergent recall-side game-memory HUD zones (`hud_emergent=False` on pure photos/art), Entropy-Eye-governed richness targets, Foveated Multi-Scale Recall (3 sky-clamped visual-saliency crops + local center 7-eye neural reflection), 3-Band Spatial Frequency Spectrum (Low / Mid / High DoG), 2D HUD peripheral zone masking during 3D reflection, Pure-Score Regression Brake, and Godot `Color("RRGGBB")` code-color auditing.
- **27-Year Seven-Eye Character Bundle (`B1_27yr_V6.4`)**:
  - Registered `B1_27yr_V6.4` (`docs/B1_27yr.md`, `1,036,901` impressions across 2,555 days, `1,689,567` seven-eye nodes, `212,500` spatial pairs, 0 orphans, 100% L3 childhood retention) in `v6.install_bundle` with source-pinned SHA-256 verification and bundle-aware extraction limits.
- **All 4 Platform Integrations Upgraded to `6.4.0` + Dual Windows One-Click Packages**:
  - Upgraded DeepSeek Harness (`dsh-visual-ocean@6.4.0`, adding `vo_v6_decompose_archetype` and the 7-mode V6.4 sidebar switcher), Antigravity (`antigravity-visualocean@6.4.0`), and Pi (`pi-visualocean@6.4.0`), and added **`plugins/cursor-visualocean/`** (`mcp.json` with `VISUALOCEAN_HIDE_APP_TOOLS: "1"` + `.cursor/rules/visualocean.mdc`).
  - Upgraded `packaging/build_windows.py` and `packaging/windows/` into a two-step Windows One-Click installer (Step 1: pure-CPU local MCP service + Console; Step 2: optional multi-platform setup for DeepSeek Harness / Cursor / Antigravity / generic MCP via `一键配置平台MCP.bat`) shipping in both **WithMemory** (`VisualOcean-6.4.0-Windows-OneClick-B1_27yr_V6.4.zip`) and **Lite** (`VisualOcean-6.4.0-Windows-OneClick-Lite.zip`) editions alongside standalone `B1_27yr_V6.4.zip`.
- **Benchmark & CI**:
  - Added matched High-tier 3-model (`DeepSeek Flash`, `Gemini 4 Neo`, `Grok 4.7`) Godot 4.7.2 FPS benchmarks (`OFF` vs `V6.4 Pro 80`) and the 5-tier Grok 4.7 High progression (`OFF → Pro 80 → ProMAX → ProMAAAAAAX → No Mercy`, `87 → 764` meshes, `12.9% → 45.5%` high-frequency micro-texture) to `README.md` / `README.en.md`.
  - Added a temporary scoped `pip-audit` waiver for `CVE-2026-137940` (`Pillow <= 13.0.0` `PIL.ImageMath` TIFF DoS; VisualOcean does not import `ImageMath` and enforces container format whitelisting `formats=("PNG", "JPEG", "WEBP", "BMP")` in `v6/security.py` so disguised TIFF files are rejected; review/remove once `Pillow 13.1.0` lands on PyPI or by 2027-02-01).

## 6.2.3.1 · 2026-12-19 · In-place maintenance update

- The Windows installer keeps TLS verification enabled, limits official mode to
  official indexes, checks installation failures, and tests the engine in an
  isolated state directory before backing up and writing settings. A default
  strength of zero now passes the deployment check.
- Restored Python 3.10 token generation and module isolation for Unicode names.
  Standby takes priority over explicit tool strengths. An explicit module opt-out
  persists until the module is re-enabled in the same service process.
- Token export requires a real boolean, preserves existing files by default,
  and compares complete documents. Scans now report skipped inputs and empty
  samples. An explicit blueprint takes precedence over cached colors.
- DSH and Pi resolve tool paths against the project. The archive name and
  displayed version stay at 6.2.3.1, with npm manifests using 6.2.3-1.
- Updated the separate FT1 review service and analysis. Raw export is disabled
  by default. See [FT1 migration notes](experiments/ft1/README.md) before deploying.
- Replace previous copies of the Windows installer and DSH archive, then verify
  them with the refreshed release checksums. B1_20yr and Godot archives are unchanged.

## 6.2.3.1 · 2026-12-16

- Added framework-agnostic OKLCH semantic UI/HUD `design_tokens` (`bg_canvas`,
  `bg_surface`, `border_muted`, `text_primary`, `text_muted`, `accent_primary`,
  `accent_secondary`, `signal_ok`, `signal_warn`, `signal_danger` — all meeting
  WCAG contrast floors while locking the character's hue family and non-neon
  chroma envelope), optional non-clobber brand-free W3C Design Tokens output
  (`tokens_out_path` / `overwrite_tokens`), per-process multi-character module
  `scope` + `rev` anchors across `vo_v6_conceive`, `vo_v6_recall_entity`,
  `vo_v6_spatial_prior`, `vo_v6_layer_step_recall`, and `vo_v6_reflect`, and a
  universal language-agnostic OKLab code-color drift & cross-scope bleed scanner
  (`code_paths` on `vo_v6_reflect`, parsing `#hex`, `0xhex`, `rgb/rgba`,
  `hsl/hsla`, engine `Color()`, and shader color `vec3/vec4`) across the MCP
  server (`v6/design_tokens.py`, `v6/visualocean_v6_mcp.py`) and all three host
  plugins (`dsh-visual-ocean`, `antigravity-visualocean`, `pi-visualocean`).
- Added host workspace I/O auto-allowance (`VISUALOCEAN_WORKSPACE_DIR`) across
  `v6.security`, `dsh-visual-ocean`, and `pi-visualocean` so `vo_v6_reflect` and
  `vo_v6_assemble` can inspect screenshots and write assembled scenes in the
  host's active workspace when `VISUALOCEAN_ROOT` differs from `process.cwd()`,
  while keeping explicit `VISUALOCEAN_ALLOWED_IO_DIR` allowlists strict.
- Added behind-the-scenes anti-brand-leakage guidance across MCP `conceive`
  notes and host plugin instructions so internal tool, bundle, and plugin names
  do not leak into user-facing titles, UI copy, or watermarks; also silenced
  `dsh-visual-ocean` system prompt injection completely (`""`) when standby or
  at `0%` strength for clean A/B baselines.
- Unified package, MCP server, companion web console (`v6/ui/visualocean_app.html`),
  and host plugin (`dsh-visual-ocean`, `pi-visualocean`, `antigravity-visualocean`)
  versions at `6.2.3.1`, and registered the 20-year adolescent growth bundle
  `B1_20yr_V6.2` (`docs/B1_20yr.md`, `2,391` entity prototypes, `24,000` spatial
  pairs, 100% L3 childhood retention across 360 dream-consolidated rounds) in
  `v6.install_bundle` and `docs/CHARACTERS.md`.

## 6.2.3 · 2026-12-14

- Upgraded all remaining 15 initial character profiles (`B2`–`B8`, `G1`–`G8`)
  to V6 via lossless 5-level developmental tree checkpointing (`ROOT_COLD` →
  `M_TRUNK`/`F_TRUNK` → Stage-8/9 branches → 120-month leaves) and delivered
  all 16 initial bundles (`B1_V6.2`–`B8_V6.2`, `G1_V6.2`–`G8_V6.2`) in the
  100% pickle-free pure-data format (`v6_safetensors_v1`, `< 100 MB` each,
  100% L1/L2 L3 cold-pool retention, zero L2/L3 dream pollution).
- Preserved the official `B1_V6.2` release archive and SHA-256 from `v6.2.2`
  byte-for-byte unchanged.
- Upgraded `python -m v6.install_bundle` (`visualocean-install-bundle`) with a
  source-pinned 16-bundle SHA-256 registry and `--list`, `--character <ID>`,
  `--all`, `--archive-dir`, and `--root` options while remaining 100% backward
  compatible with default `B1_V6.2` installs.
- Added [docs/CHARACTERS.md](docs/CHARACTERS.md) with bilingual aggregate
  training-medium and source-group provenance comparisons across all 16
  bundles, plus individual data cards (`docs/B2.md`–`docs/G8.md`).
- Expanded `tests/test_release.py` to cover the 16-bundle installer registry,
  shorthand resolution, multi-bundle installation, and documentation cards.

## 6.2.2 · 2026-12-13

- Updated the DeepSeek Harness plugin (`dsh-visual-ocean@6.2.2`) for DSH `0.2.2+`
  and `0.3.0-rc.1`: migrated HTTP mounting to `webServer.register({ kind: "prefix", path, handler })`
  with legacy fallback, added `systemPrompt.section()` support, updated native
  `sidebarRightTabs` guide registration and header-pill right-sidebar opening,
  and widened `@deepseek-ai/dsh-*` peer dependency ranges to `>=0.2.0-rc.1 <0.4.0-0`.
- Rewrote model-facing tool descriptions, system prompts, and console UI labels
  across the MCP server and host plugins to remove internal R&D jargon.
- Migrated V6 character bundles to a 100% pickle-free pure-data format
  (`v6_safetensors_v1`: `safetensors` + bounded `json.gz` for scene ocean,
  entity/spatial memory, and FP16 B-chain weights), eliminating arbitrary code
  execution on bundle load while keeping full `train_cli` training/feeding parity.
- Re-packaged the official `B1_V6.2` bundle in the pickle-free format with a new
  source-pinned SHA-256 (leaving `v6.2.1` release artifacts unchanged), and added
  `python -m v6.convert_bundle --allow-legacy-pickle` (`visualocean-convert-bundle`)
  for lossless local migration of trusted `6.2.1` `.pkl.gz`/`.pt` bundles.
- Hardened runtime boundaries: sanitized bundle-derived labels and hex palettes
  before entering agent context, added a per-session random token and
  `Sec-Fetch-Site` / CSP protections to the local companion console, enforced
  path/extension/symlink boundaries and `</script>` escaping in `vo_v6_reflect`
  and `vo_v6_assemble`, added zip-bomb and symlink checks to `install_bundle`,
  enforced PIL pixel limits, disabled `trust_remote_code` with optional HF
  revision pinning, and updated `torch_dtype` calls for `transformers`/`diffusers`
  forward compatibility.
- Documented separately downloaded model licenses in `THIRD_PARTY_NOTICES.md`
  (explicitly confirming `Depth-Anything-V2-Small-hf` is Apache-2.0), expanded
  provenance and privacy notes in `docs/B1.md`, added `ROADMAP.md` (with the
  complete 16 initial bundles scheduled for `v6.2.3`), and added `pip-audit` +
  Dependabot to CI.

## 6.2.1 · 2026-12-13

- Added a SHA-256-verified B1 installer, source and wheel quickstarts, data
  provenance, security guidance and license notices.
- Preserved the B1 weights and ocean files. The new manifest separates 24,638
  training pairs from 24,000 stored pairs.
- Fixed LF checkout for the five frozen modules, initial model loading,
  missing wheel resources, package entry points and UTF-8 stdio.
- Fixed image extraction for training and incremental feeding. New input IDs
  use hashes instead of filenames. Existing nonempty output bundles are protected.
- Aligned MCP assembly parameters, role selection, host paths and the full
  nine-tool integration suite. Restricted the companion console to loopback.

This repository starts with a new source snapshot. Historical experiment
logs, raw corpora, legacy distribution archives and the old V5 DSH plugin
are excluded.
