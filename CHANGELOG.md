# Changelog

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
