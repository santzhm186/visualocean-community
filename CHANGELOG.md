# Changelog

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
