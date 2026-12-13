# Changelog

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
