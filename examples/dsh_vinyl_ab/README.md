# VisualOcean v6.2.2 × DeepSeek Harness 0.3 — Vinyl Record Player A/B Experiment

This directory archives the real, unedited A/B deliverables, visual comparisons, token telemetry, and full thinking traces featured in the VisualOcean v6.2.2 DeepSeek Harness demo video.

## Experiment Setup
- **Host & Model**: Official DeepSeek Harness `0.3.0-rc.1` · `deepseek-account / deepseek-flash`
- **Plugin & Memory Bundle**: `dsh-visual-ocean@6.2.2` · Public community bundle `B1_V6.2` (`v6_safetensors_v1`, pickle-free)
- **Identical Prompt (Zero Style Words)**:
  > `在当前目录写 index.html，做一个网页版黑胶唱片播放器，带唱片转动、唱臂切换、音量旋钮、曲目列表与实时频谱。`
- **OFF Arm (`./vinyl_off/index.html`)**: VisualOcean dormant (`0%`, `vo_call_count = 0`), `58.9 KB` · `1,497 lines` · `0` JS errors · `28 steps` · `2.72M` total tokens (`161.2k` in Steps 1–4).
- **ON Arm (`./vinyl_on/index.html`)**: VisualOcean `B1_V6.2` (`85%`, auto-called `vo_v6_conceive` once on Step 1, `2,092 chars ≈ 700 tokens`), `91.7 KB` · `2,950 lines` · `0` JS errors · `61 steps` · `9.03M` total tokens (`140.1k` in Steps 1–4 — **13.1% fewer** during first-draft aesthetic lock-in; `98.4%` occurred in Steps 5–61 after a Windows drive ACL block on `pwsh` plus an extra `code-standards` skill).

## Visual Comparison (`1920×1080` Real Chrome Renders)

![1080p Side-by-Side Comparison](./report_assets/01_ab_overview_1080p.jpg)

![Mechanism & Raw CoT Comparison](./report_assets/04_mechanism_palette_cot.jpg)

![Phase-Split Token Telemetry & Memory Dialogue](./report_assets/05_telemetry_breakdown.jpg)

## Archive Contents
- [`EXPERIMENT_REPORT.md`](./EXPERIMENT_REPORT.md) — Full illustrated Chinese experiment report (all 5 exhibits, exact telemetry, 6 honest caveats, and upcoming fair benchmark protocol)
- [`vinyl_off/index.html`](./vinyl_off/index.html) & [`vinyl_on/index.html`](./vinyl_on/index.html) — Open either single-file HTML directly in any browser (zero external dependencies, built-in Web Audio synth)
- [`vinyl_off/thinking_dump.txt`](./vinyl_off/thinking_dump.txt) & [`vinyl_on/thinking_dump.txt`](./vinyl_on/thinking_dump.txt) — Complete sanitized raw CoT dumps (`63K` vs `200K` chars)
- [`compare_summary.json`](./compare_summary.json) — Automated Chrome render & tool-call audit summary

*Note: Local filesystem usernames in trace logs have been replaced with `<USER_HOME>` / `<WORKSPACE>`. HTML deliverables are byte-for-byte identical to the real run outputs.*
