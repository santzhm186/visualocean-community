## Public documentation scope

- Simplified public documentation to describe runtime capabilities and high-level profile development only.
- Removed public training commands, parameter guidance, data composition notes and experiment walkthroughs.
- Training and exploratory implementation remain in the private research repository.

# Changelog

## Unreleased

- Streamlined setup instructions and profile selection. The default source install uses the smaller B1 profile. The public examples are illustrative only.
- Retired historical experiment reports, the FT1 review service and standalone training pipelines from the community checkout. Public releases now provide prebuilt profiles. Training commands remain private.
- Removed unused training thresholds from the V6.4 reader. Windows builds from Git checkouts now exclude untracked files.
- Existing download archives, checksums and tags are unchanged.

## [6.4.0](https://github.com/santzhm186/visualocean-community/releases/tag/v6.4.0) · 2026-12-26

- Added the native [B1 at 27 profile](docs/B1_27yr.md), six-step scene planning, local critique and revisions, and checks for completed sessions.
- Added seven modes in the local console and MCP integration. Extended scene, screenshot and HUD review.
- Updated the DeepSeek Harness, Antigravity and Pi integrations, added Cursor support and released full and Lite Windows installers.

## [6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1) · 2026-12-16

- Added [B1 at 20](docs/B1_20yr.md), updated rendering guidance and improved host integration.
- Reissued Windows and DSH packages on December 19 with installer and dependency updates. Verify downloads against the corresponding checksums. Operators of the separate legacy FT1 service should update their deployments and rotate old export credentials.

## [6.2.3](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3) · 2026-12-14

- Published the [16 initial profiles](docs/CHARACTERS.md) and profile selection in the installer.

## [6.2.2](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2) · 2026-12-13

- Introduced the portable data-only format, verified installation and local console protections. See [security and migration guidance](SECURITY.md) before converting older bundles.

## [6.2.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.1) · 2026-12-13

- Early community release. Its legacy pickle bundles require explicit conversion from a trusted source.
