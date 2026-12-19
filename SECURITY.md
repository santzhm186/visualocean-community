# Security and privacy

Security fixes target the latest 6.2 release. Please report suspected issues
privately to the repository owner. Use **Security → Report a vulnerability** when
available, or ask the maintainer for a private contact channel without posting
sensitive details. Include the affected version, platform, impact and a minimal
reproduction with synthetic data. Never post private photos, credentials or full
local logs in public issues.

## December 19 maintenance update

Re-download the Windows and DSH archives from the revised 6.2.3.1 release and
check the current SHA256SUMS.txt. For official package indexes only, select
`-MirrorMode official`. Installer dependency versions still follow the ranges
in requirements.txt. Verify the provenance of any separate model mirror you use.

The independent FT1 experiment service is outside the runtime package.
Deployments should update the service, rotate prior export credentials, and
use fresh private trial assignments for new reviews. See experiments/ft1/README.md.

## Trust boundaries

- **Pickle-free bundle format (`6.2.2+`)**: Portable V6 character bundles store
  all ocean structures and neural weights as pure data (`safetensors` +
  size-bounded `json.gz`), eliminating arbitrary code execution via `pickle` or
  `torch.load` on bundle load. Legacy `6.2.1` `.pkl.gz` bundles are refused by
  default. Only run `python -m v6.convert_bundle --allow-legacy-pickle` on a
  local legacy bundle you explicitly trust.
- **Verified archive installation**: `v6.install_bundle` pins the release archive
  SHA-256 in source code, verifies the full archive before extraction, rejects
  symlinks and path traversal entries, and enforces bounded per-member and total
  extracted byte limits.
- **Local companion console (`127.0.0.1:17890`)**: The HTTP console binds strictly
  to loopback (`127.0.0.1`), enforces `Host`, `Origin`, and `Sec-Fetch-Site`
  checks against CSRF and DNS rebinding, sets `X-Frame-Options: DENY` and a
  strict CSP, and requires a per-session random token (`X-VisualOcean-Token`) on
  API calls. Do not forward the port or expose it through a public proxy.
- **Indirect prompt injection & file boundaries**: Bundle-derived labels and
  palettes are sanitized (character allowlist, length cap, `#RRGGBB` hex check)
  before entering agent context. `vo_v6_reflect` and `vo_v6_assemble` validate
  file extensions, reject symlinks, escape `</script>` tags in assembled HTML,
  enforce PIL pixel limits against decompression bombs, and restrict file I/O to
  allowed roots (default: current working directory, host workspace
  `VISUALOCEAN_WORKSPACE_DIR` when passed by a host plugin, `VISUALOCEAN_ROOT`,
  and temp dir; strictly override with `VISUALOCEAN_ALLOWED_IO_DIR`).
- **Model downloads & telemetry**: External Hugging Face weights are loaded with
  `trust_remote_code=False` and support pinned commit revisions via
  `VISUALOCEAN_HF_REVISION_*`. Settings and recent events under `~/.visualocean`
  may include query terms and scene metadata; use `VISUALOCEAN_DATA_DIR` for
  isolation. Keep bundles, model caches and local training data out of Git.

## 中文

12 月 19 日重新发布了 6.2.3.1 的 Windows 一键包与 DSH 插件。请重新下载并核对最新
`SHA256SUMS.txt`。如需限定官方安装源，请指定 `-MirrorMode official`。运行依赖仍按
`requirements.txt` 的版本范围解析。FT1 独立服务须单独更新和更换旧凭据。新一轮盲评应
重新随机分配题目并私下保管分组映射，参见 `experiments/ft1/README.md`。

发现安全问题时，请通过 GitHub 的私密漏洞报告入口联系维护者。入口不可用时，
可先询问私下联系方式。请勿在公开 Issue 中上传密钥、私人图片、完整日志或漏洞细节。

- **无 `pickle` 纯数据角色包（`6.2.2+`）**：角色包全面采用 `safetensors` + 限大小
  `json.gz` 纯数据格式，默认拒绝加载旧版 `.pkl.gz` 角色包，彻底避免加载期任意代码执行。
  仅在明确信任本地旧包时，使用 `python -m v6.convert_bundle --allow-legacy-pickle`
  执行一次性迁移。
- **安装校验**：`v6.install_bundle` 在源码内写死官方压缩包 SHA-256，解压前全量校验，
  并拦截路径穿越、符号链接和解压炸弹。
- **本地控制台**：仅绑定 `127.0.0.1`，校验 `Host` / `Origin` / `Sec-Fetch-Site` 并要求
  每次启动随机生成的会话令牌（`X-VisualOcean-Token`）。请勿把端口转发到公网。
- **工具输入输出防护**：返回给代理上下文的实体标签和色板会经过白名单与长度清洗，缓解间接
  提示注入；`vo_v6_reflect` 与 `vo_v6_assemble` 限制文件后缀、符号链接与读写目录边界
  （默认允许当前工作目录、宿主插件传入的 `VISUALOCEAN_WORKSPACE_DIR`、`VISUALOCEAN_ROOT`
  与系统临时目录；可通过 `VISUALOCEAN_ALLOWED_IO_DIR` 显式收紧），并启用 PIL 解压炸弹像素上限与
  `</script>` 转义。
- **模型与运行目录**：外部模型加载始终禁用 `trust_remote_code`，支持通过
  `VISUALOCEAN_HF_REVISION_*` 固定 commit 版本。可通过 `VISUALOCEAN_DATA_DIR` 隔离运行记录。
