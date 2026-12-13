# Security and privacy

Security fixes target the latest 6.2 release. Please report suspected issues
privately to the repository owner. Use **Security → Report a vulnerability** when
available, or ask the maintainer for a private contact channel without posting
sensitive details. Include the affected version, platform, impact and a minimal
reproduction with synthetic data. Never post private photos, credentials or full
local logs in public issues.

## Trust boundaries

- Only install character bundles from a trusted publisher. The two compressed
  ocean files contain Python pickle data, which can run code during loading.
  The official installer pins the SHA-256 of the entire B1 release archive
  before extracting it. An arbitrary local bundle is not verified by that installer.
  Checking the five frozen Python modules does not authenticate a bundle.
- Run the local console on loopback only. It has no login. Do not forward the
  port or expose it through a public proxy. The MCP tools operate with the
  privileges of the local process. Review file paths and generated JavaScript
  before opening, assembling or probing untrusted content.
- Settings and recent events under `~/.visualocean` may include query terms,
  character names and scene metadata. Use `VISUALOCEAN_DATA_DIR` for isolation.
  Keep installed bundles, model caches and local training material out of Git.
- First use may download model files from Hugging Face. For offline use, prefetch
  the models required by the tools you plan to use and set `HF_HUB_OFFLINE=1`.
  An agent host may send tool results to its own model provider.
- The B1 archive excludes raw training images. This is not a guarantee of
  anonymization. Obtain appropriate permissions before training on sensitive data
  or distributing a derived bundle.

## 中文

发现安全问题时，请通过 GitHub 的私密漏洞报告入口联系维护者。入口不可用时，
可先询问私下联系方式。请勿在公开 Issue 中上传密钥、私人图片、完整日志或漏洞细节。

角色包包含 Python pickle 文件，加载时可能执行代码。仅安装可信来源的包。
官方安装器会在解压前比对 B1 压缩包的 SHA-256。五个核心文件的校验不涵盖角色包。
本地控制台没有登录机制，请勿把端口转发到公网。MCP 工具以当前用户权限运行。
本机事件记录可能包含查询内容。可通过 `VISUALOCEAN_DATA_DIR` 隔离运行记录。
