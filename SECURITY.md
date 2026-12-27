# Security and privacy

Security fixes target the current community release. Please report suspected issues
privately to the repository owner. Use **Security �� Report a vulnerability** when
available, or ask the maintainer for a private contact channel without posting
sensitive details. Include the affected version, platform, impact and a minimal
reproduction with synthetic data. Never post private photos, credentials or full
local logs in public issues.

## Downloads

Use the [release page](https://github.com/santzhm186/visualocean-community/releases) and compare downloaded archives with the matching `SHA256SUMS.txt`. For official package indexes only, select `-MirrorMode official`. Verify the source of any separate model mirror you use.

## Trust boundaries

- **Pickle-free bundle format (`6.2.2+`)**: Portable V6 visual configuration bundles store
  all visual structures and neural weights as pure data (`safetensors` +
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
  palettes are sanitized (visual-configuration label allowlist, length cap, `#RRGGBB` hex check)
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

## ����

���[����ҳ](https://github.com/santzhm186/visualocean-community/releases)���أ�ʹ�ö�Ӧ�汾�� `SHA256SUMS.txt` �˶��ļ��������޶��ٷ���װԴ����ָ�� `-MirrorMode official`����������ģ�;���ʱ������ȷ����Դ��

���ְ�ȫ����ʱ����ͨ�� GitHub ��˽��©�����������ϵά���ߡ���ڲ�����ʱ��
����ѯ��˽����ϵ��ʽ�������ڹ��� Issue ���ϴ���Կ��˽��ͼƬ��������־��©��ϸ�ڡ�

- **�� `pickle` �������Ӿ����ã�`6.2.2+`��**���Ӿ�����ȫ����� `safetensors` + �޴�С
  `json.gz` �����ݸ�ʽ��Ĭ�Ͼܾ����ؾɰ� `.pkl.gz` �Ӿ����ã����ױ���������������ִ�С�
  ������ȷ���α��ؾɰ�ʱ��ʹ�� `python -m v6.convert_bundle --allow-legacy-pickle`
  ִ��һ����Ǩ�ơ�
- **��װУ��**��`v6.install_bundle` ��Դ����д���ٷ�ѹ���� SHA-256����ѹǰȫ��У�飬
  ������·����Խ���������Ӻͽ�ѹը����
- **���ؿ���̨**������ `127.0.0.1`��У�� `Host` / `Origin` / `Sec-Fetch-Site` ��Ҫ��
  ÿ������������ɵĻỰ���ƣ�`X-VisualOcean-Token`��������Ѷ˿�ת����������
- **���������������**�����ظ����������ĵ�ʵ���ǩ��ɫ��ᾭ���������볤����ϴ��������
  ��ʾע�룻`vo_v6_reflect` �� `vo_v6_assemble` �����ļ���׺�������������дĿ¼�߽�
  ��Ĭ��������ǰ����Ŀ¼�������������� `VISUALOCEAN_WORKSPACE_DIR`��`VISUALOCEAN_ROOT`
  ��ϵͳ��ʱĿ¼����ͨ�� `VISUALOCEAN_ALLOWED_IO_DIR` ��ʽ�ս����������� PIL ��ѹը������������
  `</script>` ת�塣
- **ģ��������Ŀ¼**���ⲿģ�ͼ���ʼ�ս��� `trust_remote_code`��֧��ͨ��
  `VISUALOCEAN_HF_REVISION_*` �̶� commit �汾����ͨ�� `VISUALOCEAN_DATA_DIR` �������м�¼��

