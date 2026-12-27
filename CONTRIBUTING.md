# Contributing to VisualOcean

Use an issue for a reproducible bug or a proposed change. Include the operating system, Python version, installation method, and the smallest input that reproduces the behavior. For security concerns see [SECURITY.md](SECURITY.md).

## Development

Use a source checkout with Python 3.12. Run commands in the project root with the virtual environment active.

~~~bash
python -m pip install -e ".[test]"
python -m pytest -q tests/test_v62_service.py tests/test_distribution_boundary.py
node --test plugins/dsh-visual-ocean/test/runtime.test.mjs
~~~

The listed tests do not require a downloaded model or visual configuration. The extended suite may use local browser and Node rendering tools. Some checks require additional model downloads.

### Local integration

Install a trusted visual configuration as described in the [README](README.md). The following commands exercise the local service and MCP path.

~~~bash
python -m v6.quickstart_probe --character B1_V6.2
python -m v6.verify_v62_streaming_mcp --character B1_V6.2
~~~

The command option name is retained for compatibility. Public documentation calls the selected item a visual configuration.

## Integrating a renderer

Check the subject and target labels from vo_v6_spatial_prior before choosing a position. Its offsets use the subject as a reference. The compact camera field camera.fov and full camera_3d.fov_x_deg are horizontal angles in degrees. Three.js expects a vertical angle.

~~~js
const aspect = width / height;
const horizontal = response.camera.fov * Math.PI / 180;
const fovY = 2 * Math.atan(Math.tan(horizontal / 2) / aspect) * 180 / Math.PI;
~~~

## Building a Windows package

Use a clean checkout. The packager selects tracked paths and copies their current contents, including local edits. Review the staged list before building. When Git metadata is unavailable, build only from a clean source archive. Keep local notes, private configurations, checkpoints, and credentials outside release directories. Check the extracted package and each component notice before distribution.

## Pull requests

- Describe the behavior change and report which tests you ran. Add a regression test for fixes.
- Preserve the runtime compatibility files and their hashes unless the change explicitly addresses compatibility.
- For console changes, follow the [UI build guide](v6/ui_build/README.md). Include rebuilt HTML and update third-party notices for new dependencies.
- Do not commit datasets, checkpoints, local MCP configuration, logs, secrets, or private visual configurations. Include source and license information for contributed assets.

## ����˵��

�ύ Issue ʱ��˵��ϵͳ��Python �汾����װ��ʽ����С�������롣��ȫ������ͨ��˽���������棬��Ҫ�����ϴ���Կ��˽��ͼƬ��������־��

�ύ����ǰ��ȷ�Ϲ����ĵ�������ѵ��������������ȡ�˽���زġ�˽�����á�ƾ�ݻ��ڲ��з���������ʲ���ע����Դ�����ɡ�

