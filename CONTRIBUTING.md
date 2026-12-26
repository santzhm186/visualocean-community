# Contributing to VisualOcean

Use an issue for a reproducible bug or a proposed change. Include the OS,
Python version, installation method and the smallest input that reproduces
the behavior. For security concerns see [SECURITY.md](SECURITY.md).

## Development

Use a source checkout with Python 3.12. Run commands in the project root
with the virtual environment active.

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests/test_release.py tests/test_v62_service.py tests/test_train_cli.py tests/test_distribution_boundary.py
python -m v4_train.test_v4_smoke
node --test plugins/dsh-visual-ocean/test/runtime.test.mjs
```

The first three Python test modules require no downloaded model or character.
The extended suite, `python -m pytest -ra`, includes local Chromium and Node
render tests. The legacy live V5 test needs the V5 character collection
including G7 and is skipped on a V6-only installation.

### B1 integration

Install the official bundle as described in the [README](README.md).
For full coverage, provide Node, Chrome, Edge or Chromium and the model
downloads for text and image queries. Set `CHROME_PATH` if browser detection
fails. The full suite can download additional model weights on first use.

```bash
python -m v6.quickstart_probe --character B1_V6.2
python -m v6.verify_v62_streaming_mcp --character B1_V6.2
```

### Optional ingestion smoke test

The fixture generator creates eight training images and two feed images from
mathematical shapes. Use an empty output directory for each run. The commands
below use a CUDA-enabled environment. They verify the data path with short
training runs and do not measure output quality.

```bash
python -m pip install -r requirements-ingest.txt
python tests/make_training_fixtures.py outputs/fixtures
python -m v6.train_cli train --images-dir outputs/fixtures/train --out-name SyntheticDemo --cold-ratio 0 --medium game_virtual --steps 12 --batch-size 4 --parse-batch-size 1 --marigold-res 256 --sparse-grid 6 --max-entities 16 --device cuda
python -m v6.train_cli feed --base-bundle SyntheticDemo --images-dir outputs/fixtures/feed --out-name SyntheticFed --medium game_virtual --passes 2 --steps 5 --parse-batch-size 1 --device cuda
python -m v6.quickstart_probe --character SyntheticFed --entity house
```

## Integrating a renderer

Check the subject and target labels from `vo_v6_spatial_prior` before choosing a
position. Its offsets use the subject as a reference. The compact camera field
`camera.fov` and full `camera_3d.fov_x_deg` are horizontal angles in degrees.
Three.js expects a vertical angle. For a positive viewport size use the following.

```js
const aspect = width / height;
const horizontal = response.camera.fov * Math.PI / 180;
const fovY = 2 * Math.atan(Math.tan(horizontal / 2) / aspect) * 180 / Math.PI;
```

## Building a Windows package

Use a clean checkout. The packager selects tracked paths and copies their current
contents, including local edits. Review the staged list before building. When Git
metadata is unavailable, build only from a clean source archive. Keep local notes,
training configurations, checkpoints and credentials outside release directories.
Check the extracted package and each component's notices before distribution.

## Pull requests

- Describe the behavior change and report which tests you ran. Add a regression
  test for fixes. Leave the five frozen files and their hashes intact unless
  the change explicitly addresses compatibility with earlier bundles.
- For console changes use the [UI build guide](v6/ui_build/README.md).
  Include the rebuilt HTML and update third-party notices for new dependencies.
- Do not commit datasets, checkpoints, local MCP configuration, logs, secrets or
  host profiles. Include source and license information for contributed assets.

## 中文

请在 Issue 中说明环境、版本、安装方式和最小复现步骤。提交修复时请附测试结果。
上方分别列出离线测试、B1 完整验证和合成图片训练示例。请勿提交个人路径、原始素材、
密钥、角色权重或本地日志。提交第三方内容时请注明来源和许可。
