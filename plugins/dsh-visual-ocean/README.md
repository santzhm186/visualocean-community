# 忆海 VisualOcean 6.4.0 · DeepSeek Harness

该插件连接本机 Python MCP 服务，兼容 DeepSeek Harness `0.2.x` 与 `0.3.x`。先按[主项目说明](../../README.md)安装运行依赖和可信角色包，运行 `python -m v6.quickstart_probe` 验证召回。脚本需要 PowerShell 7、npm 和 DeepSeek Harness。安装时使用 DSH 的 `desktop` 配置。

在仓库根目录运行。第一条命令仅检查 Python 和源码路径，第二条才安装插件。

```powershell
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1 -CheckOnly
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1
```

脚本默认使用仓库的 `.venv/Scripts/python.exe`（Windows）或 `.venv/bin/python`（macOS、Linux）。使用其他环境时传入 `-PythonPath` 和解释器绝对路径。如果找不到宿主命令，可将 `DSH_CLI` 设为 `dsh` 可执行文件路径。

安装成功后，脚本会把仓库目录和 Python 路径保存到 `~/.visualocean/dsh.json`。自定义 `VISUALOCEAN_DATA_DIR` 时，请确保安装和启动宿主使用同一目录。路径配置不会写入 npm 压缩包。宿主中的 `alpha11Root` 和 `pythonPath` 配置优先，其次为 `VISUALOCEAN_ROOT` 和 `VISUALOCEAN_PYTHON` 环境变量，再其次为保存的路径。仓库搬迁后请重新配置。

发布版号和下载文件名均为 `6.4.0`，npm 包版本为 `6.4.0`（含 7 档 V6.4 创作者引擎侧栏与 `vo_v6_decompose_archetype` 等 8 个原生创作工具）。安装脚本会检查本地压缩包的名称和版本，旧包会自动重新打包。如修改过插件源码，传 `-Repack` 强制重建。

原生工具相对路径按当前会话的工作区解析。无会话信息的 HTTP 请求按宿主启动目录解析，建议传入绝对路径。显式设置 `VISUALOCEAN_ALLOWED_IO_DIR` 可将读写范围限定在指定目录。

重启 DeepSeek Harness，打开「忆海」侧栏，选择已安装的角色包并点击「测试脉冲」。`vo_v6_list_characters` 可列出可用角色。`vo_v6_conceive` 默认返回精简提示。需要多模块装配时传 `compact=false` 获取 `interface_schema`、`scene_params` 和 `v6_blueprint`。宿主的 `/visual-ocean/mcp` 路由会转发本地工具调用，请仅在可信本地环境中使用。
