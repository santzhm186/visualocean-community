# 忆海 VisualOcean for DeepSeek Harness

这个插件连接本机的 VisualOcean MCP 服务，兼容 DeepSeek Harness 0.2.x 和 0.3.x。当前公开版本属于技术验证版，建议先按[主项目说明](../../README.md#quickstart-zh)从源码部署并完成本地查询检查。

插件脚本需要 PowerShell 7、npm 和 DeepSeek Harness。请在仓库根目录运行：

~~~powershell
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1 -CheckOnly
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1
~~~

脚本默认使用仓库的 Python 虚拟环境。Windows 使用 .venv/Scripts/python.exe，macOS 和 Linux 使用 .venv/bin/python。需要指定其他解释器时使用 -PythonPath。也可以通过 DSH_CLI 指定 dsh 可执行文件。

安装完成后，脚本会把仓库路径保存到 ~/.visualocean/dsh.json。自定义 VISUALOCEAN_DATA_DIR 时，请保证安装脚本和运行服务使用同一目录。旧版配置中的 alpha11Root 和 pythonPath 会迁移为 VISUALOCEAN_ROOT 和 VISUALOCEAN_PYTHON。

插件只负责连接和转发本机工具调用。它不会替代模型，也不承诺生成结果。DeepSeek Harness 中打开“忆海”侧栏后，可以使用 vo_v6_list_characters 查看已安装的视觉配置，使用 vo_v6_conceive 获取结构化视觉指导。多模块项目需要完整接口信息时，可以传 compact=false 获取 interface_schema 和 scene_params。

请仅在可信本机环境中使用 /visual-ocean/mcp 路由，并按 SECURITY.md 限制可读写目录。
