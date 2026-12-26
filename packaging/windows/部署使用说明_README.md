# 忆海 · VisualOcean V6.4.0 Windows 一键本地 MCP 部署包

> **两步极速接入：第一步一键装好纯 CPU 本地 MCP 服务与 7 档控制台；第二步一键可选挂载到 DeepSeek Harness / Cursor / Antigravity / 通用 MCP 客户端。提供「带记忆完整版」与「不带记忆轻量版（Lite）」两种包，记忆包也可单独按需下载。**

---

## 一、两个版本怎么选？

| 发行包 | 体积 | 适合人群 |
|---|---|---|
| **`VisualOcean-6.4.0-Windows-OneClick-B1_27yr_V6.4.zip`**（带记忆完整版） | ~1.36 GB | 一步到位：内置 27 岁七眼完全体 `B1_27yr_V6.4`（103.6 万次印象 · 168.9 万七眼节点），解压即用 |
| **`VisualOcean-6.4.0-Windows-OneClick-Lite.zip`**（不带记忆轻量版） | ~1 MB | 只装本地 MCP 服务与全部平台插件，之后用包内脚本按需下载或导入任意记忆包（`B1_27yr_V6.4` / `B1_20yr_V6.2` / 16 个 10 岁角色包） |
| **`B1_27yr_V6.4.zip`**（独立记忆包） | ~1.33 GB | 单独下载，配合 `按需下载其他16角色包.bat` 或 `python -m v6.install_bundle --character B1_27yr --archive ...` 校验导入 |

---

## 二、两步上手

1. **解压到固定目录**（如 `D:\VisualOcean-6.4.0`，支持中文与空格路径，**不要在压缩包预览窗口里直接双击**）。确保已安装 **Python 3.10 ~ 3.14**（推荐 3.12：`winget install -e --id Python.Python.3.12`）。
2. **双击 `一键部署_Windows.bat`**，脚本会自动完成：
   - **Step 1（装好本地纯 CPU MCP 服务）**：创建 `.venv`、自动测速切换国内镜像（保留 TLS 校验与 pip 隔离）、安装轻量 CPU PyTorch 与依赖、自检 10 大 MCP 工具与冻结核心，并生成共享配置；
   - **Step 2（一键可选部署平台配置）**：自动探测本机已装的 **DeepSeek Harness / Cursor / Antigravity**，由你勾选要挂载哪些平台（写入前自动备份原配置文件，绝不覆盖其他 MCP 服务）：
     - **DeepSeek Harness**：离线安装 `dsh-visual-ocean-6.4.0.tgz` 原生插件（含 7 档侧栏星仪与 8 大原生创作工具）；
     - **Cursor**：安全合并写入 `~/.cursor/mcp.json`（自带 `VISUALOCEAN_HIDE_APP_TOOLS: "1"`）并导出规则文件 `generated_configs/cursor_visualocean.mdc`；
     - **Antigravity**：部署 `6.4.0` 插件到 `~/.gemini/config/plugins/visualocean`；
     - **其他 MCP 客户端（Claude Code / Codex / Windsurf 等）**：直接复制 `generated_configs/mcp_servers.json` 或 `cursor_mcp.json`。

---

## 三、日常控制与 7 档 V6.4 创作模式

- **`启动本地控制台.bat`**：打开本机浏览器控制台（`http://127.0.0.1:17890`），所有平台共享同一套实时设置——一键启停、切换角色包、调节 `0–100%` 干涉强度、HDR 光比，以及 **7 档 V6.4 模式**：
  - `OFF`（关闭对照）· `STD`（六步前向观众下限）· `PRO`（六步创作者自审 + 纯分数退步刹车）· `ProMAX`（100% · 七眼 SAM2 拆件 + 自发游戏 HUD）· `ProMAAAAAAX`（100% · 局部微距 + 三频段频率谱 + 弹性门禁）· `No Mercy`（100% · 用户授权硬规则最多 6 轮死磕通关）· `AUTO`（自动）。
- **`一键配置平台MCP.bat`**：以后新装了 Cursor / DeepSeek Harness / Antigravity，随时双击重跑平台勾选，无需重装 Python。
- **`按需下载其他16角色包.bat`**：在线下载或本地 ZIP 校验导入全部 18 个官方记忆包（`B1_27yr_V6.4`、`B1_20yr_V6.2`、`B1`–`B8`、`G1`–`G8`）。
- **`卸载DSH插件.bat`**：一键移除 DeepSeek Harness 插件映射（不会删除角色包）。

---

## 四、进阶命令行参数

```powershell
# 全自动非交互部署并同时配置 DeepSeek Harness + Cursor
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -Targets dsh,cursor -NonInteractive

# 强制国内镜像源（阿里/清华 PyPI + 南大 CPU Torch + hf-mirror.com）
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -MirrorMode cn

# 只装本地 MCP 服务，不改动任何平台配置
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -Targets none -NonInteractive
```
