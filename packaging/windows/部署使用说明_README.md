# 忆海 · VisualOcean V6.2.3.1 Windows 一键外挂审美插件包

> **内置 20 岁成长版角色库 `B1_20yr_V6.2`（山野逐风 · 学院派文艺游戏佬）+ DeepSeek Harness 原生插件、MCP 服务与 7 大创作工具**

本部署包专为 Windows 10 / 11 设计：纯 CPU 本地运行（零显卡显存占用，不与本地大模型、Godot 或浏览器 WebGL 争抢显存），100% 零原图、零 `pickle` 纯数据格式（`safetensors` + 受限 `json.gz`），预打包了 `dsh-visual-ocean@6.2.3.1` 离线安装包（**无需在本机安装 Node.js 或 npm**）。

---

## 一、三步极速上手

1. **解压到固定目录**
   将整个压缩包完整解压到一个不会随意移动的文件夹（例如 `D:\VisualOcean-6.2.3.1`，支持中文与空格路径，**切勿直接在压缩软件预览窗口内双击**）。
2. **前置条件检查**
   - 已安装 **Python 3.10 ~ 3.14**（推荐 Python 3.12+，已实测兼容 Python 3.14 + CPU PyTorch；若尚未安装，可在终端执行 `winget install -e --id Python.Python.3.12`）。
   - 已安装 **DeepSeek Harness** 桌面版（兼容 `0.2.x` 与 `0.3.x`）。
3. **双击 `一键部署_Windows.bat`**
   脚本将全自动完成：
   - 检测系统 Python 并创建独立 `.venv` 虚拟环境；
   - 自动测速并在需要时启用国内镜像加速（阿里/清华 PyPI + 南大 CPU PyTorch + `hf-mirror.com`），隔离本机 pip 配置，保留 TLS 证书校验。自动模式可切换备用镜像，官方模式仅使用官方源；
   - 在独立临时目录完成自检，备份已有配置后默认激活内置角色库 **`B1_20yr_V6.2`**（干涉强度默认 `60%`，光比模式 `auto`）；
   - 向 DeepSeek Harness (`desktop` 配置) 一键挂载 `dsh-visual-ocean-6.2.3.1.tgz` 原生插件、侧栏星仪控制台与 7 个视觉记忆工具；
   - 跑通 MCP JSON-RPC 握手自检，并预缓存 SigLIP2 语义编码器（约 1.5 GB，缓存一次后即可完全离线秒开）。

部署完成后，**重启 DeepSeek Harness** 即可在界面左/右侧栏与对话顶栏看到 **「忆海」** 状态胶囊与深海星仪面板！

---

## 二、包内核心组件说明

### 1. 预置角色库：`B1_20yr_V6.2`（山野逐风 · 20 岁成长版）
- 在 10 岁封存版 `B1_V6.2`（1,458 个早期封存 L3 实体原型，100% 保留）基础上，跨越 **11–20 岁共 360 轮成长与双向睡眠做梦巩固**（累计 **208,306** 次视觉/文本生命周期印记）。
- 包含 **2,391 个物体材质原型**、**24,000 组多峰三维空间位置关系**（480 万次空间观测）以及 **35.39 MB FP16 统一记忆推理网络**。
- 审美特质：约 40% 日常实景扎根（通勤、校园、图书馆、雨夜街角便利店、羽毛球馆木地板光束、台球厅绿呢灯影），偏爱高锐度光学写实（玻璃/金属/水渍反射），融合院线与文艺影像、少年漫及 RPG/ACT/FPS/RTS 游戏经验。

### 2. DeepSeek Harness 原生插件与 MCP 工具集（`6.2.3.1`）
安装后在 DeepSeek Harness 中同时挂载 **可视化侧栏面板**、**HTTP/Stdio MCP 路由 (`/visual-ocean/mcp`)**、**工作流 Skill** 以及 **7 个原生创作工具**（底层 MCP 服务共注册 9 个工具：包含下表 7 个创作工具 + 2 个界面状态控制工具 `vo_v6_open_console` / `vo_v6_app_control`）：

| 工具名 | 用途 |
|---|---|
| `vo_v6_list_characters` | 列出已安装的角色包与当前开关、激活角色、干涉强度（0–100%）、HDR 光比设置 |
| `vo_v6_conceive` | 设计开局构思：传入客观任务描述，返回角色专属色板、可读高对比 UI/HUD 语义色 `design_tokens`、作用域版本锚点 `rev`、明暗光比、镜头视场角与核心实体材质提示（支持 `scope` 多模块隔离与 `tokens_out_path` 标准 W3C token 文件导出） |
| `vo_v6_recall_entity` | 按需查询特定物体/材质的配色、粗糙度（Roughness）、金属度（Metallic）与自发光（Emissive） |
| `vo_v6_spatial_prior` | 查询两个物体在 3D 空间中的经验相对位置多峰分布与防穿模间距 |
| `vo_v6_layer_step_recall` | 分层/分阶段编写代码时，根据已完成层补充下一层不重复的视觉细节 |
| `vo_v6_assemble` | 可选多模块 HTML 装配器（配合 `vo_v6_conceive(compact=false)` 使用） |
| `vo_v6_reflect` | 渲染截图与代码色值回看：在 CPU 上对照角色记忆评估单视图截图（`image_path`），并/或在 OKLab 空间扫描源码目录（`code_paths`）检测偏离色板的默认霓虹色与跨作用域串色，给出非强迫改进建议 |

#### `6.2.3.1` 专项升级说明
- **通用跨框架语义配色 `design_tokens` + 多模块作用域 `scope/rev` + 通用代码色差扫描**：`vo_v6_conceive` 自动在 OKLCH 空间衍生满足可读对比度的前景文字、双强调色与状态信号色 `design_tokens`（解决暗调场景画 UI/HUD 时缺少高亮可读色而滑回默认青橙的问题），同一服务进程中的创作工具支持按 `scope` 绑定模块角色与 `rev` 变更提示，`vo_v6_reflect(code_paths=...)` 支持跨前端/引擎/着色器通用色差校验。
- **宿主工作区安全读写自适应**：自动放行当前项目工作目录（`VISUALOCEAN_WORKSPACE_DIR`），跨盘符项目调用 `vo_v6_reflect` 检查渲染截图不再受限。
- **严禁品牌名泄漏 & 0% 纯净静默**：确保“忆海 / VisualOcean / 角色包 ID”绝不混入用户作品标题或 UI 文案；休眠或强度 `0%` 时系统提示词完全静默为空，方便严格 A/B 对照。

---

## 三、常用辅助脚本与其他 MCP 客户端接入

- **`启动本地控制台.bat`**：无需打开 DeepSeek Harness，也可单独启动本机 Web 控制台（`http://127.0.0.1:17890`），实时切换角色包、拖动 0–100% 干涉强度变阻器、切换 HDR 模式并触发测试脉冲。
- **`按需下载其他16角色包.bat`**：随时查看并按需在线下载带 SHA-256 严格校验的官方 16 初始角色包（`B1`–`B8`、`G1`–`G8`）。
- **`卸载DSH插件.bat`**：从 DeepSeek Harness 移除 `dsh-visual-ocean` 插件并清理 `~/.visualocean/dsh.json` 映射（不会删除本地已下载的角色包）。
- **`generated_configs/`（部署后自动生成）**：
  - `mcp_servers.json`：已填入本机绝对路径的标准 MCP JSON 配置，可直接粘贴到任何支持 MCP 的客户端（如 Cursor、Claude Code、Codex 等）。
  - `dsh_cordis_patch.yml`：供 DeepSeek Harness CLI (`dsh --patch ...`) 使用的配置补丁。

---

## 四、进阶命令行参数与常见问题

如果希望在终端使用高级参数运行部署脚本：

```powershell
# 强制使用国内镜像源（阿里/清华 PyPI + 南大 CPU Torch + hf-mirror.com）
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -MirrorMode cn

# 强制显式使用官方 PyPI 源（覆盖本机 pip.ini）
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -MirrorMode official

# 指定自定义 Python 解释器或自定义 DeepSeek Harness CLI 路径
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -PythonPath "D:\Python312\python.exe" -DshCli "D:\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd"

# 离线跳过首次 SigLIP2 编码器在线预热（后续联网首次创作时会自动下载）
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_windows.ps1 -SkipModelWarmup
```

**常见问题排查：**
- **搬迁了本文件夹后 DeepSeek Harness 提示找不到 Python 或 MCP？**
  在搬迁后的新目录里重新双击一次 `一键部署_Windows.bat`，可刷新 `~/.visualocean/dsh.json` 路径映射，无需重新下载依赖。
- **DeepSeek Harness 插件安装时报文件占用？**
  请先完全退出正在运行的 DeepSeek Harness 桌面客户端，再双击 `一键部署_Windows.bat`。
