[CmdletBinding()]
param(
    [string]$PythonPath = $env:VISUALOCEAN_PYTHON,
    [switch]$UseExistingPython,
    [string]$DshCli = $env:DSH_CLI,
    [string]$DshProfile = 'desktop',
    [string]$DefaultCharacter = 'B1_20yr_V6.2',
    [ValidateRange(0, 100)]
    [int]$DefaultStrength = 60,
    [ValidateSet('auto', 'on', 'off')]
    [string]$HdrMode = 'auto',
    [ValidateSet('auto', 'cn', 'official')]
    [string]$MirrorMode = 'auto',
    [switch]$UseGpuTorch,
    [switch]$SkipPipInstall,
    [switch]$SkipDshInstall,
    [switch]$SkipModelWarmup
)

$ErrorActionPreference = 'Stop'
try {
    if ($env:OS -eq 'Windows_NT') {
        $null = chcp.com 65001 2>$null
    }
    [Console]::InputEncoding  = [System.Text.Encoding]::UTF8
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding           = [System.Text.Encoding]::UTF8
} catch {}

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
function Write-Utf8NoBom([string]$Path, [string]$Content) {
    $Parent = Split-Path -Parent $Path
    if ($Parent -and -not (Test-Path -LiteralPath $Parent)) {
        New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    }
    [System.IO.File]::WriteAllText($Path, $Content, $Utf8NoBom)
}

function Write-Step([string]$Tag, [string]$Title) {
    Write-Host ""
    Write-Host "================================================================" -ForegroundColor DarkCyan
    Write-Host " [$Tag] $Title" -ForegroundColor Cyan
    Write-Host "================================================================" -ForegroundColor DarkCyan
}

function Test-UrlFast([string]$Url, [int]$TimeoutMs = 2500) {
    try {
        $Req = [System.Net.WebRequest]::Create($Url)
        $Req.Method = 'HEAD'
        $Req.Timeout = $TimeoutMs
        if ($Req -is [System.Net.HttpWebRequest]) {
            $Req.ReadWriteTimeout = $TimeoutMs
            $Req.UserAgent = 'VisualOcean-Deploy/6.2.3.1'
        }
        $Resp = $Req.GetResponse()
        $Resp.Close()
        return $true
    } catch [System.Net.WebException] {
        if ($_.Exception.Response) {
            $_.Exception.Response.Close()
            return $true
        }
        return $false
    } catch {
        return $false
    }
}

function Test-PythonCandidate([string]$Exe, [string[]]$PrefixArgs = @()) {
    if (-not $Exe) { return $null }
    if ($Exe -match 'WindowsApps\\python(\d*(\.\d+)?)?\.exe$') {
        $Item = Get-Item -LiteralPath $Exe -ErrorAction SilentlyContinue
        if (-not $Item -or $Item.Length -eq 0) { return $null }
    }
    try {
        $Code = "import sys; ok = sys.version_info >= (3, 10); print(f'{int(ok)}|{sys.executable}|{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
        $Out = & $Exe @PrefixArgs -c $Code 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $Out) { return $null }
        $Line = ($Out | Select-Object -Last 1).ToString().Trim()
        $Parts = $Line -split '\|', 3
        if ($Parts.Count -eq 3 -and $Parts[0] -eq '1' -and (Test-Path -LiteralPath $Parts[1] -PathType Leaf)) {
            return [pscustomobject]@{
                Path    = $Parts[1]
                Version = $Parts[2]
            }
        }
    } catch {}
    return $null
}

function Find-SystemPython310Plus {
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($PyLauncher) {
        foreach ($Tag in @('-3.12', '-3.11', '-3.13', '-3.14', '-3.10', '-3')) {
            $Found = Test-PythonCandidate -Exe $PyLauncher.Source -PrefixArgs @($Tag)
            if ($Found) { return $Found }
        }
    }
    foreach ($CmdName in @('python', 'python3')) {
        $Cmds = Get-Command $CmdName -All -ErrorAction SilentlyContinue
        foreach ($C in $Cmds) {
            $Found = Test-PythonCandidate -Exe $C.Source
            if ($Found) { return $Found }
        }
    }
    $Globs = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python31*\python.exe'),
        (Join-Path $env:ProgramFiles 'Python31*\python.exe'),
        'C:\Python31*\python.exe',
        (Join-Path $env:USERPROFILE 'miniconda3\python.exe'),
        (Join-Path $env:USERPROFILE 'anaconda3\python.exe'),
        'D:\miniconda3\python.exe',
        'D:\anaconda3\python.exe'
    )
    foreach ($Pattern in $Globs) {
        $Matches = Get-Item -Path $Pattern -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        foreach ($M in $Matches) {
            $Found = Test-PythonCandidate -Exe $M.FullName
            if ($Found) { return $Found }
        }
    }
    return $null
}

function Find-DshCli([string]$ExplicitPath) {
    if ($ExplicitPath -and (Test-Path -LiteralPath $ExplicitPath -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $ExplicitPath).Path
    }
    $Cmd = Get-Command dsh -ErrorAction SilentlyContinue
    if ($Cmd -and (Test-Path -LiteralPath $Cmd.Source -PathType Leaf)) {
        return $Cmd.Source
    }
    $Candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd'),
        (Join-Path $env:ProgramFiles 'DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd')
    )
    $RegRoots = @(
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*'
    )
    foreach ($Reg in $RegRoots) {
        $Entries = Get-ItemProperty -Path $Reg -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -like '*DeepSeek Harness*' }
        foreach ($E in $Entries) {
            if ($E.InstallLocation) {
                $Candidates += (Join-Path $E.InstallLocation 'resources\runtime\cli\bin\dsh.cmd')
            }
        }
    }
    foreach ($Cand in $Candidates) {
        if ($Cand -and (Test-Path -LiteralPath $Cand -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $Cand).Path
        }
    }
    return $null
}

$PackageRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path

Write-Host ""
Write-Host "  ╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "  ║   忆海 · VisualOcean V6.2.3.1 Windows 一键外挂审美部署包     ║" -ForegroundColor Cyan
Write-Host "  ║   内置 B1_20yr_V6.2 (20岁角色库) + DeepSeek Harness MCP/工具 ║" -ForegroundColor Cyan
Write-Host "  ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host "  部署目录: $PackageRoot" -ForegroundColor Gray

# ---------------------------------------------------------------------------
# [1/5] 包完整性与目录预检
# ---------------------------------------------------------------------------
Write-Step "1/5" "检查插件包、冻结核心与 B1_20yr_V6.2 角色库完整性"

if ($PackageRoot -match '\\AppData\\Local\\Temp\\(Temp\d+_|7z|Rar\$|wz)') {
    throw "检测到当前正在压缩包临时预览目录中直接运行！请先将整个压缩包【解压】到固定目录（例如 D:\VisualOcean-6.2.3.1），再双击『一键部署_Windows.bat』。"
}

$RequiredFiles = @(
    'scripts\selfcheck_deploy.py',
    'v6\design_tokens.py',
    'v6\visualocean_v6_mcp.py',
    'v6\ui\visualocean_app.html',
    'ocean_kernel.py',
    'dual_ocean.py',
    'memory_v4.py',
    'requirements.txt',
    'plugins\dsh-visual-ocean\package.json',
    'plugins\dsh-visual-ocean\artifacts\dsh-visual-ocean-6.2.3.1.tgz',
    "characters_v6\$DefaultCharacter\v6_manifest.json",
    "characters_v6\$DefaultCharacter\v6_bchain_fp16.safetensors",
    "characters_v6\$DefaultCharacter\v6_entity_spatial.safetensors",
    "characters_v6\$DefaultCharacter\v6_entity_spatial.json.gz",
    "characters_v6\$DefaultCharacter\v6_scene_ocean.safetensors",
    "characters_v6\$DefaultCharacter\v6_scene_ocean.json.gz"
)
foreach ($Rel in $RequiredFiles) {
    $Full = Join-Path $PackageRoot $Rel
    if (-not (Test-Path -LiteralPath $Full -PathType Leaf)) {
        throw "部署包缺少关键文件: $Rel （请确认压缩包已完整解压）"
    }
}
Write-Host "  [OK] 核心 MCP、DSH 6.2.3.1 离线插件包与 $DefaultCharacter 纯数据记忆库文件齐全。" -ForegroundColor Green

# ---------------------------------------------------------------------------
# [2/5] Python 环境探测、国内镜像测速与 .venv 依赖安装
# ---------------------------------------------------------------------------
Write-Step "2/5" "配置 Python 运行环境与纯 CPU 轻量依赖"

$UseCnPip = $false
$UseCnHf  = $false
if ($MirrorMode -eq 'cn') {
    $UseCnPip = $true
    $UseCnHf  = $true
    Write-Host "  [镜像] 已指定国内镜像加速模式 (阿里/清华 PyPI + hf-mirror.com)。" -ForegroundColor Yellow
} elseif ($MirrorMode -eq 'official') {
    Write-Host "  [镜像] 已指定官方源模式 (pypi.org + huggingface.co)。" -ForegroundColor Gray
} else {
    if (-not $SkipPipInstall) {
        $PypiOk = Test-UrlFast -Url 'https://pypi.org/simple/' -TimeoutMs 2500
        if (-not $PypiOk) {
            $UseCnPip = $true
            Write-Host "  [镜像] 官方 PyPI 响应较慢，自动启用阿里/清华国内 PyPI 镜像加速。" -ForegroundColor Yellow
        }
    }
    if (-not $SkipModelWarmup) {
        $HfOk = Test-UrlFast -Url 'https://huggingface.co' -TimeoutMs 2500
        if (-not $HfOk) {
            $UseCnHf = $true
            Write-Host "  [镜像] HuggingFace 直连受限，自动启用 https://hf-mirror.com 国内镜像加速。" -ForegroundColor Yellow
        }
    }
}

$EffectiveHfEndpoint = if ($MirrorMode -eq 'official') { 'https://huggingface.co' } elseif ($env:HF_ENDPOINT) { $env:HF_ENDPOINT } elseif ($UseCnHf) { 'https://hf-mirror.com' } else { '' }

$VenvDir    = Join-Path $PackageRoot '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$ActivePython = $null

if ($UseExistingPython) {
    if (-not $PythonPath) {
        throw "传入 -UseExistingPython 时必须同时提供 -PythonPath。"
    }
    $Checked = Test-PythonCandidate -Exe $PythonPath
    if (-not $Checked) {
        throw "指定的 Python 不可用或版本低于 3.10: $PythonPath"
    }
    $ActivePython = $Checked.Path
    Write-Host "  [OK] 直接绑定已有 Python 环境 ($($Checked.Version)): $ActivePython" -ForegroundColor Green
} else {
    $ExistingVenv = Test-PythonCandidate -Exe $VenvPython
    if ($ExistingVenv) {
        $ActivePython = $ExistingVenv.Path
        Write-Host "  [OK] 复用当前目录已有虚拟环境 (.venv, Python $($ExistingVenv.Version))。" -ForegroundColor Green
    } else {
        $BasePy = if ($PythonPath) { Test-PythonCandidate -Exe $PythonPath } else { Find-SystemPython310Plus }
        if (-not $BasePy) {
            Write-Host ""
            Write-Host "  [错误] 未在本机检测到 Python 3.10 或更高版本！" -ForegroundColor Red
            Write-Host "  请先安装 Python 3.12 (安装时勾选 'Add python.exe to PATH')：" -ForegroundColor Yellow
            Write-Host "    方式 A (命令行一键安装): winget install -e --id Python.Python.3.12" -ForegroundColor White
            Write-Host "    方式 B (官网安装包):     https://www.python.org/downloads/windows/" -ForegroundColor White
            throw "未找到 Python >= 3.10。"
        }
        Write-Host "  检测到系统 Python $($BasePy.Version): $($BasePy.Path)" -ForegroundColor Gray
        Write-Host "  正在创建独立虚拟环境: $VenvDir ..." -ForegroundColor Cyan
        & $BasePy.Path -m venv $VenvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
            throw "创建虚拟环境失败，请检查磁盘空间或系统 Python venv 模块。"
        }
        $ActivePython = (Resolve-Path -LiteralPath $VenvPython).Path
        Write-Host "  [OK] 虚拟环境创建完成: $ActivePython" -ForegroundColor Green
    }
}

function Invoke-PipInstallWithFallback {
    param(
        [Parameter(Mandatory = $true)][string]$PyExe,
        [Parameter(Mandatory = $true)][string[]]$InstallArgs,
        [Parameter(Mandatory = $true)][string]$Mode,
        [Parameter(Mandatory = $true)][bool]$PreferCn
    )
    $Official = @{ Label = '官方 PyPI'; Args = @('--index-url', 'https://pypi.org/simple/') }
    $Ali = @{ Label = '阿里云 PyPI 镜像'; Args = @('--index-url', 'https://mirrors.aliyun.com/pypi/simple/') }
    $Tuna = @{ Label = '清华 PyPI 镜像'; Args = @('--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple') }
    if ($Mode -eq 'official') {
        $Candidates = @($Official)
    } elseif ($Mode -eq 'cn' -or $PreferCn) {
        $Candidates = @($Ali, $Tuna, $Official)
    } else {
        $Candidates = @($Official, $Ali, $Tuna)
    }

    for ($i = 0; $i -lt $Candidates.Count; $i++) {
        $Cand = $Candidates[$i]
        $Extra = $Cand.Args
        if ($i -gt 0) {
            Write-Host "  [提示] 上一镜像源拉取异常，自动切换至 [$($Cand.Label)] 重试..." -ForegroundColor Yellow
        }
        # Only emit a Boolean on the success stream, even if pip prints progress.
        & $PyExe -m pip --isolated install --disable-pip-version-check @InstallArgs @Extra | Out-Host
        if ($LASTEXITCODE -eq 0) {
            return $true
        }
    }
    return $false
}

if (-not $SkipPipInstall) {
    # NUL disables pip.ini, including machine-wide trusted hosts and extra indexes.
    $OldPipConfig = $env:PIP_CONFIG_FILE
    try {
        $env:PIP_CONFIG_FILE = 'nul'
        Write-Host "  正在检查/安装 Python 依赖（忆海 MCP 纯 CPU 运行，不占显卡显存）..." -ForegroundColor Cyan

        # 仅在旧版 pip (< 24) 时尝试升级，避免新版本虚拟环境因镜像同步延迟报错
        & $ActivePython -c "import pip, sys; sys.exit(0 if int(pip.__version__.split('.')[0]) >= 24 else 1)" 2>$null
        if ($LASTEXITCODE -ne 0) {
            $PipOk = Invoke-PipInstallWithFallback -PyExe $ActivePython -InstallArgs @('--upgrade', 'pip') -Mode $MirrorMode -PreferCn $UseCnPip
            if (-not $PipOk) { throw "pip 升级失败，请检查网络或证书。" }
        }

        & $ActivePython -c "import torch, torchvision" 2>$null
        if ($LASTEXITCODE -ne 0) {
            if ($UseGpuTorch) {
                Write-Host "  正在安装 PyTorch (标准源)..." -ForegroundColor Cyan
                $Ok = Invoke-PipInstallWithFallback -PyExe $ActivePython -InstallArgs @('torch>=2.2.0', 'torchvision>=0.17.0') -Mode $MirrorMode -PreferCn $UseCnPip
                if (-not $Ok) { throw "PyTorch 安装失败，请检查网络连接后重试。" }
            } else {
                # 先通过高速 PyPI 源预装 PyTorch 的通用依赖，避免从 download.pytorch.org 慢速拉取 numpy/sympy
                Write-Host "  正在通过高速源预装基础科学计算依赖 (numpy / Pillow / sympy 等)..." -ForegroundColor Cyan
                $BaseDeps = @('numpy>=1.26.0', 'Pillow>=10.0.0', 'sympy>=1.13.3', 'networkx', 'jinja2', 'fsspec', 'filelock', 'typing-extensions')
                $BaseOk = Invoke-PipInstallWithFallback -PyExe $ActivePython -InstallArgs $BaseDeps -Mode $MirrorMode -PreferCn $UseCnPip
                if (-not $BaseOk) { throw "基础依赖安装失败，请检查网络或证书。" }

                Write-Host "  正在安装轻量纯 CPU 版 PyTorch (~135 MB，免下载数 GB CUDA 包)..." -ForegroundColor Cyan
                $TorchInstalled = $false
                $TorchIndexes = if ($MirrorMode -eq 'official') {
                    @('https://download.pytorch.org/whl/cpu')
                } elseif ($MirrorMode -eq 'cn' -or $UseCnPip) {
                    @('https://mirror.nju.edu.cn/pytorch/whl/cpu', 'https://download.pytorch.org/whl/cpu')
                } else {
                    @('https://download.pytorch.org/whl/cpu', 'https://mirror.nju.edu.cn/pytorch/whl/cpu')
                }
                foreach ($Idx in $TorchIndexes) {
                    & $ActivePython -m pip --isolated install --disable-pip-version-check "torch>=2.2.0" "torchvision>=0.17.0" --index-url $Idx
                    if ($LASTEXITCODE -eq 0) {
                        $TorchInstalled = $true
                        break
                    }
                    Write-Host "  [提示] CPU 源 $Idx 连接异常，尝试备用源..." -ForegroundColor Yellow
                }
                if (-not $TorchInstalled) {
                    $TorchInstalled = Invoke-PipInstallWithFallback -PyExe $ActivePython -InstallArgs @('torch>=2.2.0', 'torchvision>=0.17.0') -Mode $MirrorMode -PreferCn $UseCnPip
                    if (-not $TorchInstalled) { throw "PyTorch 安装失败，请检查网络连接后重试。" }
                }
            }
        } else {
            Write-Host "  [OK] PyTorch 已就绪，跳过重复下载。" -ForegroundColor Green
        }

        $ReqFile = Join-Path $PackageRoot 'requirements.txt'
        $ReqOk = Invoke-PipInstallWithFallback -PyExe $ActivePython -InstallArgs @('-r', $ReqFile) -Mode $MirrorMode -PreferCn $UseCnPip
        if (-not $ReqOk) {
            throw "requirements.txt 依赖安装失败，请检查网络或磁盘空间。"
        }
        Write-Host "  [OK] Python 运行依赖全部就绪。" -ForegroundColor Green
    } finally {
        $env:PIP_CONFIG_FILE = $OldPipConfig
    }
} else {
    Write-Host "  [跳过] 已按 -SkipPipInstall 跳过 pip 安装步骤。" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# [3/5] 写入 B1_20yr_V6.2 默认运行配置与导出 DeepSeek Harness / MCP 配置单
# ---------------------------------------------------------------------------
Write-Step "3/5" "隔离验证 MCP、冻结核心与 $DefaultCharacter，成功后写入配置"

$OldPyPath = $env:PYTHONPATH
$OldVoRoot = $env:VISUALOCEAN_ROOT
try {
    $env:PYTHONPATH = $PackageRoot
    $env:VISUALOCEAN_ROOT = $PackageRoot
    Push-Location -LiteralPath $PackageRoot
    try {
        $SelfCheckScript = Join-Path $PSScriptRoot 'selfcheck_deploy.py'
        & $ActivePython $SelfCheckScript $DefaultCharacter $DefaultStrength
        if ($LASTEXITCODE -ne 0) {
            throw "MCP 服务或 B1_20yr_V6.2 角色包自检未通过。"
        }
    } finally {
        Pop-Location
    }
} finally {
    $env:PYTHONPATH = $OldPyPath
    $env:VISUALOCEAN_ROOT = $OldVoRoot
}

$DataDir = if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

$DshJsonPath = Join-Path $DataDir 'dsh.json'
$SettingsPath = Join-Path $DataDir 'runtime_settings.json'
$BackupId = [Guid]::NewGuid().ToString("N")
foreach ($Existing in @($DshJsonPath, $SettingsPath)) {
    if (Test-Path -LiteralPath $Existing -PathType Leaf) {
        $BackupPath = "$Existing.$BackupId.bak"
        Copy-Item -LiteralPath $Existing -Destination $BackupPath -ErrorAction Stop
        Write-Host "  [备份] $BackupPath"
    }
}
$DshRuntimeMap = [ordered]@{
    alpha11Root = $PackageRoot
    pythonPath  = $ActivePython
}
if ($EffectiveHfEndpoint) {
    $DshRuntimeMap['hfEndpoint'] = $EffectiveHfEndpoint
}
Write-Utf8NoBom -Path $DshJsonPath -Content ($DshRuntimeMap | ConvertTo-Json -Depth 4)

$NowEpoch = [math]::Round(([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0), 3)
$SettingsMap = [ordered]@{
    enabled               = $true
    active_character      = $DefaultCharacter
    interference_strength = $DefaultStrength
    hdr_mode              = $HdrMode
    default_modality      = 'three'
    updated_at            = $NowEpoch
}
Write-Utf8NoBom -Path $SettingsPath -Content ($SettingsMap | ConvertTo-Json -Depth 4)

$GenDir = Join-Path $PackageRoot 'generated_configs'
New-Item -ItemType Directory -Force -Path $GenDir | Out-Null

$RootFwd = $PackageRoot -replace '\\', '/'
$PyFwd   = $ActivePython -replace '\\', '/'
$McpEnv  = [ordered]@{
    PYTHONPATH        = $RootFwd
    VISUALOCEAN_ROOT  = $RootFwd
    PYTHONIOENCODING  = 'utf-8'
}
if ($EffectiveHfEndpoint) {
    $McpEnv['HF_ENDPOINT'] = $EffectiveHfEndpoint
}
$McpJsonObj = [ordered]@{
    mcpServers = [ordered]@{
        visualocean = [ordered]@{
            command = $PyFwd
            args    = @('-u', '-m', 'v6.visualocean_v6_mcp')
            env     = $McpEnv
        }
    }
}
$McpConfigFile = Join-Path $GenDir 'mcp_servers.json'
Write-Utf8NoBom -Path $McpConfigFile -Content ($McpJsonObj | ConvertTo-Json -Depth 6)

$RootYamlEsc = $PackageRoot -replace "'", "''"
$PyYamlEsc   = $ActivePython -replace "'", "''"
$PatchLines = @(
    '# DeepSeek Harness (Cordis) 忆海 VisualOcean 6.2.3.1 配置片段',
    '- id: visual-ocean',
    '  name: "dsh-visual-ocean"',
    '  config:',
    "    alpha11Root: '$RootYamlEsc'",
    "    pythonPath: '$PyYamlEsc'",
    '    prewarmMcp: true'
)
if ($EffectiveHfEndpoint) {
    $HfEsc = $EffectiveHfEndpoint -replace "'", "''"
    $PatchLines += "    hfEndpoint: '$HfEsc'"
}
$PatchFile = Join-Path $GenDir 'dsh_cordis_patch.yml'
Write-Utf8NoBom -Path $PatchFile -Content (($PatchLines -join "`n") + "`n")

Write-Host "  [OK] 已写入 DSH 路径映射: $DshJsonPath" -ForegroundColor Green
Write-Host "  [OK] 已默认启用角色库:    $DefaultCharacter (强度 ${DefaultStrength}% | 光比 $HdrMode)" -ForegroundColor Green
Write-Host "  [OK] 已导出通用 MCP 配置: $McpConfigFile" -ForegroundColor Green

# ---------------------------------------------------------------------------
# [4/5] 注册 DeepSeek Harness 原生插件与 7 大创作工具
# ---------------------------------------------------------------------------
Write-Step "4/5" "向 DeepSeek Harness 注册 dsh-visual-ocean@6.2.3.1 插件与工具"

$DshInstalledOk = $false
if ($SkipDshInstall) {
    Write-Host "  [跳过] 已按 -SkipDshInstall 跳过 DeepSeek Harness CLI 插件注册。" -ForegroundColor Yellow
} else {
    $ResolvedDsh = Find-DshCli -ExplicitPath $DshCli
    if (-not $ResolvedDsh) {
        Write-Host "  [提示] 未在默认路径检测到 DeepSeek Harness CLI (dsh.cmd)。" -ForegroundColor Yellow
        Write-Host "         Python MCP 与 B1_20yr_V6.2 配置已全部就绪！" -ForegroundColor Yellow
        Write-Host "         安装好 DeepSeek Harness 后，重新双击『一键部署_Windows.bat』即可 3 秒完成插件挂载；" -ForegroundColor Yellow
        Write-Host "         若安装在自定义路径，可先设置环境变量 DSH_CLI 指向 dsh.cmd。" -ForegroundColor Yellow
    } else {
        $TgzPath = (Resolve-Path -LiteralPath (Join-Path $PackageRoot 'plugins\dsh-visual-ocean\artifacts\dsh-visual-ocean-6.2.3.1.tgz')).Path
        $TgzUri  = 'file:' + ($TgzPath -replace '\\', '/')
        Write-Host "  检测到 DeepSeek Harness CLI: $ResolvedDsh" -ForegroundColor Gray
        Write-Host "  正在安装离线插件包 (profile=$DshProfile): dsh-visual-ocean-6.2.3.1.tgz ..." -ForegroundColor Cyan

        & $ResolvedDsh plugin --profile $DshProfile add --prefer-offline $TgzUri
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  [提示] --prefer-offline 模式重试标准安装..." -ForegroundColor Yellow
            & $ResolvedDsh plugin --profile $DshProfile add $TgzUri
        }
        if ($LASTEXITCODE -ne 0) {
            throw "DeepSeek Harness 插件注册失败 (exit=$LASTEXITCODE)。请先关闭正在运行的 DeepSeek Harness 后重试。"
        }
        # Re-assert dsh.json after `dsh plugin add`
        Write-Utf8NoBom -Path $DshJsonPath -Content ($DshRuntimeMap | ConvertTo-Json -Depth 4)
        $DshInstalledOk = $true
        Write-Host "  [OK] DeepSeek Harness 6.2.3.1 原生插件、星仪侧栏与 7 大视觉记忆工具注册成功！" -ForegroundColor Green
    }
}

# ---------------------------------------------------------------------------
# [5/5] 可选的编码器预热
# ---------------------------------------------------------------------------
Write-Step "5/5" "预热本地语义编码器"

$OldPyPath = $env:PYTHONPATH
$OldVoRoot = $env:VISUALOCEAN_ROOT
$OldData   = $env:VISUALOCEAN_DATA_DIR
$OldHf     = $env:HF_ENDPOINT
try {
    $env:PYTHONPATH           = $PackageRoot
    $env:VISUALOCEAN_ROOT     = $PackageRoot
    $env:VISUALOCEAN_DATA_DIR = $DataDir
    if ($EffectiveHfEndpoint) { $env:HF_ENDPOINT = $EffectiveHfEndpoint }

    if (-not $SkipModelWarmup) {
        Write-Host ""
        Write-Host "  正在预热语义编码器 (google/siglip2-base-patch16-224，首次运行需下载约 1.5 GB 缓存，完成后后续可离线秒开)..." -ForegroundColor Cyan
        & $ActivePython -m v6.quickstart_probe --character $DefaultCharacter --prompt "rainy night campus badminton gymnasium Three.js scene" --entity streetlamp
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  [提示] 首次编码器在线预热未完成（可能当前处于离线环境）。首次在联网状态下调用 vo_v6_conceive 时会自动完成缓存。" -ForegroundColor Yellow
        } else {
            Write-Host "  [OK] 编码器缓存与 B1_20yr_V6.2 真实文本召回预热完成！" -ForegroundColor Green
        }
    } else {
        Write-Host "  [跳过] 已按 -SkipModelWarmup 跳过 SigLIP2 在线模型预热。" -ForegroundColor Yellow
    }
} finally {
    $env:PYTHONPATH           = $OldPyPath
    $env:VISUALOCEAN_ROOT     = $OldVoRoot
    $env:VISUALOCEAN_DATA_DIR = $OldData
    $env:HF_ENDPOINT          = $OldHf
}

Write-Host ""
Write-Host "  ╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "  ║            🎉 忆海 VisualOcean 6.2.3.1 部署完成！            ║" -ForegroundColor Green
Write-Host "  ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Green
Write-Host "  • 当前默认角色库 : $DefaultCharacter (20岁成长版 · 2,391 实体 · 24,000 空间关系)" -ForegroundColor White
Write-Host "  • DeepSeek Harness: $(if ($DshInstalledOk) { '已注册原生插件与 7 大 MCP 工具（请重启 DeepSeek Harness 生效）' } else { '配置已就绪（安装 DSH 后重跑本脚本即可挂载，或使用 generated_configs/）' })" -ForegroundColor White
Write-Host "  • 本机独立控制台 : 双击『启动本地控制台.bat』可在浏览器调节角色、干涉强度(0-100%)与 HDR" -ForegroundColor White
Write-Host "  • 扩展更多角色包 : 双击『按需下载其他16角色包.bat』可在线安装 B1-B8 / G1-G8" -ForegroundColor White
Write-Host "  • 注意：部署完成后请勿移动本文件夹位置；若搬迁目录，重新双击『一键部署_Windows.bat』即可自动刷新路径。" -ForegroundColor DarkGray
Write-Host ""
