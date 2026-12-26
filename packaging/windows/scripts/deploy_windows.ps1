[CmdletBinding()]
param(
    [string]$PythonPath = $env:VISUALOCEAN_PYTHON,
    [switch]$UseExistingPython,
    [string]$DshCli = $env:DSH_CLI,
    [string]$DshProfile = 'desktop',
    [string]$DefaultCharacter = '',
    [ValidateRange(0, 100)]
    [int]$DefaultStrength = 60,
    [ValidateSet('auto', 'on', 'off')]
    [string]$HdrMode = 'auto',
    [ValidateSet('auto', 'off', 'standard', 'pro', 'promax', 'promaaaaaax', 'promaaaaaaaaaax_no_mercy')]
    [string]$CreatorMode = 'auto',
    [ValidateSet('auto', 'cn', 'official')]
    [string]$MirrorMode = 'auto',
    [string]$Targets = '',
    [switch]$NonInteractive,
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
            $Req.UserAgent = 'VisualOcean-Deploy/6.4.0'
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

# Auto-detect bundled character memory pack (WithMemory vs Lite edition)
$CharsRoot = Join-Path $PackageRoot 'characters_v6'
if (-not $DefaultCharacter) {
    foreach ($Preferred in @('B1_27yr_V6.4', 'B1_20yr_V6.2', 'B1_V6.2')) {
        if (Test-Path -LiteralPath (Join-Path $CharsRoot "$Preferred\v6_manifest.json") -PathType Leaf) {
            $DefaultCharacter = $Preferred
            break
        }
    }
    if (-not $DefaultCharacter -and (Test-Path -LiteralPath $CharsRoot -PathType Container)) {
        $AnyBundle = Get-ChildItem -LiteralPath $CharsRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'v6_manifest.json') -PathType Leaf } |
            Select-Object -First 1
        if ($AnyBundle) { $DefaultCharacter = $AnyBundle.Name }
    }
}
$HasBundledMemory = [bool]($DefaultCharacter -and (Test-Path -LiteralPath (Join-Path $CharsRoot "$DefaultCharacter\v6_manifest.json") -PathType Leaf))
$EditionTag = if ($HasBundledMemory) { "带记忆完整版 · 内置 $DefaultCharacter" } else { "纯服务轻量版 (Lite) · 可按需单独下载记忆包" }

Write-Host ""
Write-Host "  ╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "  ║   忆海 · VisualOcean V6.4.0 Windows 一键本地 MCP 部署包      ║" -ForegroundColor Cyan
Write-Host "  ║   $($EditionTag.PadRight(58)) ║" -ForegroundColor Cyan
Write-Host "  ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host "  部署目录: $PackageRoot" -ForegroundColor Gray

# ---------------------------------------------------------------------------
# [1/5] 包完整性与目录预检
# ---------------------------------------------------------------------------
Write-Step "1/5" "检查 V6.4.0 核心 MCP、冻结核心与本地包完整性"

if ($PackageRoot -match '\\AppData\\Local\\Temp\\(Temp\d+_|7z|Rar\$|wz)') {
    throw "检测到当前正在压缩包临时预览目录中直接运行！请先将整个压缩包【解压】到固定目录（例如 D:\VisualOcean-6.4.0），再双击『一键部署_Windows.bat』。"
}

$RequiredFiles = @(
    'scripts\selfcheck_deploy.py',
    'scripts\configure_platforms.ps1',
    'scripts\merge_mcp_config.py',
    'v6\design_tokens.py',
    'v6\visualocean_v6_mcp.py',
    'v6\creator_engine_v64.py',
    'v6\promax_blueprint.py',
    'v6\ui\visualocean_app.html',
    'ocean_kernel.py',
    'dual_ocean.py',
    'memory_v4.py',
    'requirements.txt',
    'plugins\dsh-visual-ocean\package.json',
    'plugins\dsh-visual-ocean\artifacts\dsh-visual-ocean-6.4.0.tgz'
)
if ($HasBundledMemory) {
    $RequiredFiles += @(
        "characters_v6\$DefaultCharacter\v6_manifest.json",
        "characters_v6\$DefaultCharacter\v6_bchain_fp16.safetensors",
        "characters_v6\$DefaultCharacter\v6_entity_spatial.safetensors",
        "characters_v6\$DefaultCharacter\v6_entity_spatial.json.gz",
        "characters_v6\$DefaultCharacter\v6_scene_ocean.safetensors",
        "characters_v6\$DefaultCharacter\v6_scene_ocean.json.gz"
    )
}
foreach ($Rel in $RequiredFiles) {
    $Full = Join-Path $PackageRoot $Rel
    if (-not (Test-Path -LiteralPath $Full -PathType Leaf)) {
        throw "部署包缺少关键文件: $Rel （请确认压缩包已完整解压）"
    }
}
if ($HasBundledMemory) {
    Write-Host "  [OK] V6.4.0 核心 MCP、多平台插件与 $DefaultCharacter 纯数据记忆库文件齐全。" -ForegroundColor Green
} else {
    Write-Host "  [OK] V6.4.0 核心 MCP 与多平台插件文件齐全（不带记忆轻量版，装好服务后可按需下载或导入任意记忆包）。" -ForegroundColor Green
}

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
# [3/5] 隔离验证 V6.4.0 MCP 服务与冻结核心，成功后写入共享配置
# ---------------------------------------------------------------------------
$CheckLabel = if ($HasBundledMemory) { $DefaultCharacter } else { 'NONE (纯服务模式)' }
Write-Step "3/5" "隔离验证 V6.4.0 MCP、冻结核心与 $CheckLabel，成功后写入配置"

$OldPyPath = $env:PYTHONPATH
$OldVoRoot = $env:VISUALOCEAN_ROOT
try {
    $env:PYTHONPATH = $PackageRoot
    $env:VISUALOCEAN_ROOT = $PackageRoot
    Push-Location -LiteralPath $PackageRoot
    try {
        $SelfCheckScript = Join-Path $PSScriptRoot 'selfcheck_deploy.py'
        $SelfCheckArg = if ($HasBundledMemory) { $DefaultCharacter } else { 'NONE' }
        & $ActivePython $SelfCheckScript $SelfCheckArg $DefaultStrength
        if ($LASTEXITCODE -ne 0) {
            throw "V6.4.0 MCP 服务或角色包自检未通过。"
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

$SettingsPath = Join-Path $DataDir 'runtime_settings.json'
$BackupId = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$MergeHelperScript = Join-Path $PSScriptRoot 'merge_mcp_config.py'

# Preserve user's existing runtime_settings.json on re-install; only update explicitly supplied parameters!
$DefaultSettingsMap = [ordered]@{
    enabled               = $true
    active_character      = if ($HasBundledMemory) { $DefaultCharacter } else { 'B1_27yr_V6.4' }
    interference_strength = $DefaultStrength
    hdr_mode              = $HdrMode
    creator_mode          = $CreatorMode
    default_modality      = 'three'
}
$ExplicitSettingsMap = [ordered]@{}
if ($PSBoundParameters.ContainsKey('DefaultCharacter') -and $DefaultCharacter) {
    $ExplicitSettingsMap['active_character'] = $DefaultCharacter
}
if ($PSBoundParameters.ContainsKey('DefaultStrength')) {
    $ExplicitSettingsMap['interference_strength'] = $DefaultStrength
}
if ($PSBoundParameters.ContainsKey('HdrMode')) {
    $ExplicitSettingsMap['hdr_mode'] = $HdrMode
}
if ($PSBoundParameters.ContainsKey('CreatorMode')) {
    $ExplicitSettingsMap['creator_mode'] = $CreatorMode
}

$DefB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes(($DefaultSettingsMap | ConvertTo-Json -Depth 4 -Compress)))
$ExpB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes(($ExplicitSettingsMap | ConvertTo-Json -Depth 4 -Compress)))
$SettingsMergeOut = & $ActivePython $MergeHelperScript merge-settings --target $SettingsPath --defaults-b64 $DefB64 --explicit-b64 $ExpB64 --backup-id $BackupId
if ($LASTEXITCODE -ne 0) {
    throw "合并共享运行配置失败 ($SettingsPath, exit=$LASTEXITCODE)。原文件未被覆盖。"
}

$GenDir = Join-Path $PackageRoot 'generated_configs'
New-Item -ItemType Directory -Force -Path $GenDir | Out-Null

# Remember the deployed interpreter even when DSH was not selected.
Write-Utf8NoBom -Path (Join-Path $GenDir 'python_path.txt') -Content $ActivePython
$RootYamlEsc = $PackageRoot -replace "'", "''"
$PyYamlEsc   = $ActivePython -replace "'", "''"
$PatchLines = @(
    '# DeepSeek Harness (Cordis) 忆海 VisualOcean 6.4.0 配置片段',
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

Write-Host "  [OK] 共享运行配置已就绪（已有自定义设置已保留）: $SettingsPath" -ForegroundColor Green

# ---------------------------------------------------------------------------
# [4/5] 一键可选部署对应平台 MCP 设置（DeepSeek Harness / Cursor / Antigravity / 通用）
# ---------------------------------------------------------------------------
Write-Step "4/5" "一键可选部署对应平台 MCP 设置（支持随时重跑『一键配置平台MCP.bat』）"

$EffTargets = $Targets
if (-not $EffTargets -and $SkipDshInstall) {
    $EffTargets = 'none'
}
$ConfigureScript = Join-Path $PSScriptRoot 'configure_platforms.ps1'
# Auto-detection is a default, not permission to replace a saved endpoint.
$ExplicitEndpoint = if ($MirrorMode -ne 'auto') { $EffectiveHfEndpoint } else { '' }
& $ConfigureScript `
    -PackageRoot $PackageRoot `
    -PythonExe $ActivePython `
    -Targets $EffTargets `
    -DshCli $DshCli `
    -DshProfile $DshProfile `
    -HfEndpoint $ExplicitEndpoint `
    -DefaultHfEndpoint $EffectiveHfEndpoint `
    -NonInteractive:$NonInteractive
if ($LASTEXITCODE -ne 0) {
    throw "平台 MCP 配置步骤失败 (exit=$LASTEXITCODE)。"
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

    if (-not $SkipModelWarmup -and $HasBundledMemory) {
        Write-Host ""
        Write-Host "  正在预热语义编码器 (google/siglip2-base-patch16-224，首次运行需下载约 1.5 GB 缓存，完成后后续可离线秒开)..." -ForegroundColor Cyan
        & $ActivePython -m v6.quickstart_probe --character $DefaultCharacter --prompt "rainy night campus badminton gymnasium Three.js scene" --entity streetlamp
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  [提示] 首次编码器在线预热未完成（可能当前处于离线环境）。首次在联网状态下调用 vo_v6_conceive 时会自动完成缓存。" -ForegroundColor Yellow
        } else {
            Write-Host "  [OK] 编码器缓存与 $DefaultCharacter 真实文本召回预热完成！" -ForegroundColor Green
        }
    } elseif (-not $HasBundledMemory) {
        Write-Host "  [提示] 当前为不带记忆轻量版 (Lite)：双击『按需下载其他16角色包.bat』可在线下载或本地导入 B1_27yr_V6.4 / B1_20yr_V6.2 / B1-G8 记忆包。" -ForegroundColor Yellow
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
Write-Host "  ║             🎉 忆海 VisualOcean 6.4.0 部署完成！             ║" -ForegroundColor Green
Write-Host "  ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Green
Write-Host "  • 本地 MCP 服务   : 已就绪（纯 CPU，10 大工具 + 7 档 V6.4 创作模式）" -ForegroundColor White
Write-Host "  • 当前角色记忆包  : $(if ($HasBundledMemory) { $DefaultCharacter } else { '未预装（双击『按需下载其他16角色包.bat』在线下载或导入单独下载的 ZIP）' })" -ForegroundColor White
Write-Host "  • 平台可选配置    : 随时双击『一键配置平台MCP.bat』挂载 DeepSeek Harness / Cursor / Antigravity" -ForegroundColor White
Write-Host "  • 本机独立控制台  : 双击『启动本地控制台.bat』可在浏览器切换角色、强度(0-100%)、7 档模式与 HDR" -ForegroundColor White
Write-Host "  • 注意：部署完成后请勿移动本文件夹位置；若搬迁目录，重新双击『一键部署_Windows.bat』即可自动刷新路径。" -ForegroundColor DarkGray
Write-Host ""
