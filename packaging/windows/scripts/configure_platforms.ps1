[CmdletBinding()]
param(
    [string]$PackageRoot = '',
    [string]$PythonExe = '',
    [string]$Targets = '',          # e.g. 'dsh,cursor,antigravity,generic' | 'all' | 'none' | '' (interactive)
    [string]$DshCli = $env:DSH_CLI,
    [string]$DshProfile = 'desktop',
    [string]$HfEndpoint = '',
    [string]$UserHome = '',         # optional isolated home root (defaults to $HOME); used by automated tests
    [switch]$NonInteractive,
    [string]$DefaultHfEndpoint = ''  # auto-detected mirror: fill missing values only
)

$ErrorActionPreference = 'Stop'
try {
    if ($env:OS -eq 'Windows_NT') { $null = chcp.com 65001 2>$null }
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

function Find-DshCli([string]$ExplicitPath) {
    if ($ExplicitPath -and (Test-Path -LiteralPath $ExplicitPath -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $ExplicitPath).Path
    }
    $Cmd = Get-Command dsh -ErrorAction SilentlyContinue
    if ($Cmd -and (Test-Path -LiteralPath $Cmd.Source -PathType Leaf)) { return $Cmd.Source }
    $Candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd'),
        (Join-Path $env:ProgramFiles 'DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd')
    )
    foreach ($Reg in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*')) {
        $Entries = Get-ItemProperty -Path $Reg -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -like '*DeepSeek Harness*' }
        foreach ($E in $Entries) {
            if ($E.InstallLocation) { $Candidates += (Join-Path $E.InstallLocation 'resources\runtime\cli\bin\dsh.cmd') }
        }
    }
    foreach ($Cand in $Candidates) {
        if ($Cand -and (Test-Path -LiteralPath $Cand -PathType Leaf)) { return (Resolve-Path -LiteralPath $Cand).Path }
    }
    return $null
}

if (-not $PackageRoot) {
    $PackageRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
} else {
    $PackageRoot = (Resolve-Path -LiteralPath $PackageRoot).Path
}

$ResolvedHome = if ($UserHome) { $UserHome } else { $HOME }
$DataDir = if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $ResolvedHome '.visualocean' }
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$DshJsonPath = Join-Path $DataDir 'dsh.json'

# -UseExistingPython deployments may not have a .venv or a DSH registration.
$PythonRecord = Join-Path $PackageRoot 'generated_configs\python_path.txt'
if (-not $PythonExe -and (Test-Path -LiteralPath $PythonRecord -PathType Leaf)) {
    $Recorded = [System.IO.File]::ReadAllText($PythonRecord).Trim()
    if ($Recorded -and (Test-Path -LiteralPath $Recorded -PathType Leaf)) { $PythonExe = $Recorded }
}
if (-not $PythonExe) {
    $CandPy = Join-Path $PackageRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $CandPy -PathType Leaf) {
        $PythonExe = (Resolve-Path -LiteralPath $CandPy).Path
    } elseif (Test-Path -LiteralPath $DshJsonPath -PathType Leaf) {
        try {
            $Saved = Get-Content -LiteralPath $DshJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($Saved.pythonPath -and (Test-Path -LiteralPath $Saved.pythonPath -PathType Leaf)) {
                $PythonExe = $Saved.pythonPath
            }
            if (-not $DefaultHfEndpoint -and $Saved.hfEndpoint -is [string]) { $DefaultHfEndpoint = $Saved.hfEndpoint }
        } catch {}
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "未找到已部署的本地 Python 环境，请先运行『一键部署_Windows.bat』完成本地 MCP 服务安装。"
}

$RootFwd = $PackageRoot -replace '\\', '/'
$PyFwd   = $PythonExe -replace '\\', '/'
$BackupId = [Guid]::NewGuid().ToString("N").Substring(0, 8)

# Always export ready-to-use config templates into generated_configs/
$GenDir = Join-Path $PackageRoot 'generated_configs'
New-Item -ItemType Directory -Force -Path $GenDir | Out-Null

$CursorEnv = [ordered]@{
    PYTHONPATH                 = $RootFwd
    VISUALOCEAN_ROOT           = $RootFwd
    PYTHONIOENCODING           = 'utf-8'
    VISUALOCEAN_HIDE_APP_TOOLS = '1'
}
if ($HfEndpoint) { $CursorEnv['HF_ENDPOINT'] = $HfEndpoint }
$GenericEnv = [ordered]@{} + $CursorEnv
if (-not $HfEndpoint -and $DefaultHfEndpoint) { $GenericEnv['HF_ENDPOINT'] = $DefaultHfEndpoint }

# Antigravity natively enforces SEP-1865 app-only tool visibility (`_meta.ui.visibility: ["app"]`),
# isolating `vo_v6_app_control` from the AI model while keeping the interactive side panel functional.
$AntigravityEnv = [ordered]@{
    PYTHONPATH       = $RootFwd
    VISUALOCEAN_ROOT = $RootFwd
    PYTHONIOENCODING = 'utf-8'
}
if ($HfEndpoint) { $AntigravityEnv['HF_ENDPOINT'] = $HfEndpoint }

$MergeHelperScript = Join-Path $PSScriptRoot 'merge_mcp_config.py'
if (-not (Test-Path -LiteralPath $MergeHelperScript -PathType Leaf)) {
    throw "缺少安全 JSON 合并脚本: $MergeHelperScript"
}

function Invoke-SafeMerge {
    param(
        [string]$TargetPath,
        [System.Collections.IDictionary]$ServerEntry,
        [string]$Operation = 'merge-mcp',
        [string[]]$Options = @()
    )
    $EntryJson = $ServerEntry | ConvertTo-Json -Depth 8 -Compress
    $EntryB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($EntryJson))
    if ($DefaultHfEndpoint) { $Options += @('--default-endpoint', $DefaultHfEndpoint) }
    $null = & $PythonExe $MergeHelperScript $Operation --target $TargetPath --entry-b64 $EntryB64 --backup-id $BackupId @Options
    if ($LASTEXITCODE -ne 0) {
        throw "安全合并配置文件失败 ($TargetPath, exit=$LASTEXITCODE)。原文件未被覆盖，请检查 JSON 语法后重试。"
    }
}

$GenericMcpObj = [ordered]@{
    mcpServers = [ordered]@{
        visualocean = [ordered]@{
            command = $PyFwd
            args    = @('-u', '-m', 'v6.visualocean_v6_mcp')
            env     = $GenericEnv
        }
    }
}
$Template = $GenericMcpObj | ConvertTo-Json -Depth 6
Write-Utf8NoBom -Path (Join-Path $GenDir 'mcp_servers.json') -Content $Template
Write-Utf8NoBom -Path (Join-Path $GenDir 'cursor_mcp.json') -Content $Template

$CursorRuleSrc = Join-Path $PackageRoot 'plugins\cursor-visualocean\rules\visualocean.mdc'
if (Test-Path -LiteralPath $CursorRuleSrc -PathType Leaf) {
    Copy-Item -LiteralPath $CursorRuleSrc -Destination (Join-Path $GenDir 'cursor_visualocean.mdc') -Force
}

# Detect installed platforms on this machine
$FoundDsh         = Find-DshCli -ExplicitPath $DshCli
$CursorDir        = Join-Path $ResolvedHome '.cursor'
$HasCursor        = Test-Path -LiteralPath $CursorDir -PathType Container
$AgyPluginsDir    = Join-Path $ResolvedHome '.gemini\config\plugins'
$HasAntigravity   = (Test-Path -LiteralPath (Join-Path $ResolvedHome '.gemini') -PathType Container) -or (Get-Command agy -ErrorAction SilentlyContinue)

$Selected = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

if ($Targets) {
    $Norm = $Targets.Trim().ToLowerInvariant()
    if ($Norm -eq 'all') {
        if ($FoundDsh) { $null = $Selected.Add('dsh') }
        $null = $Selected.Add('cursor')
        if ($HasAntigravity) { $null = $Selected.Add('antigravity') }
    } elseif ($Norm -ne 'none') {
        foreach ($Tok in ($Norm -split '[,\s;]+')) {
            if ($Tok) { $null = $Selected.Add($Tok) }
        }
    }
} elseif ($NonInteractive -or -not [Environment]::UserInteractive) {
    # Non-interactive default: mount detected DSH only if present, leave user configs untouched unless requested
    if ($FoundDsh) { $null = $Selected.Add('dsh') }
} else {
    Write-Host ""
    Write-Host "  === 忆海 VisualOcean 6.4.0 · 可选平台 MCP 一键配置 ===" -ForegroundColor Cyan
    Write-Host "  已探测本机平台状态：" -ForegroundColor Gray
    Write-Host "    [1] DeepSeek Harness : $(if ($FoundDsh) { '已检测到 (' + $FoundDsh + ')' } else { '未检测到 (可跳过)' })" -ForegroundColor White
    Write-Host "    [2] Cursor           : $(if ($HasCursor) { '已检测到 (~/.cursor)' } else { '未检测到 ~/.cursor（选择后将自动创建）' })" -ForegroundColor White
    Write-Host "    [3] Antigravity      : $(if ($HasAntigravity) { '已检测到 (~/.gemini)' } else { '未检测到 ~/.gemini' })" -ForegroundColor White
    Write-Host "    [4] 仅导出通用配置   : 已自动导出到 generated_configs/（适合 Claude Code / Codex / 其他 MCP 客户端）" -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "  请输入要一键部署的平台编号（可多选，如 1,2 或 ALL；直接回车仅挂载已检测的 DeepSeek Harness；输入 0 跳过）：" -ForegroundColor Yellow
    $Ans = (Read-Host "  选择平台 [1/2/3/ALL/0]").Trim()
    if (-not $Ans) {
        if ($FoundDsh) { $null = $Selected.Add('dsh') }
    } elseif ($Ans -match '^(0|none|skip)$') {
        # keep empty
    } elseif ($Ans -match '^(all|a)$') {
        if ($FoundDsh) { $null = $Selected.Add('dsh') }
        $null = $Selected.Add('cursor')
        if ($HasAntigravity) { $null = $Selected.Add('antigravity') }
    } else {
        foreach ($Tok in ($Ans -split '[,\s;]+')) {
            switch ($Tok.ToLowerInvariant()) {
                '1'           { $null = $Selected.Add('dsh') }
                'dsh'         { $null = $Selected.Add('dsh') }
                '2'           { $null = $Selected.Add('cursor') }
                'cursor'      { $null = $Selected.Add('cursor') }
                '3'           { $null = $Selected.Add('antigravity') }
                'antigravity' { $null = $Selected.Add('antigravity') }
                'agy'         { $null = $Selected.Add('antigravity') }
            }
        }
    }
}

$Summary = [System.Collections.Generic.List[string]]::new()

# Platform 1: DeepSeek Harness
if ($Selected.Contains('dsh')) {
    if (-not $FoundDsh) {
        Write-Host "  [跳过 DSH] 未检测到 DeepSeek Harness CLI (dsh.cmd)，可安装后重新运行『一键配置平台MCP.bat』。" -ForegroundColor Yellow
    } else {
        $TgzPath = Join-Path $PackageRoot 'plugins\dsh-visual-ocean\artifacts\dsh-visual-ocean-6.4.0.tgz'
        if (-not (Test-Path -LiteralPath $TgzPath -PathType Leaf)) {
            throw "缺少离线插件包: $TgzPath"
        }
        $TgzUri = 'file:' + ((Resolve-Path -LiteralPath $TgzPath).Path -replace '\\', '/')
        Write-Host "  正在安装 DeepSeek Harness 原生插件 (profile=$DshProfile): dsh-visual-ocean-6.4.0.tgz ..." -ForegroundColor Cyan
        $DshRuntimeMap = [ordered]@{ alpha11Root = $PackageRoot; pythonPath = $PythonExe }
        if ($HfEndpoint) { $DshRuntimeMap['hfEndpoint'] = $HfEndpoint }
        Invoke-SafeMerge $DshJsonPath $DshRuntimeMap 'merge-dsh' -Options @('--prepare')
        & $FoundDsh plugin --profile $DshProfile add --prefer-offline $TgzUri
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  [提示] --prefer-offline 模式重试标准安装..." -ForegroundColor Yellow
            & $FoundDsh plugin --profile $DshProfile add $TgzUri
        }
        if ($LASTEXITCODE -ne 0) {
            throw "DeepSeek Harness 插件注册失败 (exit=$LASTEXITCODE)。请先关闭 DeepSeek Harness 后重试。"
        }
        Invoke-SafeMerge $DshJsonPath $DshRuntimeMap 'merge-dsh'
        Write-Host "  [OK] DeepSeek Harness 6.4.0 原生插件（含 7 档侧栏与 8 大创作工具）注册成功！" -ForegroundColor Green
        $Summary.Add('DeepSeek Harness (重启生效)')
    }
}

# Platform 2: Cursor (~/.cursor/mcp.json safe atomic Python merge — PS 5.1 & PS 7+ compatible!)
if ($Selected.Contains('cursor')) {
    New-Item -ItemType Directory -Force -Path $CursorDir | Out-Null
    $CursorMcpPath = Join-Path $CursorDir 'mcp.json'
    $CursorEntry = [ordered]@{
        command = $PyFwd
        args    = @('-u', '-m', 'v6.visualocean_v6_mcp')
        env     = $CursorEnv
    }
    Invoke-SafeMerge $CursorMcpPath $CursorEntry
    Write-Host "  [OK] Cursor 全局 MCP 已安全合并写入: $CursorMcpPath（保留原有服务器与中文字段；重启 Cursor 生效）" -ForegroundColor Green
    $Summary.Add('Cursor (~/.cursor/mcp.json)')
}

# Platform 3: Antigravity (~/.gemini/config/plugins/visualocean — full backup + preserve custom rules & MCP fields!)
if ($Selected.Contains('antigravity')) {
    $AgySrc = Join-Path $PackageRoot 'plugins\antigravity-visualocean'
    if (-not (Test-Path -LiteralPath $AgySrc -PathType Container)) {
        Write-Host "  [跳过 Antigravity] 当前包内未包含 plugins/antigravity-visualocean 目录。" -ForegroundColor Yellow
    } else {
        $AgyDst = Join-Path $AgyPluginsDir 'visualocean'
        # The helper backs up, merges and stages the entire tree before swapping directories.
        $AgyBackupDir = Join-Path $DataDir "backups\antigravity-visualocean-$BackupId"

        $AgyMcpPath = Join-Path $AgyDst 'mcp_config.json'
        $AgyEntry = [ordered]@{
            command = $PyFwd
            args    = @('-u', '-m', 'v6.visualocean_v6_mcp')
            env     = $AntigravityEnv
        }
        Invoke-SafeMerge $AgyMcpPath $AgyEntry -Options @('--plugin-source', $AgySrc, '--plugin-backup', $AgyBackupDir)
        if (Test-Path -LiteralPath $AgyBackupDir) {
            Write-Host "  [备份 Antigravity] 完整备份已保存至: $AgyBackupDir" -ForegroundColor Gray
        }
        Write-Host "  [OK] Antigravity 6.4.0 原生插件已安全部署至: $AgyDst（已有配置字段与自定义规则已保留）" -ForegroundColor Green
        $Summary.Add('Antigravity (~/.gemini/config/plugins/visualocean)')
    }
}

Write-Host "  [OK] 通用 MCP 配置单已导出至: $GenDir" -ForegroundColor Green
if ($Summary.Count -gt 0) {
    Write-Host "  已配置平台: $($Summary -join ' · ')" -ForegroundColor Cyan
} else {
    Write-Host "  未自动修改任何平台配置（随时可双击『一键配置平台MCP.bat』再勾选，或手动复制 generated_configs/ 下配置）。" -ForegroundColor Gray
}
