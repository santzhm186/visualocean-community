[CmdletBinding()]
param(
    [string]$Action = ''
)
$ErrorActionPreference = 'Stop'
try {
    if ($env:OS -eq 'Windows_NT') { $null = chcp.com 65001 2>$null }
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {}

$PackageRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
$CharsDir    = Join-Path $PackageRoot 'characters_v6'
$PythonExe   = Join-Path $PackageRoot '.venv\Scripts\python.exe'
$DshJson     = Join-Path $(if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }) 'dsh.json'
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf) -and (Test-Path -LiteralPath $DshJson -PathType Leaf)) {
    try {
        $Saved = Get-Content -LiteralPath $DshJson -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($Saved.pythonPath -and (Test-Path -LiteralPath $Saved.pythonPath -PathType Leaf)) {
            $PythonExe = $Saved.pythonPath
        }
    } catch {}
}
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "未找到虚拟环境 Python ($PythonExe)，请先双击运行『一键部署_Windows.bat』。"
}

$env:PYTHONPATH       = $PackageRoot
$env:VISUALOCEAN_ROOT = $PackageRoot

Write-Host ""
Write-Host "  === 忆海 VisualOcean 6.4.0 角色记忆包管理器（支持在线下载 / 本地 ZIP 校验导入） ===" -ForegroundColor Cyan
Write-Host ""
& $PythonExe -m v6.install_bundle --list --root $CharsDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Action) {
    $Choice = $Action.Trim()
} else {
    Write-Host ""
    Write-Host "  • 输入角色编号在线下载：如 B1_27yr (27岁V6.4七眼完全体 ~1.33GB)、B1_20yr (20岁成长版 ~98MB)、B1..B8、G1..G8" -ForegroundColor Yellow
    Write-Host "  • 输入 ALL 下载全部官方包，或输入「角色编号 本地zip路径」（例如：B1_27yr D:\Downloads\B1_27yr_V6.4.zip）离线导入" -ForegroundColor Yellow
    $Choice = (Read-Host "  角色编号 / ALL / 回车退出").Trim()
}

if (-not $Choice -or $Choice -match '^(q|quit|exit)$') {
    Write-Host "  已退出角色包管理器。" -ForegroundColor Gray
    exit 0
}
if ($Choice.ToUpper() -eq 'ALL') {
    & $PythonExe -m v6.install_bundle --all --root $CharsDir
} elseif ($Choice -match '^(\S+)\s+(.+)$') {
    $CharId = $Matches[1].Trim()
    $ZipPath = $Matches[2].Trim().Trim('"')
    & $PythonExe -m v6.install_bundle --character $CharId --archive $ZipPath --root $CharsDir
} else {
    & $PythonExe -m v6.install_bundle --character $Choice --root $CharsDir
}
$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
    Write-Host "  [失败] 角色记忆包安装或校验未通过 (exit=$ExitCode)。" -ForegroundColor Red
    exit $ExitCode
}
Write-Host ""
Write-Host "  [OK] 角色记忆包安装并校验完成！可在控制台或各平台插件中直接切换使用。" -ForegroundColor Green
exit 0
