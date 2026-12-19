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
Write-Host "  === 忆海 VisualOcean 角色包扩展管理器 ===" -ForegroundColor Cyan
Write-Host ""
& $PythonExe -m v6.install_bundle --list --root $CharsDir

if ($Action) {
    $Choice = $Action.Trim()
} else {
    Write-Host ""
    Write-Host "  请输入要下载安装的官方初始角色编号（如 B1、B3、G6、G8），输入 ALL 下载全部 16 个初始包，直接回车退出" -ForegroundColor Yellow
    $Choice = (Read-Host "  角色编号 / ALL / 回车退出").Trim()
}

if (-not $Choice -or $Choice -match '^(q|quit|exit)$') {
    Write-Host "  已退出角色包管理器。" -ForegroundColor Gray
    return
}
if ($Choice.ToUpper() -eq 'ALL') {
    & $PythonExe -m v6.install_bundle --all --root $CharsDir
} else {
    & $PythonExe -m v6.install_bundle --character $Choice --root $CharsDir
}
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "  [OK] 角色包安装并校验完成！可在 DeepSeek Harness 忆海侧栏或本机控制台中直接下拉切换。" -ForegroundColor Green
}
