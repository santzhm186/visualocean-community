[CmdletBinding()]
param(
    [int]$Port = 17890
)
$ErrorActionPreference = 'Stop'
try {
    if ($env:OS -eq 'Windows_NT') { $null = chcp.com 65001 2>$null }
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {}

$PackageRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
$PythonExe = Join-Path $PackageRoot '.venv\Scripts\python.exe'
$DshJson = Join-Path $(if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }) 'dsh.json'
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
$Url = "http://127.0.0.1:$Port"

Write-Host ""
Write-Host "  正在启动忆海 VisualOcean V6.2.3.1 本机控制台: $Url" -ForegroundColor Cyan
Write-Host "  (保持本窗口开启以提供网页控制，按 Ctrl+C 可随时停止服务)" -ForegroundColor Gray
Write-Host ""

Start-Job -ScriptBlock {
    param($TargetUrl)
    Start-Sleep -Milliseconds 1400
    Start-Process $TargetUrl
} -ArgumentList $Url | Out-Null

& $PythonExe -m v6.companion_server --host 127.0.0.1 --port $Port
