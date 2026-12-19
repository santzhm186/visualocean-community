[CmdletBinding()]
param(
    [string]$DshCli = $env:DSH_CLI,
    [string]$DshProfile = 'desktop'
)
$ErrorActionPreference = 'Stop'
try {
    if ($env:OS -eq 'Windows_NT') { $null = chcp.com 65001 2>$null }
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {}

$PackageRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path

if (-not $DshCli) {
    $Cmd = Get-Command dsh -ErrorAction SilentlyContinue
    if ($Cmd) { $DshCli = $Cmd.Source }
}
if (-not $DshCli) {
    foreach ($Cand in @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd'),
        (Join-Path $env:ProgramFiles 'DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd')
    )) {
        if ($Cand -and (Test-Path -LiteralPath $Cand -PathType Leaf)) {
            $DshCli = $Cand
            break
        }
    }
}

if ($DshCli -and (Test-Path -LiteralPath $DshCli -PathType Leaf)) {
    Write-Host "  正在从 DeepSeek Harness ($DshProfile) 移除 dsh-visual-ocean 插件..." -ForegroundColor Cyan
    & $DshCli plugin --profile $DshProfile remove dsh-visual-ocean
} else {
    Write-Host "  [提示] 未找到 DeepSeek Harness CLI，跳过 dsh plugin remove。" -ForegroundColor Yellow
}

$DataDir  = if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }
$DshJson  = Join-Path $DataDir 'dsh.json'
if (Test-Path -LiteralPath $DshJson -PathType Leaf) {
    try {
        $Saved = Get-Content -LiteralPath $DshJson -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $Saved.alpha11Root -or ((Resolve-Path -LiteralPath $Saved.alpha11Root -ErrorAction SilentlyContinue).Path -eq $PackageRoot)) {
            Remove-Item -LiteralPath $DshJson -Force
            Write-Host "  [OK] 已清理路径映射文件: $DshJson" -ForegroundColor Green
        }
    } catch {
        Remove-Item -LiteralPath $DshJson -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "  [完成] 卸载完毕（本地 characters_v6 角色包已安全保留）。请重启 DeepSeek Harness。" -ForegroundColor Green
