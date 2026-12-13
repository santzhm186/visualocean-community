#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$Root = $env:VISUALOCEAN_ROOT,
    [string]$PythonPath = $env:VISUALOCEAN_PYTHON,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$PluginRoot = Split-Path -Parent $PSScriptRoot
if (-not $Root) { $Root = Join-Path $PluginRoot '../..' }
$Root = (Resolve-Path -LiteralPath $Root).Path
if (-not (Test-Path -LiteralPath (Join-Path $Root 'v6/visualocean_v6_mcp.py') -PathType Leaf)) {
    throw 'Pass -Root with the path to your VisualOcean checkout.'
}
if (-not $PythonPath) {
    $PythonPath = Join-Path $Root $(if ($IsWindows) { '.venv/Scripts/python.exe' } else { '.venv/bin/python' })
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Python executable missing at $PythonPath. Create .venv or pass -PythonPath."
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path
$DataDir = if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }
$DataFile = Join-Path $DataDir 'dsh.json'
$Runtime = @{ alpha11Root = $Root; pythonPath = $PythonPath } | ConvertTo-Json
if ($CheckOnly) {
    Write-Output $Runtime
    return
}

$DshCli = $env:DSH_CLI
if (-not $DshCli) {
    $Command = Get-Command dsh -ErrorAction SilentlyContinue
    if ($Command) { $DshCli = $Command.Source }
}
if (-not $DshCli -and $IsWindows) {
    $DshCli = Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd'
}
if (-not $DshCli -or -not (Test-Path -LiteralPath $DshCli -PathType Leaf)) {
    throw 'Set DSH_CLI to the path of the DeepSeek Harness CLI.'
}

$ArtifactsDir = Join-Path $PluginRoot 'artifacts'
New-Item -ItemType Directory -Force -Path $ArtifactsDir | Out-Null
Push-Location $PluginRoot
try {
    $Output = npm pack --json --ignore-scripts --pack-destination $ArtifactsDir
    if ($LASTEXITCODE -ne 0) { throw "npm pack failed ($LASTEXITCODE)." }
    $Archive = Join-Path $ArtifactsDir ($Output | ConvertFrom-Json)[0].filename
} finally {
    Pop-Location
}

$Uri = 'file:' + ($Archive -replace '\\', '/')
& $DshCli plugin --profile desktop add $Uri
if ($LASTEXITCODE -ne 0) { throw "DSH installation failed ($LASTEXITCODE)." }

# Keep machine-specific paths outside the npm package and source tree.
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
Set-Content -LiteralPath $DataFile -Value $Runtime -Encoding utf8NoBOM
Write-Host "Path configuration saved to $DataFile. Restart DeepSeek Harness."
