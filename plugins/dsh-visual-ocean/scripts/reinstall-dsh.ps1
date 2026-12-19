[CmdletBinding()]
param(
    [string]$Root = $env:VISUALOCEAN_ROOT,
    [string]$PythonPath = $env:VISUALOCEAN_PYTHON,
    [string]$Profile = 'desktop',
    [string]$HfEndpoint = $env:HF_ENDPOINT,
    [switch]$Repack,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$IsWinPlatform = ($env:OS -eq 'Windows_NT') -or ([System.Environment]::OSVersion.Platform -eq 'Win32NT')
$PluginRoot = Split-Path -Parent $PSScriptRoot
if (-not $Root) { $Root = Join-Path $PluginRoot '..\..' }
$Root = (Resolve-Path -LiteralPath $Root).Path
if (-not (Test-Path -LiteralPath (Join-Path $Root 'v6/visualocean_v6_mcp.py') -PathType Leaf)) {
    throw 'Pass -Root with the path to your VisualOcean checkout.'
}
if (-not $PythonPath) {
    $RelPy = if ($IsWinPlatform) { '.venv\Scripts\python.exe' } else { '.venv/bin/python' }
    $PythonPath = Join-Path $Root $RelPy
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Python executable missing at $PythonPath. Create .venv or pass -PythonPath."
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path
$DataDir = if ($env:VISUALOCEAN_DATA_DIR) { $env:VISUALOCEAN_DATA_DIR } else { Join-Path $HOME '.visualocean' }
$DataFile = Join-Path $DataDir 'dsh.json'
$RuntimeMap = [ordered]@{ alpha11Root = $Root; pythonPath = $PythonPath }
if ($HfEndpoint -and $HfEndpoint.Trim()) {
    $RuntimeMap['hfEndpoint'] = $HfEndpoint.Trim()
}
$Runtime = $RuntimeMap | ConvertTo-Json
if ($CheckOnly) {
    Write-Output $Runtime
    return
}

$DshCli = $env:DSH_CLI
if (-not $DshCli) {
    $Command = Get-Command dsh -ErrorAction SilentlyContinue
    if ($Command) { $DshCli = $Command.Source }
}
if (-not $DshCli -and $IsWinPlatform) {
    $Candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd'),
        (Join-Path $env:ProgramFiles 'DeepSeek Harness\resources\runtime\cli\bin\dsh.cmd')
    )
    foreach ($Cand in $Candidates) {
        if ($Cand -and (Test-Path -LiteralPath $Cand -PathType Leaf)) {
            $DshCli = $Cand
            break
        }
    }
}
if (-not $DshCli -or -not (Test-Path -LiteralPath $DshCli -PathType Leaf)) {
    throw 'Set DSH_CLI to the path of the DeepSeek Harness CLI.'
}

$PkgJson = Get-Content -LiteralPath (Join-Path $PluginRoot 'package.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$ArtifactsDir = Join-Path $PluginRoot 'artifacts'
New-Item -ItemType Directory -Force -Path $ArtifactsDir | Out-Null
$PrebuiltArchive = Join-Path $ArtifactsDir ("{0}-{1}.tgz" -f $PkgJson.name, $PkgJson.visualoceanVersion)

$UsePrebuilt = $false
if (-not $Repack -and (Test-Path -LiteralPath $PrebuiltArchive -PathType Leaf)) {
    # A checkout upgraded in place may still contain the previous four-part npm version.
    $CheckManifest = @'
import json, sys, tarfile
try:
    with tarfile.open(sys.argv[1], 'r:gz') as archive:
        manifest = json.loads(archive.extractfile('package/package.json').read(65536))
    print('ok' if (manifest.get('name'), manifest.get('version')) == tuple(sys.argv[2:]) else 'stale')
except (OSError, ValueError, KeyError, AttributeError, tarfile.TarError):
    print('stale')
'@
    $UsePrebuilt = (& $PythonPath -I -c $CheckManifest $PrebuiltArchive $PkgJson.name $PkgJson.version) -eq 'ok'
}
if ($UsePrebuilt) {
    $Archive = (Resolve-Path -LiteralPath $PrebuiltArchive).Path
} else {
    Push-Location $PluginRoot
    try {
        $Output = npm pack --json --ignore-scripts --pack-destination $ArtifactsDir
        if ($LASTEXITCODE -ne 0) { throw "npm pack failed ($LASTEXITCODE)." }
        $Packed = Join-Path $ArtifactsDir ($Output | ConvertFrom-Json)[0].filename
        # Use the public release filename even when npm requires a three-part SemVer.
        if ($Packed -ne $PrebuiltArchive) {
            Move-Item -LiteralPath $Packed -Destination $PrebuiltArchive -Force
        }
        $Archive = $PrebuiltArchive
    } finally {
        Pop-Location
    }
}

$Uri = 'file:' + ($Archive -replace '\\', '/')
& $DshCli plugin --profile $Profile add $Uri
if ($LASTEXITCODE -ne 0) { throw "DSH installation failed ($LASTEXITCODE)." }

# Keep machine-specific paths outside the npm package and source tree (UTF-8 without BOM, PS 5.1 & 7 compatible).
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($DataFile, $Runtime, $Utf8NoBom)
Write-Host "Path configuration saved to $DataFile. Restart DeepSeek Harness."
