# Exercise the actual install function without modifying Python or making network calls.
$ErrorActionPreference = 'Stop'
$ScriptPath = Join-Path $PSScriptRoot '../packaging/windows/scripts/deploy_windows.ps1'
$ParseErrors = $null
$Tokens = $null
$Root = [System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path -LiteralPath $ScriptPath).Path, [ref]$Tokens, [ref]$ParseErrors
)
if ($ParseErrors) { throw $ParseErrors[0] }
$Fn = $Root.Find({param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -eq 'Invoke-PipInstallWithFallback'
}, $true).Body.GetScriptBlock()

function Invoke-ReviewPip {
    $script:Attempts.Add(($args -join ' '))
    Write-Output 'Example progress from pip'
    $global:LASTEXITCODE = if ($script:Attempts.Count -eq $script:SuccessAt) { 0 } else { 1 }
}

foreach ($Mode in @('official', 'auto', 'cn')) {
    foreach ($SuccessAt in @(0, 1, 2)) {
        $script:Attempts = [System.Collections.Generic.List[string]]::new()
        $Ok = & $Fn -PyExe Invoke-ReviewPip -InstallArgs @('-r', 'requirements.txt') -Mode $Mode -PreferCn $false
        $Expected = $SuccessAt -eq 1 -or ($Mode -ne 'official' -and $SuccessAt -eq 2)
        if ($Ok -isnot [bool] -or $Ok -ne $Expected) { throw "Wrong result in $Mode, expected $Expected" }
        if ($Mode -eq 'official' -and ($Attempts.Count -ne 1 -or $Attempts[0] -notmatch 'https://pypi\.org/simple/')) {
            throw 'Official mode must only use PyPI'
        }
        foreach ($Attempt in $Attempts) {
            if ($Attempt -match '--trusted-host|--extra-index-url' -or $Attempt -notmatch '--isolated') {
                throw "Unexpected pip policy: $Attempt"
            }
        }
    }
}
$global:LASTEXITCODE = 0
Write-Host 'Windows pip retry and failure checks passed.'

# Syntax check all 5 PowerShell scripts under both Windows PowerShell 5.1 and PowerShell 7+
$PsScripts = Get-ChildItem -Path (Join-Path $PSScriptRoot '../packaging/windows/scripts') -Filter '*.ps1'
foreach ($S in $PsScripts) {
    $Errs = $null
    $Toks = $null
    $null = [System.Management.Automation.Language.Parser]::ParseFile($S.FullName, [ref]$Toks, [ref]$Errs)
    if ($Errs -and $Errs.Count -gt 0) {
        throw "PowerShell syntax error in $($S.Name): $($Errs[0])"
    }
}
Write-Host "PowerShell syntax checks passed ($($PsScripts.Count) scripts)."

# End-to-end isolated PS 5.1/7 test of configure_platforms.ps1 (Cursor + Antigravity safe merge & custom rules preservation)
$PyCmd = Get-Command python -ErrorAction SilentlyContinue
$TestPy = if ($env:VISUALOCEAN_TEST_PYTHON -and (Test-Path -LiteralPath $env:VISUALOCEAN_TEST_PYTHON)) {
    $env:VISUALOCEAN_TEST_PYTHON
} elseif ($PyCmd) {
    $PyCmd.Source
} else {
    $null
}
if ($TestPy) {
    $TmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("vo-inst-test-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    $FakePkg = Join-Path $TmpRoot 'pkg'
    $FakeHome = Join-Path $TmpRoot 'home'
    $FakeData = Join-Path $FakeHome '.visualocean'
    try {
        New-Item -ItemType Directory -Force -Path (Join-Path $FakePkg 'scripts'), (Join-Path $FakePkg 'plugins'), (Join-Path $FakeHome '.cursor'), (Join-Path $FakeHome '.gemini\config\plugins\visualocean\rules') | Out-Null
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../packaging/windows/scripts/configure_platforms.ps1') -Destination (Join-Path $FakePkg 'scripts\configure_platforms.ps1')
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../packaging/windows/scripts/merge_mcp_config.py') -Destination (Join-Path $FakePkg 'scripts\merge_mcp_config.py')
        Copy-Item -Path (Join-Path $PSScriptRoot '../plugins/antigravity-visualocean') -Destination (Join-Path $FakePkg 'plugins\antigravity-visualocean') -Recurse -Force
        Copy-Item -Path (Join-Path $PSScriptRoot '../plugins/cursor-visualocean') -Destination (Join-Path $FakePkg 'plugins\cursor-visualocean') -Recurse -Force

        $Utf8 = New-Object System.Text.UTF8Encoding($false)
        $Configure = Join-Path $FakePkg 'scripts\configure_platforms.ps1'
        $CursorPath = Join-Path $FakeHome '.cursor\mcp.json'
        $AgyDir = Join-Path $FakeHome '.gemini\config\plugins\visualocean'
        $AgyPath = Join-Path $AgyDir 'mcp_config.json'
        $DshPath = Join-Path $FakeData 'dsh.json'
        $MockCli = Join-Path $TmpRoot 'mock-dsh.cmd'
        $Called = Join-Path $FakeData 'called'
        $Artifacts = Join-Path $FakePkg 'plugins\dsh-visual-ocean\artifacts'
        New-Item -ItemType Directory -Force -Path $FakeData, $Artifacts | Out-Null
        New-Item -ItemType File -Path (Join-Path $Artifacts 'dsh-visual-ocean-6.4.0.tgz') | Out-Null
        [IO.File]::WriteAllText($MockCli, @'
@echo off
echo called>>"%VISUALOCEAN_DATA_DIR%\called"
if not exist "%VISUALOCEAN_DATA_DIR%\dsh.json.*.bak" exit /b 8
if exist "%VISUALOCEAN_DATA_DIR%\fail" exit /b 9
exit /b 0
'@, $Utf8)
        $Params = @{ PackageRoot=$FakePkg; PythonExe=$TestPy; UserHome=$FakeHome; DshCli=$MockCli; NonInteractive=$true }
        $OldEnv = @{}
        foreach ($Key in 'USERPROFILE','HOME','APPDATA','LOCALAPPDATA','VISUALOCEAN_DATA_DIR') {
            $OldEnv[$Key] = [Environment]::GetEnvironmentVariable($Key)
        }
        try {
            $env:USERPROFILE = $env:HOME = $FakeHome
            $env:APPDATA = $env:LOCALAPPDATA = $FakeData
            $env:VISUALOCEAN_DATA_DIR = $FakeData
            function Assert-Rejected([string]$Platform, [string]$Path, [string]$Text) {
                [IO.File]::WriteAllText($Path, $Text, $Utf8)
                $Before = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Path))
                $Failed = $false
                try { & $Configure @Params -Targets $Platform 2>$null } catch { $Failed = $true }
                if (-not $Failed -or [Convert]::ToBase64String([IO.File]::ReadAllBytes($Path)) -cne $Before) {
                    throw "Expected rejection without rewriting $Path for $Text"
                }
            }
            Assert-Rejected cursor $CursorPath '{ INVALID JSON'
            Assert-Rejected cursor $CursorPath '{"mcpServers":{"visualocean":null}}'
            Assert-Rejected cursor $CursorPath '{"mcpServers":{"visualocean":{"env":{"a":"1","a":"2"}}}}'
            [IO.File]::WriteAllText((Join-Path $AgyDir 'plugin.json'), 'old plugin', $Utf8)
            [IO.File]::WriteAllText((Join-Path $AgyDir 'rules\AGENTS.md'), "# User custom rule 保留自定义规则`n", $Utf8)
            Assert-Rejected antigravity $AgyPath '{broken'
            Assert-Rejected antigravity $AgyPath '{"mcpServers":{"visualocean":{"env":[]}}}'
            if ([IO.File]::ReadAllText((Join-Path $AgyDir 'plugin.json')) -cne 'old plugin' -or
                @(Get-ChildItem -LiteralPath $AgyDir -Recurse -Force).Count -ne 4) {
                throw 'Invalid Antigravity config caused partial plugin update'
            }
            Assert-Rejected dsh $DshPath '{broken'
            Assert-Rejected dsh $DshPath '{"pythonPath":[],"extra":true}'
            Assert-Rejected dsh $DshPath '{"a":1,"a":2}'
            if (Test-Path -LiteralPath $Called) { throw 'DSH ran before validation' }
            Remove-Item -Path (Join-Path $FakeData 'dsh.json.*.bak') -ErrorAction SilentlyContinue

            $Entry = '"visualocean":{"type":"sse","url":"old","serverUrl":"old","headers":{},"args":[],"disabled":true,"timeout":99,"extra":[1],"env":{"VISUALOCEAN_SCOPE":"自定义","HF_ENDPOINT":"saved","PYTHONPATH":"old","VISUALOCEAN_HIDE_APP_TOOLS":"0"}}'
            [IO.File]::WriteAllText($CursorPath, ('{"customKey":"保留中文","mcpServers":{"keep_me":{"command":"node","args":["a.js"],"env":{"TAG":"原有服务"}},' + $Entry + '}}'), $Utf8)
            [IO.File]::WriteAllText($AgyPath, ('{"extraMeta":"保留元信息","mcpServers":{"other_agy":{"command":"python","args":["b.py"]},' + $Entry + '}}'), $Utf8)
            $DshText = '{"alpha11Root":"old","pythonPath":"old","hfEndpoint":"saved","custom":{"text":"保留"}}'
            $FailMarker = Join-Path $FakeData 'fail'
            New-Item -ItemType File -Path $FailMarker | Out-Null
            Assert-Rejected dsh $DshPath $DshText
            if (-not (Test-Path -LiteralPath $Called)) { throw 'Mock DSH was not invoked' }
            Remove-Item -LiteralPath $FailMarker, $Called, $DshPath
            Remove-Item -Path (Join-Path $FakeData 'dsh.json.*.bak')

            # Reconfigure a -UseExistingPython deployment without .venv or dsh.json.
            $Params.Remove('PythonExe')
            [IO.File]::WriteAllText((Join-Path $FakePkg 'generated_configs\python_path.txt'), $TestPy, $Utf8)
            & $Configure @Params -Targets 'cursor,antigravity' -DefaultHfEndpoint 'auto'
            [IO.File]::WriteAllText($DshPath, $DshText, $Utf8)
            & $Configure @Params -Targets 'dsh' -DefaultHfEndpoint 'auto'
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $Called)) { throw 'Mock DSH registration failed' }

            # Verify deploy_windows.ps1 runtime_settings.json preservation via merge_mcp_config.py merge-settings
            $RtPath = Join-Path $FakeData 'runtime_settings.json'
            $RtExisting = '{"active_character":"Custom_Char","interference_strength":42,"creator_mode":"pro","service_status":"standby"}'
            [System.IO.File]::WriteAllText($RtPath, $RtExisting, $Utf8)
            $DefaultsB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes('{"active_character":"B1_27yr_V6.4","interference_strength":100,"service_status":"running"}'))
            $ExplicitB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes('{}'))
            & $TestPy (Join-Path $FakePkg 'scripts\merge_mcp_config.py') merge-settings --target $RtPath --defaults-b64 $DefaultsB64 --explicit-b64 $ExplicitB64 --backup-id 'test1234' | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "merge-settings failed (exit=$LASTEXITCODE)" }
            $RtAfter = & $TestPy -c "import json; print(json.dumps(json.loads(open(r'$RtPath', encoding='utf-8').read()), sort_keys=True))"
            if ($RtAfter -notmatch '"active_character": "Custom_Char"' -or $RtAfter -notmatch '"interference_strength": 42' -or $RtAfter -notmatch '"service_status": "standby"') {
                throw "merge-settings overwrote existing user settings: $RtAfter"
            }
            $Backup = Get-ChildItem -Path (Join-Path $FakeData 'dsh.json.*.bak')
            if ([IO.File]::ReadAllText($Backup.FullName) -cne $DshText) { throw 'Wrong DSH backup' }

            # Verify via Python: UTF-8 no-BOM, existing fields, custom rules and backups.
            $VerifyPy = @"
import json
from pathlib import Path
home = Path(r'$FakeHome')
data = Path(r'$FakeData')
cur_p = home / '.cursor' / 'mcp.json'
cur_b = cur_p.read_bytes()
assert not cur_b.startswith(b'\xef\xbb\xbf'), 'Cursor mcp.json has UTF-8 BOM'
cur = json.loads(cur_b.decode('utf-8'))
assert cur['customKey'] == '保留中文', cur
assert cur['mcpServers']['keep_me']['env']['TAG'] == '原有服务', cur
assert cur['mcpServers']['visualocean']['env']['VISUALOCEAN_HIDE_APP_TOOLS'] == '1', cur
assert list(cur_p.parent.glob('mcp.json.*.bak')), 'Missing Cursor backup'

agy_dir = home / '.gemini' / 'config' / 'plugins' / 'visualocean'
agy_p = agy_dir / 'mcp_config.json'
agy_b = agy_p.read_bytes()
assert not agy_b.startswith(b'\xef\xbb\xbf'), 'Antigravity mcp_config.json has UTF-8 BOM'
agy = json.loads(agy_b.decode('utf-8'))
assert agy['extraMeta'] == '保留元信息', agy
assert agy['mcpServers']['other_agy']['command'] == 'python', agy
assert 'visualocean' in agy['mcpServers'], agy
assert list(agy_dir.glob('mcp_config.json.*.bak')), 'Missing Antigravity JSON backup'
assert '保留自定义规则' in (agy_dir / 'rules' / 'AGENTS.md').read_text(encoding='utf-8'), 'Custom AGENTS.md overwritten!'
assert (agy_dir / 'rules' / 'AGENTS.default-6.4.0.md').is_file()
assert any((d / 'plugin.json').read_bytes() == b'old plugin' for d in (data / 'backups').glob('antigravity-visualocean-*'))
assert (agy_dir / 'plugin.json').read_bytes() != b'old plugin'
assert 'VISUALOCEAN_HIDE_APP_TOOLS' not in agy['mcpServers']['visualocean']['env']
for config in (cur, agy):
    entry = config['mcpServers']['visualocean']
    assert entry['disabled'] is True and entry['timeout'] == 99 and entry['extra'] == [1], entry
    assert not {'type','url','serverUrl','headers'}.intersection(entry), entry
    assert entry['command'] == Path(r'$TestPy').as_posix() and entry['args'] == ['-u','-m','v6.visualocean_v6_mcp']
    env = entry['env']
    assert env['VISUALOCEAN_SCOPE'] == '自定义' and env['HF_ENDPOINT'] == 'saved'
    assert env['PYTHONPATH'] == env['VISUALOCEAN_ROOT'] == Path(r'$FakePkg').as_posix()
dsh = json.loads((data / 'dsh.json').read_text(encoding='utf-8'))
assert dsh == dict(alpha11Root=r'$FakePkg', pythonPath=r'$TestPy', hfEndpoint='saved', custom=dict(text='保留')), dsh
print('ISOLATED_PLATFORM_CONFIG_OK')
"@
            $VerOut = & $TestPy -c $VerifyPy
            if ($LASTEXITCODE -ne 0 -or ($VerOut -join "`n") -notmatch 'ISOLATED_PLATFORM_CONFIG_OK') {
                throw "Isolated configure_platforms verification failed: $VerOut"
            }
            & $Configure @Params -Targets 'cursor,antigravity,dsh' -HfEndpoint 'explicit'
            foreach ($Path in $CursorPath, $AgyPath) {
                $Doc = [IO.File]::ReadAllText($Path) | ConvertFrom-Json
                if ($Doc.mcpServers.visualocean.env.HF_ENDPOINT -ne 'explicit') { throw "Endpoint not updated: $Path" }
            }
            if (([IO.File]::ReadAllText($DshPath) | ConvertFrom-Json).hfEndpoint -ne 'explicit') { throw 'DSH endpoint not updated' }
            Write-Host "Isolated Cursor, Antigravity and mock DSH checks passed on PS $($PSVersionTable.PSVersion)."
        } finally {
            foreach ($Key in $OldEnv.Keys) { [Environment]::SetEnvironmentVariable($Key, $OldEnv[$Key]) }
        }
    } finally {
        Remove-Item -LiteralPath $TmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
