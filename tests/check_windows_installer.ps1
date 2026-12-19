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
