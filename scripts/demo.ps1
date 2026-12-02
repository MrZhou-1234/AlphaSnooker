param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$projectPath = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectPath
try {
    & $Python -m snooker_ai plan examples/attack.json --quick --out demo/attack_plan.json --html demo/attack_replay.html
    if ($LASTEXITCODE -ne 0) { throw "Planning failed with exit code $LASTEXITCODE" }
    Write-Output (Join-Path $projectPath 'demo/attack_replay.html')
} finally {
    Pop-Location
}
