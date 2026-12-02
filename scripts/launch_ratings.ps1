param(
    [switch]$Check,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RatingsArguments
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Join-Path $ProjectRoot 'src') + [IO.Path]::PathSeparator + $env:PYTHONPATH
$Candidates = [System.Collections.Generic.List[string]]::new()
if ($env:SNOOKER_PYTHON) { $Candidates.Add($env:SNOOKER_PYTHON) }
$Candidates.Add((Join-Path $ProjectRoot '.venv\Scripts\python.exe'))
$Candidates.Add((Join-Path (Split-Path -Parent $ProjectRoot) '.venv\Scripts\python.exe'))
$RuntimeFile = Join-Path $ProjectRoot '.snooker-python'
if (Test-Path -LiteralPath $RuntimeFile -PathType Leaf) {
    $Candidates.Add([IO.File]::ReadAllText($RuntimeFile).Trim())
}
foreach ($Command in @(Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
    $Candidates.Add($Command.Source)
}
$Selected = $null
foreach ($Candidate in ($Candidates | Select-Object -Unique)) {
    if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }
    $ErrorActionPreference = 'Continue'
    & $Candidate -c 'import sys; assert (3,10)<=sys.version_info[:2]<(3,14); import scipy,numpy; print(sys.executable)' 2>$null
    $Code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($Code -eq 0) { $Selected = $Candidate; break }
}
if (-not $Selected) {
    Write-Host 'Python >=3.10 with numpy/scipy is required. Set SNOOKER_PYTHON to its python.exe.'
    exit 1
}
$ErrorActionPreference = 'Continue'
& $Selected -c 'import bs4' 2>$null
$ParserCode = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($ParserCode -ne 0) {
    Write-Host 'Installing the new optional ratings parser (beautifulsoup4)...'
    & $Selected -m pip install 'beautifulsoup4>=4.12,<5'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Check) { exit 0 }
& $Selected -u -m snooker_ai.ratings serve --open @RatingsArguments
exit $LASTEXITCODE
