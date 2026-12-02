param(
    [switch]$Check,
    [switch]$Replay,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$GameArguments
)

# ASCII source also works with Windows PowerShell 5.1's default file encoding.
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LaunchDirectory = (Get-Location).Path
Set-Location -LiteralPath $ProjectRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (-not $Replay) {
    $env:NUMBA_CACHE_DIR = Join-Path $ProjectRoot 'work\numba_cache'
}
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
Write-Host ('AlphaSnooker | Project: ' + $ProjectRoot)
$env:PYTHONPATH = (Join-Path $ProjectRoot 'src') + [IO.Path]::PathSeparator + $env:PYTHONPATH

$Candidates = [System.Collections.Generic.List[string]]::new()
if ($env:SNOOKER_PYTHON) { $Candidates.Add($env:SNOOKER_PYTHON) }
$Candidates.Add((Join-Path $ProjectRoot '.venv\Scripts\python.exe'))
$Candidates.Add((Join-Path (Split-Path -Parent $ProjectRoot) '.venv\Scripts\python.exe'))
$RuntimeFile = Join-Path $ProjectRoot '.snooker-python'
if (Test-Path -LiteralPath $RuntimeFile -PathType Leaf) {
    $Candidates.Add([IO.File]::ReadAllText($RuntimeFile).Trim())
}
foreach ($EnvironmentRoot in @($env:VIRTUAL_ENV, $env:CONDA_PREFIX)) {
    if ($EnvironmentRoot) {
        $Candidates.Add((Join-Path $EnvironmentRoot 'Scripts\python.exe'))
        $Candidates.Add((Join-Path $EnvironmentRoot 'python.exe'))
    }
}
foreach ($Command in @(Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
    $Candidates.Add($Command.Source)
}

$Probe = @'
import sys
if not (3, 10) <= sys.version_info[:2] < (3, 14):
    raise RuntimeError('Snooker requires Python >=3.10,<3.14; found ' + sys.version.split()[0])
import scipy.spatial
from pathlib import Path
import snooker_ai
expected = (Path.cwd() / 'src' / 'snooker_ai').resolve()
actual = Path(snooker_ai.__file__).resolve().parent
if actual != expected:
    raise RuntimeError('Unexpected project source: ' + str(actual))
from snooker_ai.physics import import_pooltool
pt = import_pooltool()
print('SNOOKER_OK|' + sys.executable + '|' + sys.version.split()[0] + '|' + pt.__version__)
'@

$SelectedPython = $null
$Seen = @{}
foreach ($Candidate in $Candidates) {
    if (-not $Candidate -or $Seen.ContainsKey($Candidate)) { continue }
    $Seen[$Candidate] = $true
    if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }
    $ErrorActionPreference = 'Continue'
    $ProbeOutput = @(& $Candidate -c $Probe 2>&1)
    $ProbeExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $Success = @($ProbeOutput | ForEach-Object { $_.ToString() } |
        Where-Object { $_.StartsWith('SNOOKER_OK|') })
    if ($ProbeExitCode -eq 0 -and $Success.Count -eq 1) {
        $Details = $Success[0].Split('|')
        $SelectedPython = $Details[1]
        Write-Host ('Python: ' + $SelectedPython)
        Write-Host ('Version: ' + $Details[2] + ' | pooltool: ' + $Details[3])
        break
    }
    Write-Host ('Skipped incomplete environment: ' + $Candidate)
    if ($ProbeOutput.Count) { Write-Host $ProbeOutput[-1].ToString() }
}

if (-not $SelectedPython) {
    Write-Host 'No compatible physics environment found.'
    Write-Host 'Use Python >=3.10,<3.14 (3.12 recommended) with pooltool-billiards==0.6.0.'
    Write-Host 'Set SNOOKER_PYTHON to its python.exe, or put that path in .snooker-python.'
    Write-Host 'See the project README for installation; system Python 3.9 is unsupported.'
    exit 1
}
if ($Check) { exit 0 }
if ($Replay) {
    Set-Location -LiteralPath $LaunchDirectory
    & $SelectedPython -u (Join-Path $ProjectRoot 'tools\replay_server.py') --port 0 @GameArguments
    exit $LASTEXITCODE
}
$Defaults = @('--port', '8766', '--config', (Join-Path $ProjectRoot 'configs\game_v5.json'))
& $SelectedPython -u -m snooker_ai.game @Defaults @GameArguments
exit $LASTEXITCODE
