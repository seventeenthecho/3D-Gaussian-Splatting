$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Tasks = @(
    @{ Name = 'cont360_fdk'; Script = 'reconstruct_cont360.py'; Log = 'cont360_fdk.log' },
    @{ Name = 'seq8x45_cycle_fdk'; Script = 'reconstruct_dynamic_cycles.py'; Log = 'seq8x45_cycle_fdk.log' },
    @{ Name = 'motion_track_estimate'; Script = 'analyze_motion_track.py'; Log = 'analyze_motion_track.log' },
    @{ Name = 'seq8x45_temporal_prior'; Script = 'temporal_tikhonov.py'; Log = 'temporal_tikhonov.log' },
    @{ Name = 'seq8x45_incremental_sirt'; Script = 'incremental_sirt_warmstart.py'; Log = 'incremental_sirt_warmstart.log' }
)
if (-not (Test-Path $Python)) { throw "Isolated Python environment not found: $Python" }
foreach ($Task in $Tasks) {
    $ScriptPath = Join-Path $PSScriptRoot $Task.Script
    $LogPath = Join-Path (Join-Path $ProjectRoot 'logs') $Task.Log
    if (-not (Test-Path $ScriptPath)) { throw "Script not found: $ScriptPath" }
    Write-Host "RUN $($Task.Name)"
    & $Python $ScriptPath 2>&1 | Tee-Object -FilePath $LogPath
    $Code = $LASTEXITCODE
    "EXIT_CODE=$Code" | Tee-Object -FilePath $LogPath -Append
    if ($Code -ne 0) { throw "Task $($Task.Name) failed with exit code $Code; see $LogPath" }
}
Write-Host 'All offline experiment scripts completed. These runs do not represent online X-ray acquisition.'
