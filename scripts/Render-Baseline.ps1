param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [ValidateSet(1, 2, 4)]
    [int]$DataFactor = 2,
    [switch]$Interactive,
    [switch]$AllowBusyGpu
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$envPrefix = Join-Path $projectRoot '.conda\envs\baseline'
$scene = Join-Path $projectRoot 'data\processed\tandt_truck'
$trainer = Join-Path $projectRoot 'scripts\baseline\simple_trainer.py'
$compat = Join-Path $projectRoot 'scripts\gsplat_compat'
$examples = Join-Path $projectRoot 'external\gsplat\examples'
$pycolmap = Join-Path $projectRoot 'external\pycolmap\pycolmap-cc7ea4b7301720ac29287dbe450952511b32125e'
$nerfview = Join-Path $projectRoot 'external\nerfview\nerfview-4538024fe0d15fd1a0e4d760f3695fc44ca72787'
$python = Join-Path $envPrefix 'python.exe'

if (-not (Test-Path $Checkpoint)) { throw "Checkpoint not found: $Checkpoint" }
if (-not (Test-Path $python)) { throw "Project Python environment not found: $python" }
if (-not (Test-Path (Join-Path $scene 'sparse\0\points3D.bin'))) { throw "COLMAP scene is incomplete: $scene" }
if (-not (Test-Path (Join-Path $pycolmap 'pycolmap\__init__.py'))) { throw "PyCOLMAP snapshot not found: $pycolmap" }
if (-not (Test-Path (Join-Path $nerfview 'nerfview\__init__.py'))) { throw "nerfview snapshot not found: $nerfview" }

$gpu = (& nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
if ($LASTEXITCODE -eq 0 -and $gpu) {
    $values = $gpu -split ',' | ForEach-Object { [int]$_.Trim() }
    $usedMiB, $totalMiB, $utilPercent = $values
    Write-Host "GPU snapshot: ${usedMiB}/${totalMiB} MiB, ${utilPercent}% utilization"
    if (-not $AllowBusyGpu -and ($usedMiB -gt 2048 -or $utilPercent -gt 25)) {
        throw 'GPU is busy; wait for existing workloads to finish or pass -AllowBusyGpu for intentional sharing.'
    }
}

$runId = Get-Date -Format 'yyyyMMdd_HHmmss'
$resultDir = Join-Path $projectRoot "outputs\baseline\render_${runId}"
$logPath = Join-Path $projectRoot "logs\render_${runId}.log"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null

$cacheRoot = Join-Path $projectRoot 'cache'
$env:PATH = (Join-Path $envPrefix 'Library\bin') + ';' + (Join-Path $envPrefix 'Scripts') + ';' + $envPrefix + ';' + $env:PATH
$env:PYTHONPATH = $compat + ';' + $examples + ';' + $pycolmap + ';' + $nerfview
$env:TORCH_EXTENSIONS_DIR = Join-Path $cacheRoot 'torch_extensions'
$env:TEMP = Join-Path $cacheRoot 'tmp'
$env:TMP = $env:TEMP

$arguments = @(
    $trainer,
    'default',
    '--data_dir', $scene,
    '--result_dir', $resultDir,
    '--data_factor', "$DataFactor",
    '--disable_video',
    '--ckpt', (Resolve-Path $Checkpoint).Path
)
if (-not $Interactive) { $arguments += '--disable_viewer' }

Write-Host "Checkpoint: $Checkpoint"
Write-Host "Dataset: $scene"
Write-Host "Rendered test views and metrics: $resultDir"
if ($Interactive) { Write-Host 'Interactive viewer: http://localhost:8080 (press Ctrl+C to stop)' }
Write-Host "Log: $logPath"
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python @arguments 2>&1 | Tee-Object -FilePath $logPath
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $previousErrorActionPreference
Add-Content -Path $logPath -Value "`nProcess exit code: $exitCode"
Write-Host "Process exit code: $exitCode"
exit $exitCode
