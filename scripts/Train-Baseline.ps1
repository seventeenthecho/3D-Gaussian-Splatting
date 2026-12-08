param(
    [ValidateRange(1, 30000)]
    [int]$Iterations = 1000,
    [ValidateSet(1, 2, 4)]
    [int]$DataFactor = 2,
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

foreach ($required in @(
    $python,
    $trainer,
    (Join-Path $scene 'images'),
    (Join-Path $scene 'sparse\0\cameras.bin'),
    (Join-Path $scene 'sparse\0\images.bin'),
    (Join-Path $scene 'sparse\0\points3D.bin'),
    (Join-Path $pycolmap 'pycolmap\__init__.py'),
    (Join-Path $nerfview 'nerfview\__init__.py')
)) {
    if (-not (Test-Path $required)) { throw "Required baseline input is missing: $required" }
}

$gpu = (& nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
$preflightLog = Join-Path $projectRoot "logs\baseline_gpu_preflight_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot 'logs') | Out-Null
if ($LASTEXITCODE -eq 0 -and $gpu) {
    $values = $gpu -split ',' | ForEach-Object { [int]$_.Trim() }
    $usedMiB, $totalMiB, $utilPercent = $values
    Write-Host "GPU snapshot: ${usedMiB}/${totalMiB} MiB, ${utilPercent}% utilization"
    Add-Content -Path $preflightLog -Value "$(Get-Date -Format o) GPU snapshot: ${usedMiB}/${totalMiB} MiB, ${utilPercent}% utilization"
    if (-not $AllowBusyGpu -and ($usedMiB -gt 2048 -or $utilPercent -gt 25)) {
        Add-Content -Path $preflightLog -Value "Training blocked before model initialization; thresholds are 2048 MiB and 25%. Exit code: 1"
        throw 'GPU is busy; wait for existing workloads to finish. Use -AllowBusyGpu only when resource sharing is intentional.'
    }
    Add-Content -Path $preflightLog -Value 'GPU preflight allowed; model initialization may proceed.'
}

$runId = Get-Date -Format 'yyyyMMdd_HHmmss'
$runName = "tandt_truck_${Iterations}steps_${runId}"
$resultDir = Join-Path $projectRoot "outputs\baseline\$runName"
$logPath = Join-Path $projectRoot "logs\$runName.log"
New-Item -ItemType Directory -Force -Path $resultDir | Out-Null

$cacheRoot = Join-Path $projectRoot 'cache'
$env:PATH = (Join-Path $envPrefix 'Library\bin') + ';' + (Join-Path $envPrefix 'Scripts') + ';' + $envPrefix + ';' + $env:PATH
$env:PYTHONPATH = $compat + ';' + $examples + ';' + $pycolmap + ';' + $nerfview
$env:PIP_CACHE_DIR = Join-Path $cacheRoot 'pip'
$env:TEMP = Join-Path $cacheRoot 'tmp'
$env:TMP = $env:TEMP
$env:TORCH_EXTENSIONS_DIR = Join-Path $cacheRoot 'torch_extensions'
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:TORCH_EXTENSIONS_DIR | Out-Null

$arguments = @(
    $trainer,
    'default',
    '--data_dir', $scene,
    '--result_dir', $resultDir,
    '--max_steps', "$Iterations",
    '--eval_steps', "$Iterations",
    '--save_steps', "$Iterations",
    '--ply_steps', "$Iterations",
    '--data_factor', "$DataFactor",
    '--disable_viewer',
    '--disable_video',
    '--save_ply'
)

Write-Host "Project: $projectRoot"
Write-Host "Dataset: $scene"
Write-Host "Results: $resultDir"
Write-Host "Log: $logPath"
Write-Host "Command: $python $($arguments -join ' ')"

$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python @arguments 2>&1 | Tee-Object -FilePath $logPath
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $previousErrorActionPreference
Add-Content -Path $logPath -Value "`nProcess exit code: $exitCode"
Write-Host "Process exit code: $exitCode"
exit $exitCode
