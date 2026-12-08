$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$envPrefix = Join-Path $projectRoot '.conda\envs\baseline'
$python = Join-Path $envPrefix 'python.exe'
$cacheRoot = Join-Path $projectRoot 'cache'
$wheelRoot = Join-Path $cacheRoot 'wheels'
$dependencyWheels = Join-Path $wheelRoot 'gsplat-baseline-wheels'
$torchWheel = Join-Path $wheelRoot 'torch-2.4.1+cu124-cp310-cp310-win_amd64.whl'
$gsplatWheel = Join-Path $projectRoot 'external\gsplat\gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl'
$requirements = Join-Path $projectRoot 'configs\baseline-pip.in'
$logPath = Join-Path $projectRoot 'logs\baseline_install.log'

foreach ($required in @($python, $dependencyWheels, $torchWheel, $gsplatWheel, $requirements)) {
    if (-not (Test-Path $required)) { throw "Required installer input is missing: $required" }
}

$env:PATH = (Join-Path $envPrefix 'Library\bin') + ';' + (Join-Path $envPrefix 'Scripts') + ';' + $envPrefix + ';' + $env:PATH
$env:TEMP = Join-Path $cacheRoot 'tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $cacheRoot 'pip'
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:PIP_CACHE_DIR | Out-Null

$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'

"$(Get-Date -Format o) Install approved local CUDA wheel" | Set-Content $logPath
& $python -m pip install --disable-pip-version-check --no-index --no-deps --log (Join-Path $projectRoot 'logs\pip_torch_install.log') $torchWheel 2>&1 | Tee-Object -Append -FilePath $logPath
$torchExitCode = $LASTEXITCODE
if ($torchExitCode -ne 0) { throw "Torch installation failed with exit code $torchExitCode" }

"$(Get-Date -Format o) Install project runtime dependencies from the local wheelhouse" | Add-Content $logPath
& $python -m pip install --disable-pip-version-check --no-index --find-links $dependencyWheels --log (Join-Path $projectRoot 'logs\pip_dependencies_install.log') -r $requirements 2>&1 | Tee-Object -Append -FilePath $logPath
$dependencyExitCode = $LASTEXITCODE
if ($dependencyExitCode -ne 0) { throw "Dependency installation failed with exit code $dependencyExitCode" }

"$(Get-Date -Format o) Install approved gsplat wheel" | Add-Content $logPath
& $python -m pip install --disable-pip-version-check --no-index --no-deps --log (Join-Path $projectRoot 'logs\pip_gsplat_install.log') $gsplatWheel 2>&1 | Tee-Object -Append -FilePath $logPath
$gsplatExitCode = $LASTEXITCODE
if ($gsplatExitCode -ne 0) { throw "gsplat installation failed with exit code $gsplatExitCode" }

& $python -m pip freeze | Set-Content (Join-Path $projectRoot 'reports\baseline_environment_freeze.txt')
& $python -c "import torch, gsplat, numpy; print('torch',torch.__version__,'CUDA runtime',torch.version.cuda); print('CUDA available',torch.cuda.is_available()); print('gsplat',gsplat.__version__ if hasattr(gsplat,'__version__') else 'imported'); print('numpy',numpy.__version__)" 2>&1 | Tee-Object -Append -FilePath $logPath
$verificationExitCode = $LASTEXITCODE
$ErrorActionPreference = $previousErrorActionPreference
if ($verificationExitCode -ne 0) { throw "Runtime import verification failed with exit code $verificationExitCode" }
Write-Host "Install and import log: $logPath"
