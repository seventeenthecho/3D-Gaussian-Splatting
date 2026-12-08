$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Script = Join-Path $PSScriptRoot 'reconstruct_static_fdk.py'
$Log = Join-Path $ProjectRoot 'logs\static_fdk.log'
if (-not (Test-Path $Python)) { throw "Isolated Python environment not found: $Python" }
if (-not (Test-Path $Script)) { throw "Reconstruction script not found: $Script" }
& $Python $Script 2>&1 | Tee-Object -FilePath $Log
$Code = $LASTEXITCODE
"EXIT_CODE=$Code" | Tee-Object -FilePath $Log -Append
exit $Code
