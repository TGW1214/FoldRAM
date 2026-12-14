# Optional rebuild of the Windows x64 stable-ABI module.
param([string]$Zig = 'zig.exe')
$ErrorActionPreference = 'Stop'
$pythonRoot = python.exe -c "import sys; print(sys.base_prefix)"
if ($LASTEXITCODE -ne 0) { throw 'Python not available' }
$headers = Join-Path $pythonRoot 'include'
$library = Join-Path $pythonRoot 'libs\python3.lib'
$source = Join-Path $PSScriptRoot 'foldrows.c'
$output = Join-Path $PSScriptRoot '_foldrows.pyd'
if (Test-Path -LiteralPath $output) { throw 'Build in a folder without _foldrows.pyd' }
& $Zig cc -O3 -shared -target x86_64-windows-gnu -I $headers $source $library -o $output
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
