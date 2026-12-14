# Optional rebuild of the Windows x64 stable-ABI module.
param([string]$Zig = 'zig.exe', [ValidateSet('rows', 'bits', 'pack')][string]$Module = 'rows')
$ErrorActionPreference = 'Stop'
$pythonRoot = python.exe -c "import sys; print(sys.base_prefix)"
if ($LASTEXITCODE -ne 0) { throw 'Python not available' }
$headers = Join-Path $pythonRoot 'include'
$library = Join-Path $pythonRoot 'libs\python3.lib'
$source = Join-Path $PSScriptRoot "fold$Module.c"
$output = Join-Path $PSScriptRoot "_fold$Module.pyd"
if (Test-Path -LiteralPath $output) { throw "Output exists: $output" }
& $Zig cc -O3 -shared -target x86_64-windows-gnu -mcpu=baseline -I $headers $source $library -o $output
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
