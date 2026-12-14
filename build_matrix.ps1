# Build on the target PC. The local DLL uses that CPU's instruction set.
param([string]$Zig = 'zig.exe')
$ErrorActionPreference = 'Stop'
$output = Join-Path $PSScriptRoot 'foldmatrix_cpu.dll'
$source = Join-Path $PSScriptRoot 'foldmatrix.c'
& $Zig cc -O3 -shared -target x86_64-windows-gnu -mcpu=native -ffp-contract=off $source -o $output
if ($LASTEXITCODE -ne 0) { throw 'Native matrix build failed' }
