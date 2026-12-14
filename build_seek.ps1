# Build a local-only CPython wrapper around official Zstandard 1.5.7.
# Call .\build_seek.ps1 -Zig .\trial\format_zig\ziglang\zig.exe
param([string]$Zig = 'zig.exe', [string]$Python = 'python.exe', [switch]$Pages)
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'trial\official_zstd'
$archive = Join-Path $work 'zstd-1.5.7.tar.gz'
$source = Join-Path $work 'zstd-1.5.7'
$lib = Join-Path $source 'lib'
$seek = Join-Path $source 'contrib\seekable_format'
$output = Join-Path $work '_zstdseek.pyd'
$base = & $Python -c 'import sys; print(sys.base_prefix)'
if ($LASTEXITCODE -ne 0) { throw 'Python not found' }
New-Item -ItemType Directory -Force -Path $work | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri 'https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz' -OutFile $archive
}
# From the official release's zstd-1.5.7.tar.gz.sha256
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne 'eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3') {
    throw 'Official Zstd 1.5.7 source digest mismatch'
}
& tar.exe -xf $archive -C $work zstd-1.5.7/lib zstd-1.5.7/contrib/seekable_format zstd-1.5.7/LICENSE
if ($LASTEXITCODE -ne 0) { throw 'Zstd extraction failed' }
$files = @(
    'common\debug.c', 'common\entropy_common.c', 'common\error_private.c',
    'common\fse_decompress.c', 'common\xxhash.c', 'common\zstd_common.c',
    'decompress\huf_decompress.c', 'decompress\huf_decompress_amd64.S',
    'decompress\zstd_ddict.c', 'decompress\zstd_decompress.c',
    'decompress\zstd_decompress_block.c'
) | ForEach-Object { Join-Path $lib $_ }
if ($Pages) {
    $files += Join-Path $PSScriptRoot 'foldpages.c'
    $output = Join-Path $PSScriptRoot '_foldpages.pyd'
    $cpu = 'baseline'
} else {
    $files += Join-Path $seek 'zstdseek_decompress.c'
    $files += Join-Path $PSScriptRoot 'native_seek.c'
    $cpu = 'native'
}
& $Zig cc -O3 -shared -target x86_64-windows-gnu "-mcpu=$cpu" -DNDEBUG -I "$base\include" -I $seek -I $lib -I "$lib\common" @files "$base\libs\python3.lib" -o $output
if ($LASTEXITCODE -ne 0) { throw 'Zstd reader build failed' }
Get-Item -LiteralPath $output | Select-Object Name, Length
