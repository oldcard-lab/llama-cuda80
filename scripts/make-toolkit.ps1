# Make a clang-compatible CUDA 8.0 overlay on Windows (counterpart of make-toolkit.sh). CUDA 8.0 supplies runtime,
# libraries, ptxas and libdevice; only cuda_fp16.h and cuda_fp16.hpp come from CUDA 10.2; device_functions.h/.hpp get
# their two conflicting unsigned-short half helpers removed; bin\fatbinary.exe is the option-translating wrapper.
# Directories are junctions and files hard links (no copies of the toolkit, no administrator rights needed), except
# the edited headers and the wrapper, which are new files.
# Usage: scripts\make-toolkit.ps1 [CUDA8_DIR] [CUDA102_DIR] [OUTPUT_DIR]   (defaults C:\cuda-8.0 C:\cuda-10.2 C:\cuda-8.0-clang)
# Env: LLVM_DIR (default C:\Program Files\LLVM\bin), used to compile the wrapper.
param(
    [string]$Cuda8 = 'C:\cuda-8.0',
    [string]$Cuda102 = 'C:\cuda-10.2',
    [string]$Out = 'C:\cuda-8.0-clang'
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$llvm = if ($env:LLVM_DIR) { $env:LLVM_DIR } else { 'C:\Program Files\LLVM\bin' }
$resolve = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }
$Cuda8 = & $resolve $Cuda8; $Cuda102 = & $resolve $Cuda102; $Out = & $resolve $Out

if ($Out -match '\s') { Write-Output 'OUTPUT_DIR must not contain spaces (CMake splits --cuda-path at a space).'; exit 2 }
foreach ($p in @("$Cuda8\version.txt", "$Cuda8\bin\fatbinary.exe", "$Cuda8\bin\ptxas.exe",
                 "$Cuda8\include\device_functions.h", "$Cuda8\include\device_functions.hpp", "$Cuda8\include\cuda_fp16.h",
                 "$Cuda102\include\cuda_fp16.h", "$Cuda102\include\cuda_fp16.hpp", (Join-Path $llvm 'clang.exe'),
                 (Join-Path $here 'fatbinary-cuda8-wrapper.c'))) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { Write-Output "required file missing: $p"; exit 2 }
}
if ((Get-Content -LiteralPath "$Cuda8\version.txt" -Raw) -notmatch 'CUDA Version 8\.0') { Write-Output "not a CUDA 8.0 toolkit: $Cuda8"; exit 2 }
if ((Get-Content -LiteralPath "$Cuda102\version.txt" -Raw) -notmatch 'CUDA Version 10\.2') { Write-Output "not a CUDA 10.2 toolkit: $Cuda102"; exit 2 }
if (Test-Path -LiteralPath $Out) { Write-Output "output exists; refusing to overwrite: $Out"; exit 2 }

# Resolve junctions so links point at real directories.
$c8 = (Get-Item -LiteralPath $Cuda8).ResolvedTarget; if (-not $c8) { $c8 = $Cuda8 }
$c102 = (Get-Item -LiteralPath $Cuda102).ResolvedTarget; if (-not $c102) { $c102 = $Cuda102 }

function Link-Entry([string]$target, [string]$path) {
    if (Test-Path -LiteralPath $target -PathType Container) {
        New-Item -ItemType Junction -Path $path -Target $target | Out-Null
    } else {
        New-Item -ItemType HardLink -Path $path -Target $target | Out-Null
    }
}

New-Item -ItemType Directory -Path $Out, "$Out\bin", "$Out\include" | Out-Null
foreach ($e in Get-ChildItem -LiteralPath $c8 -Force) {
    if ($e.Name -in @('bin', 'include')) { continue }
    Link-Entry $e.FullName (Join-Path $Out $e.Name)
}
New-Item -ItemType Junction -Path "$Out\cuda8" -Target $c8 | Out-Null
foreach ($e in Get-ChildItem -LiteralPath "$c8\bin" -Force) {
    if ($e.Name -ieq 'fatbinary.exe') { continue }
    Link-Entry $e.FullName (Join-Path "$Out\bin" $e.Name)
}
$skip = @('cuda_fp16.h', 'cuda_fp16.hpp', 'device_functions.h', 'device_functions.hpp', 'host_defines.h')
foreach ($e in Get-ChildItem -LiteralPath "$c8\include" -Force) {
    if ($e.Name -in $skip) { continue }
    Link-Entry $e.FullName (Join-Path "$Out\include" $e.Name)
}
foreach ($h in @('cuda_fp16.h', 'cuda_fp16.hpp')) {
    Copy-Item -LiteralPath (Join-Path "$c102\include" $h) -Destination (Join-Path "$Out\include" $h)
}

# Remove the two unsigned-short half helpers (declaration + definition) that conflict with CUDA 10.2's cuda_fp16.h.
$patterns = @(
    '(?m)^__DEVICE_FUNCTIONS_STATIC_DECL__ unsigned short __float2half_rn\(float f\);\r?\n',
    '(?m)^__DEVICE_FUNCTIONS_STATIC_DECL__ float __half2float\(unsigned short h\);\r?\n',
    '(?m)^__DEVICE_FUNCTIONS_STATIC_DECL__ unsigned short __float2half_rn\(float f\)\r?\n\{\r?\n  return __nv_float2half_rn\(f\);\r?\n\}\r?\n',
    '(?m)^__DEVICE_FUNCTIONS_STATIC_DECL__ float __half2float\(unsigned short h\)\r?\n\{\r?\n  return __nv_half2float\(h\);\r?\n\}\r?\n'
)
foreach ($h in @('device_functions.h', 'device_functions.hpp')) {
    $text = [System.IO.File]::ReadAllText((Join-Path "$c8\include" $h))
    $removed = 0
    foreach ($p in $patterns) {
        $m = [regex]::Matches($text, $p).Count
        if ($m) { $text = [regex]::Replace($text, $p, ''); $removed += $m }
    }
    if ($removed -ne 2) { Write-Output "${h}: expected to remove two unsigned-short half helpers, removed $removed"; exit 3 }
    [System.IO.File]::WriteAllText((Join-Path "$Out\include" $h),
        "/* CUDA 8.0 header with conflicting unsigned-short half helpers removed. */`n" + $text, [System.Text.UTF8Encoding]::new($false))
}

# host_defines.h: under _MSC_VER, CUDA 8.0 spells __launch_bounds__ as a __declspec, which clang ignores, so every
# kernel's launch bounds (register caps) would be dropped and 1024-thread kernels could fail to launch on Fermi.
# Append clang's own attribute after the header's definition (CUDA 10.2's header does the equivalent for clang).
$hd = [System.IO.File]::ReadAllText((Join-Path "$c8\include" 'host_defines.h'))
$anchor = '__annotate__(launch_bounds(__VA_ARGS__))'
if (([regex]::Matches($hd, [regex]::Escape($anchor))).Count -ne 1) { Write-Output 'host_defines.h: launch_bounds definition not found once'; exit 3 }
$fix = "`n#if defined(__clang__) && defined(_MSC_VER)`n#undef __launch_bounds__`n" +
       "#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))`n#endif /* __clang__ && _MSC_VER */"
$hd = $hd.Replace($anchor, $anchor + $fix)
[System.IO.File]::WriteAllText((Join-Path "$Out\include" 'host_defines.h'),
    "/* CUDA 8.0 header; clang on Windows gets the launch_bounds attribute (see make-toolkit.ps1). */`n" + $hd,
    [System.Text.UTF8Encoding]::new($false))

& (Join-Path $llvm 'clang.exe') -O2 -municode -D_CRT_SECURE_NO_WARNINGS -o "$Out\bin\fatbinary.exe" (Join-Path $here 'fatbinary-cuda8-wrapper.c')
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath "$Out\bin\fatbinary.exe")) { Write-Output 'building the fatbinary wrapper failed'; exit 3 }
Write-Output "Created CUDA 8.0 clang toolkit overlay at $Out"
