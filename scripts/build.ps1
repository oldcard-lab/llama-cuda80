# Fetch llama.cpp v1.0.0, apply the patch series, and build the CUDA backend for Fermi (sm_20/sm_21).
# Usage: scripts/build.ps1 [WORK_DIR] [CUDA_DIR]
#   CUDA_DIR is the overlay made by scripts\make-toolkit.ps1 (default C:\cuda-8.0-clang).
# Env: TARGETS, JOBS, CMAKE_CUDA_ARCHITECTURES (20 or 21, default 21), LLVM_DIR (default: C:\Program Files\LLVM\bin),
#      NO_CCACHE=1 disables automatic sccache/ccache use; CCACHE_CUDA=1 opts ccache into CUDA compiler caching.
param(
    [string]$WorkDir = '.\work',
    [string]$CudaDir = 'C:\cuda-8.0-clang'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$work = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
$CudaDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CudaDir)
$llvm = if ($env:LLVM_DIR) { $env:LLVM_DIR } else { 'C:\Program Files\LLVM\bin' }
$llvm = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($llvm)
$src = Join-Path $work 'llama.cpp'
$baseCommit = 'b1b770d90d94cad9e9ea5b993bdbc383a522fb28'
$upstream = 'https://github.com/ggml-org/llama.cpp.git'
$targets = if ($env:TARGETS) { $env:TARGETS } else { 'llama-cli llama-server llama-completion llama-perplexity llama-bench test-backend-ops' }
$clangMajor = if ($env:CLANG_VERSION) { $env:CLANG_VERSION } else { '22' }
$jobs = if ($env:JOBS) { $env:JOBS } else { [Environment]::ProcessorCount }
$arch = if ($env:CMAKE_CUDA_ARCHITECTURES) { $env:CMAKE_CUDA_ARCHITECTURES } else { '21' }
if ($arch -notin @('20', '21')) {
    Write-Output 'CMAKE_CUDA_ARCHITECTURES must be 20 or 21.'
    exit 2
}

foreach ($tool in @('git', 'cmake', 'ninja')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Output "missing tool: $tool"
        exit 2
    }
}
foreach ($compiler in @('clang.exe', 'clang++.exe', 'llvm-rc.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $llvm $compiler))) {
        Write-Output "missing tool: $(Join-Path $llvm $compiler)"
        exit 2
    }
}
$lldLink = Join-Path $llvm 'lld-link.exe'
if (-not (Test-Path -LiteralPath $lldLink)) {
    Write-Output "missing tool: $lldLink"
    exit 2
}
$clangVersion = & (Join-Path $llvm 'clang.exe') --version
if ($LASTEXITCODE -ne 0) { Write-Output "clang version check failed ($LASTEXITCODE)"; exit 2 }
if (($clangVersion -join "`n") -notmatch "(?m)\bversion $([regex]::Escape($clangMajor))(?:\.|\s)") {
    Write-Output "LLVM clang major version $clangMajor is required."
    exit 2
}

if ($CudaDir -match '\s') {
    Write-Output "CUDA_DIR must not contain spaces; create the junction with scripts/install-cuda-10.2.ps1."
    exit 2
}
# OpenMP for the CPU backend. Outside a Visual Studio developer shell CMake cannot find libomp.lib and quietly builds
# without OpenMP, which makes the CPU side (and the CPU reference in test-backend-ops) much slower. Find it with vswhere;
# the runtime, libomp140.x86_64.dll, comes with the Visual C++ redistributable.
$ompLib = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path -LiteralPath $vswhere) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vs) {
        $ompLib = Get-ChildItem -Path (Join-Path $vs 'VC\Tools\MSVC\*\lib\x64\libomp.lib') -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
}
if (-not $ompLib) {
    Write-Output 'libomp.lib not found: install the Visual Studio C++ build tools (x64).'
    exit 2
}

$versionFile = Join-Path $CudaDir 'version.txt'
if (-not (Test-Path -LiteralPath $versionFile) -or ((Get-Content -LiteralPath $versionFile -Raw) -notmatch 'CUDA Version 8\.0')) {
    Write-Output "CUDA 8.0 clang toolkit not found in $CudaDir (scripts\install-cuda-8.0.ps1, then scripts\make-toolkit.ps1)"
    exit 2
}
if (-not (Test-Path -LiteralPath (Join-Path $CudaDir 'cuda8\bin\fatbinary.exe')) -or
    -not (Test-Path -LiteralPath (Join-Path $CudaDir 'bin\fatbinary.exe'))) {
    Write-Output "$CudaDir is not a make-toolkit.ps1 overlay (fatbinary wrapper or cuda8 link missing)"
    exit 2
}

New-Item -ItemType Directory -Force -Path $work | Out-Null
# From here on every native command's exit code is checked. Windows PowerShell 5.1 turns a native command's stderr
# (git and cmake progress) into an error record, which 'Stop' would make fatal.
$ErrorActionPreference = 'Continue'
if (-not (Test-Path -LiteralPath (Join-Path $src '.git'))) {
    & git -c core.autocrlf=false clone --branch v1.0.0 --depth 1 $upstream $src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& git -C $src config core.autocrlf false
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$oldErrorActionPreference = $ErrorActionPreference
$nativePreference = Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue
if ($nativePreference) { $oldNativePreference = $PSNativeCommandUseErrorActionPreference }
try {
    $ErrorActionPreference = 'Continue'
    if ($nativePreference) { $PSNativeCommandUseErrorActionPreference = $false }
    & git -C $src merge-base --is-ancestor $baseCommit HEAD 2>$null
    $ancestorExit = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $oldErrorActionPreference
    if ($nativePreference) { $PSNativeCommandUseErrorActionPreference = $oldNativePreference }
}
if ($ancestorExit -ne 0) {
    Write-Output "$src is not llama.cpp v1.0.0 ($baseCommit); it may be from an older version of this repository."
    Write-Output "Delete $src and run again."
    exit 3
}

$patchFiles = @(Get-ChildItem -LiteralPath (Join-Path $repo 'patches') -Filter '*.patch' -File | Sort-Object Name)
if ($patchFiles.Count -eq 0) {
    Write-Output 'patches directory contains no .patch files.'
    exit 4
}
$sha = [System.Security.Cryptography.SHA256]::Create()
try {
    foreach ($patch in $patchFiles) {
        $bytes = [System.IO.File]::ReadAllBytes($patch.FullName)
        [void]$sha.TransformBlock($bytes, 0, $bytes.Length, $bytes, 0)
    }
    [void]$sha.TransformFinalBlock([byte[]]@(), 0, 0)
    $patchSum = ([BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
}
finally { $sha.Dispose() }

$marker = Join-Path $src '.git\llama-cuda80-series'
$head = & git -C $src rev-parse HEAD
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($head -eq $baseCommit) {
    $patchPaths = @($patchFiles | ForEach-Object { $_.FullName })
    & git -C $src -c user.name=oldcard-lab -c user.email=oldcard-lab@localhost am --keep-cr @patchPaths
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    [System.IO.File]::WriteAllText($marker, $patchSum + "`n", [System.Text.Encoding]::ASCII)
} else {
    $markedSum = if (Test-Path -LiteralPath $marker) { ([string](Get-Content -LiteralPath $marker -Raw)).Trim() } else { '' }
    if ($markedSum -ne $patchSum) {
        Write-Output "$src has a different or partial llama-cuda80 series; use a fresh work directory."
        exit 4
    }
}
# The marker only records which patch files were applied; a later commit or edit in $src would keep it. Build only
# the exact published tree, with no uncommitted changes to tracked files.
$want = (Get-Content -LiteralPath (Join-Path $repo 'patches\MANIFEST.json') -Raw | ConvertFrom-Json).tree
$have = & git -C $src rev-parse 'HEAD^{tree}'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($have -ne $want) {
    Write-Output "$src tree $have is not the series tree $want; use a fresh work directory."
    exit 4
}
$dirty = & git -C $src status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($dirty) {
    Write-Output "$src has uncommitted changes to tracked files; use a fresh work directory."
    exit 4
}

$cudaForward = $CudaDir -replace '\\', '/'
$cmakeArgs = @(
    '-S', $src, '-B', (Join-Path $src 'build'), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$(Join-Path $llvm 'clang.exe')",
    "-DCMAKE_CXX_COMPILER=$(Join-Path $llvm 'clang++.exe')",
    "-DCMAKE_CUDA_COMPILER=$(Join-Path $llvm 'clang++.exe')",
    "-DCMAKE_CUDA_HOST_COMPILER=$(Join-Path $llvm 'clang++.exe')",
    # Windows only: clang's GNU-style driver enables the RC language; LLVM is not on PATH, so name llvm-rc directly.
    "-DCMAKE_RC_COMPILER=$((Join-Path $llvm 'llvm-rc.exe') -replace '\\', '/')",
    "-DCUDAToolkit_ROOT=$cudaForward", "-DCMAKE_CUDA_ARCHITECTURES=$arch",
    "-DCMAKE_CUDA_FLAGS=--cuda-path=$cudaForward --no-cuda-version-check -Wno-unknown-cuda-version -DGGML_CUDA_FERMI",
    # No identical-code folding: with the CUDA 8.0 runtime clang launches kernels through cudaLaunch(<host stub
    # address>), and lld-link's default /OPT:ICF merges the byte-identical stubs of kernels that share a parameter list
    # (template instantiations), so a launch could run another instantiation (wrong results or NaN).
    '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,/OPT:NOICF', '-DCMAKE_EXE_LINKER_FLAGS=-Wl,/OPT:NOICF',
    '-DCMAKE_LINKER_TYPE=LLD', '-DGGML_CUDA=ON', '-DGGML_NATIVE=ON',
    '-DGGML_CUDA_GRAPHS=OFF', '-DGGML_CUDA_FA=OFF', '-DGGML_CUDA_NCCL=OFF', '-DGGML_CUDA_NO_VMM=ON',
    '-DOpenMP_C_FLAGS=-fopenmp=libomp', '-DOpenMP_CXX_FLAGS=-fopenmp=libomp',
    '-DOpenMP_C_LIB_NAMES=libomp', '-DOpenMP_CXX_LIB_NAMES=libomp', "-DOpenMP_libomp_LIBRARY=$($ompLib -replace '\\', '/')",
    '-DLLAMA_BUILD_HTML=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_CURL=OFF',
    '-DLLAMA_BUILD_TESTS=ON', '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_TOOLS=ON'
)
if ($env:NO_CCACHE -ne '1') {
    $cacheTool = Get-Command 'sccache' -ErrorAction SilentlyContinue
    if (-not $cacheTool) { $cacheTool = Get-Command 'ccache' -ErrorAction SilentlyContinue }
    if ($cacheTool) {
        $cachePath = $cacheTool.Source -replace '\\', '/'
        $cmakeArgs += "-DCMAKE_C_COMPILER_LAUNCHER=$cachePath"
        $cmakeArgs += "-DCMAKE_CXX_COMPILER_LAUNCHER=$cachePath"
        if ($cacheTool.Name -match '^ccache(\.exe)?$' -and $env:CCACHE_CUDA -eq '1') {
            $cmakeArgs += "-DCMAKE_CUDA_COMPILER_LAUNCHER=$cachePath"
        }
    }
}
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not (Select-String -LiteralPath (Join-Path $src 'build\CMakeCache.txt') -Pattern '^GGML_OPENMP_ENABLED:INTERNAL=ON$' -Quiet)) {
    Write-Output 'CMake configured the CPU backend without OpenMP; see build\CMakeFiles\CMakeConfigureLog.yaml.'
    exit 3
}

$targetList = @($targets -split '\s+' | Where-Object { $_ })
& cmake --build (Join-Path $src 'build') -j $jobs --target @targetList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output "built: $(Join-Path $src 'build\bin')"
