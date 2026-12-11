# Run a short Fermi GPU self-test on Windows (counterpart of scripts/test.sh). Supply a small GGUF model and a
# plain-text perplexity fixture.
# Usage: scripts\test.ps1 [-WorkDir .\work] -Model MODEL.gguf -Text TEXT_FILE [-CudaDir C:\cuda-8.0-clang]
param(
    [string]$WorkDir = '.\work',
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Text,
    [string]$CudaDir = 'C:\cuda-8.0-clang'
)
$ErrorActionPreference = 'Stop'
$resolve = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }
$work = & $resolve $WorkDir; $Model = & $resolve $Model; $Text = & $resolve $Text; $CudaDir = & $resolve $CudaDir
$b = Join-Path $work 'llama.cpp\build\bin'
foreach ($p in @((Join-Path $b 'test-backend-ops.exe'), (Join-Path $b 'llama-completion.exe'),
                 (Join-Path $b 'llama-perplexity.exe'), $Model, $Text)) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { Write-Output "required file missing: $p"; exit 2 }
}
# Exit codes are checked below; Windows PowerShell 5.1 would otherwise stop on any native stderr line.
$ErrorActionPreference = 'Continue'
# cudart64_80.dll and cublas64_80.dll come from the toolkit's bin directory.
$env:PATH = "$b;$(Join-Path $CudaDir 'bin');$env:PATH"
$fail = 0

# test-backend-ops exits 0 when an op runs no cases, so a pass also needs "N/N tests passed" with N > 0.
foreach ($op in @('MUL_MAT', 'MUL_MAT_ID', 'IM2COL', 'CONV_2D')) {
    Write-Output "== test-backend-ops $op"
    $out = & (Join-Path $b 'test-backend-ops.exe') -b CUDA0 -o $op 2>&1 | ForEach-Object { "$_" }
    $rc = $LASTEXITCODE
    $out | Where-Object { $_ -match 'tests passed|backends passed' } | ForEach-Object { Write-Output $_ }
    $m = $out | Select-String -Pattern '^\s*(\d+)/(\d+) tests passed' | Select-Object -First 1
    if ($rc -eq 0 -and $m -and $m.Matches[0].Groups[1].Value -eq $m.Matches[0].Groups[2].Value -and [int]$m.Matches[0].Groups[1].Value -gt 0) {
        Write-Output "PASS: test-backend-ops $op ($($m.Matches[0].Groups[1].Value)/$($m.Matches[0].Groups[2].Value))"
    } else {
        Write-Output "FAIL: test-backend-ops $op (exit $rc)"; $fail = 1
    }
}

Write-Output '== greedy generation'
# Generated text (stdout) and log (stderr) are kept apart: pass only with generated words on stdout, the model
# offloaded to the GPU, and no CUDA or load error in the log.
$genOut = [System.IO.Path]::GetTempFileName(); $genLog = "$genOut.log"
$p = Start-Process -FilePath (Join-Path $b 'llama-completion.exe') -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $genOut -RedirectStandardError $genLog -ArgumentList @(
        '-m', "`"$Model`"", '-ngl', '99', '-fa', '0', '-c', '256', '-ub', '32', '-t', '1', '-no-cnv',
        '-p', '"The old graphics card ran"', '-n', '24', '--temp', '0', '--no-display-prompt', '-v')
$gen = Get-Content -LiteralPath $genOut -Raw; $log = Get-Content -LiteralPath $genLog -Raw
if ($p.ExitCode -eq 0 -and $gen -match '[A-Za-z]' -and $log -match 'layer +\d+ assigned to device CUDA0' -and
    $log -notmatch 'CUDA error|failed to (load|create|initialize|allocate)') {
    Write-Output 'PASS: greedy generation'
} else {
    Write-Output 'FAIL: greedy generation'
    Get-Content -LiteralPath $genOut -Tail 5; Get-Content -LiteralPath $genLog -Tail 20
    $fail = 1
}
Remove-Item -LiteralPath $genOut, $genLog -Force -ErrorAction SilentlyContinue

# -b 256: the default 2048-token batch needs a ~300 MiB compute buffer, too much next to a model on a 1 GB card.
Write-Output '== perplexity'
& (Join-Path $b 'llama-perplexity.exe') -m $Model -f $Text -ngl 99 -fa 0 -c 256 -b 256 --chunks 16 -t 1
if ($LASTEXITCODE -eq 0) { Write-Output 'PASS: perplexity' } else { Write-Output 'FAIL: perplexity'; $fail = 1 }
exit $fail
