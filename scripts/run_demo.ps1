<#
.SYNOPSIS
    Live demo: runs the same workload in all four PixelFlow modes and prints a comparison.
.EXAMPLE
    .\scripts\run_demo.ps1
    .\scripts\run_demo.ps1 -Size 4096x4096 -Workers 4
    .\scripts\run_demo.ps1 -Image photo.bmp
#>
param(
    [string]$Size = "3072x3072",
    [string]$Image = "",
    [int]$Workers = [Environment]::ProcessorCount,
    [string]$Filters = "grayscale,blur,sharpen,edge"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $root "build\bin\Release\pixelflow.exe"
if (-not (Test-Path $exe)) { throw "Build first: .\scripts\build.ps1" }

$mpiexec = (Get-Command mpiexec -ErrorAction SilentlyContinue).Source
if (-not $mpiexec -and (Test-Path "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")) {
    $mpiexec = "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
}

$out = Join-Path $root "results\demo"
New-Item -ItemType Directory -Force $out | Out-Null
$src = if ($Image) { @("-i", $Image) } else { @("-g", $Size) }
$half = [Math]::Max(1, [int]($Workers / 2))

$runs = @(
    @{ Name = "Sequential";                     Pre = @();                          Args = @("-m", "seq") },
    @{ Name = "OpenMP ($Workers threads)";      Pre = @();                          Args = @("-m", "omp", "-t", $Workers) },
    @{ Name = "MPI ($Workers processes)";       Pre = @($mpiexec, "-n", $Workers);  Args = @("-m", "mpi") },
    @{ Name = "Hybrid (2 procs x $half thr)";   Pre = @($mpiexec, "-n", 2);         Args = @("-m", "hybrid", "-t", $half) }
)

$rows = @()
$seqMs = $null
foreach ($r in $runs) {
    if ($r.Pre.Count -gt 0 -and -not $mpiexec) { Write-Warning "mpiexec not found - skipping $($r.Name)"; continue }
    $tag = ($r.Args[1])
    $json = Join-Path $out "$tag.json"
    $cmd = @($exe) + $src + $r.Args + @("-f", $Filters, "-r", "3", "-w", "1", "--verify", "-q",
                                        "-o", (Join-Path $out "$tag.bmp"), "--report", $json)
    Write-Host ("Running {0,-32}" -f $r.Name) -NoNewline
    if ($r.Pre.Count -gt 0) { & $r.Pre[0] $r.Pre[1..($r.Pre.Count-1)] @cmd } else { & $cmd[0] $cmd[1..($cmd.Count-1)] }
    $j = Get-Content $json -Raw | ConvertFrom-Json
    Write-Host ("{0,10:N1} ms" -f $j.timings_ms.total) -ForegroundColor Green
    if ($null -eq $seqMs) { $seqMs = $j.timings_ms.total }   # first row = sequential baseline
    $speedup = $seqMs / $j.timings_ms.total
    $rows += [pscustomobject]@{
        Mode         = $r.Name
        "Time (ms)"  = [Math]::Round($j.timings_ms.total, 1)
        "Comm (ms)"  = [Math]::Round($j.timings_ms.communication, 1)
        Speedup      = "{0:N2}x" -f $speedup
        Efficiency   = "{0:N0}%" -f (100 * $speedup / $j.workers)
        Output       = $(if ($j.verification.image_identical) { "identical" } else { "MISMATCH" })
    }
}
""
$rows | Format-Table -AutoSize
"Output images and JSON reports: $out"
