<#
.SYNOPSIS
    Configure, build and test PixelFlow on Windows (Visual Studio 2022 + MS-MPI).
.EXAMPLE
    .\scripts\build.ps1            # Release build + tests
    .\scripts\build.ps1 -Clean     # wipe build folder first
    .\scripts\build.ps1 -NoTests
#>
param(
    [switch]$Clean,
    [switch]$NoTests,
    [string]$Config = "Release"
)
$ErrorActionPreference = "Stop"
$root  = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"

# Locate cmake: PATH first, then the copy bundled with Visual Studio.
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $cand = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
        if (Test-Path $cand) { $cmake = $cand }
    }
}
if (-not $cmake) { throw "CMake not found. Install CMake or the 'C++ CMake tools' Visual Studio component." }
$ctest = Join-Path (Split-Path $cmake) "ctest.exe"

if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }

$cfgArgs = @("-S", $root, "-B", $build, "-G", "Visual Studio 17 2022", "-A", "x64")

Write-Host "==> Configuring" -ForegroundColor Cyan
& $cmake @cfgArgs
if ($LASTEXITCODE) { throw "configure failed" }

Write-Host "==> Building ($Config)" -ForegroundColor Cyan
& $cmake --build $build --config $Config --parallel
if ($LASTEXITCODE) { throw "build failed" }

$exe = Join-Path $build "bin\$Config\pixelflow.exe"
Write-Host "==> Built $exe" -ForegroundColor Green
& $exe --info

if (-not $NoTests) {
    Write-Host "==> Running tests" -ForegroundColor Cyan
    & $ctest --test-dir $build -C $Config --output-on-failure
    if ($LASTEXITCODE) { throw "tests failed" }
}
