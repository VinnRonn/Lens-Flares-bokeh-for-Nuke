<#
.SYNOPSIS
    Builds and tests the OpticalFX OFX probe without requiring cmake on PATH.

.DESCRIPTION
    Locates Visual Studio with vswhere, imports the MSVC x64 environment into
    the current process and drives CMake through the ninja-release preset.

    The build directory build/ninja-release is separate from build/vs, which
    CMake Tools uses in VS Code, so an agent build and an IDE build never
    share a CMake cache.

    Use this script from Codex and from a plain terminal. It needs no PATH
    changes and works on any machine with Visual Studio installed.

.EXAMPLE
    powershell -File tools\build.ps1
    powershell -File tools\build.ps1 -NoTest
#>
param(
    [switch] $NoTest,
    [switch] $VerboseBuild,
    [switch] $OpenCL,
    [string] $OpenCLHeadersPath
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

function Find-VsTools {
    $vswhereCandidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\Installer\vswhere.exe")
    )
    $vswhere = $vswhereCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $vswhere) { throw "vswhere.exe was not found; install Visual Studio with the C++ workload." }

    $installation = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $installation) { throw "No Visual Studio installation with the MSVC C++ tools was found." }

    $cmakeBin = Join-Path $installation "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    $ninjaDir = Join-Path $installation "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    $vcvars = Join-Path $installation "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path -LiteralPath (Join-Path $cmakeBin "cmake.exe"))) { throw "cmake.exe was not found in $cmakeBin" }
    if (-not (Test-Path -LiteralPath $vcvars)) { throw "vcvars64.bat was not found in $installation" }

    return @{
        Cmake = Join-Path $cmakeBin "cmake.exe"
        CTest = Join-Path $cmakeBin "ctest.exe"
        NinjaDir = $ninjaDir
        VcVars = $vcvars
    }
}

function Import-MsvcEnvironment([string] $vcvars) {
    $quote = [char]34
    $dump = & cmd.exe /d /c ($quote + $vcvars + $quote + " && set")
    foreach ($line in $dump) {
        if ($line -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$tools = Find-VsTools
Import-MsvcEnvironment $tools.VcVars
$env:PATH = $tools.NinjaDir + ";" + $env:PATH

Write-Host ("Building the OpticalFX OFX probe in " + $repoRoot)
$openClFlag = "-DOPTICALFX_ENABLE_OPENCL:BOOL=$($OpenCL.IsPresent.ToString().ToUpperInvariant())"
$configureArguments = @('--preset', 'ninja-release', $openClFlag)
if ($OpenCLHeadersPath) {
    $headersPath = (Resolve-Path -LiteralPath $OpenCLHeadersPath).Path.Replace('\', '/')
    if (-not (Test-Path -LiteralPath (Join-Path $headersPath 'CL/cl.h'))) {
        throw "OpenCL headers not found at $headersPath/CL/cl.h"
    }
    $configureArguments += "-DFETCHCONTENT_SOURCE_DIR_OPENCL_HEADERS:PATH=$headersPath"
}
& $tools.Cmake @configureArguments
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE" }

$buildArguments = @("--build", "--preset", "ninja-release")
if ($VerboseBuild) { $buildArguments += "--verbose" }
& $tools.Cmake @buildArguments
if ($LASTEXITCODE -ne 0) { throw "CMake build failed with exit code $LASTEXITCODE" }

if (-not $NoTest) {
    Write-Host "Running the OFX export check"
    & $tools.CTest --preset ninja-release --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "CTest failed with exit code $LASTEXITCODE" }
}

$bundle = Join-Path $repoRoot "build\ninja-release\OpticalFXProbe.ofx.bundle\Contents\Win64\OpticalFXProbe.ofx"
if (Test-Path -LiteralPath $bundle) {
    Write-Host ("Bundle: " + $bundle)
    Write-Host ("Size:   " + [math]::Round((Get-Item $bundle).Length / 1KB, 1) + " KB")
}
