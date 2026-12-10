<#
.SYNOPSIS
    Runs the OpticalFX prototype unit tests with the project interpreter.

.DESCRIPTION
    Uses .venv\Scripts\python.exe, the pinned NumPy 2.3.5 environment that the
    prototype was validated in. Reports the number of tests, the number of
    skips and the GPU that was used.

.EXAMPLE
    powershell -File tools\Test-Prototype.ps1
    powershell -File tools\Test-Prototype.ps1 -Pattern "test_depth_bokeh"
#>
[CmdletBinding()]
param(
    [string] $Pattern = "test_*.py",
    [switch] $Quiet
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "The project interpreter was not found: $python. See .agents\skills\opticalfx-validation\references\environment.md"
}

Set-Location $repoRoot
Write-Host "Running the prototype unit tests"
$arguments = @("-m", "unittest", "discover", "-s", "rnd/RND-001-highlight-extraction", "-p", $Pattern)
if (-not $Quiet) { $arguments += "-v" }

& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "The prototype test suite failed with exit code $LASTEXITCODE" }
