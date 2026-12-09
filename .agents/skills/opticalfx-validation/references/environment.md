# OpticalFX environment

Run PowerShell from the repository root. Use the existing environment when available.

## Initial setup

```powershell
py install --target=.\.venv\.python314 3.14
.\.venv\.python314\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.3.5
```

Activation is optional when using the interpreter path explicitly. GPU tests and benchmarks need Windows, the OpenCL loader and an OpenCL GPU driver. Kernels compile when `OpenCLHighlights` enters its context.

## Tests

From the repository root, the suite can run with

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s rnd/RND-001-highlight-extraction -p 'test_*.py' -v
```

For a focused test, use the prototype as the working directory

```powershell
Set-Location rnd/RND-001-highlight-extraction
..\..\.venv\Scripts\python.exe -m unittest -v test_chromatic
```

The VS Code Python extension uses `.vscode/settings.json` for the interpreter and unittest discovery. Check the actual settings when diagnosing discovery.

## Benchmark JSON

The prototype README lists the commands for each implemented operation. After choosing a command, this PowerShell pattern captures and validates its report from the prototype directory

```powershell
$report = & ..\..\.venv\Scripts\python.exe benchmark.py --defocus
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
$reportText = $report -join [Environment]::NewLine
$parsedReport = $reportText | ConvertFrom-Json -ErrorAction Stop
$reportPath = Join-Path (Get-Location) 'benchmark-defocus-local.json'
[System.IO.File]::WriteAllText(
    $reportPath,
    $reportText + [Environment]::NewLine,
    [System.Text.UTF8Encoding]::new($false)
)
```

Use an output filename appropriate to the measured device and experiment. Inspect the benchmark before running it to understand its scene, timing scope and generated reference files.
