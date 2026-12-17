$ErrorActionPreference = 'Stop'

$repo_dir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$docker = (Get-Command docker.exe -ErrorAction SilentlyContinue).Source
if (-not $docker) {
    $docker = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin\docker.exe'
}
if (-not (Test-Path -LiteralPath $docker)) {
    throw 'Docker CLI not found. Start Docker Desktop and install its CLI first.'
}

$engine_type = (& $docker info --format '{{.OSType}}' | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $engine_type -ne 'linux') {
    throw 'Docker Linux engine is not running. Start Docker Desktop with the WSL 2 backend.'
}

$mount = "type=bind,source=${repo_dir},target=/workspace"
& $docker run --rm --mount $mount --workdir /workspace ubuntu:24.04 `
    bash -lc 'apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -qq -y --no-install-recommends build-essential cmake file libgtest-dev && bash tools/build-linux.sh'
if ($LASTEXITCODE -ne 0) {
    throw "Kubuntu test build failed (Docker exit code $LASTEXITCODE)."
}
