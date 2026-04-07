param(
    [int]$TimeoutSeconds = 45
)

$innerScript = Join-Path $PSScriptRoot "tools\run_qemu_sdl_safe.ps1"
if (-not (Test-Path $innerScript)) {
    throw "Missing script: $innerScript"
}

powershell -NoProfile -ExecutionPolicy Bypass -File $innerScript -TimeoutSeconds $TimeoutSeconds
exit $LASTEXITCODE
