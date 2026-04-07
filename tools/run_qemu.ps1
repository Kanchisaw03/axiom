param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CargoArgs
)

# Cargo appends the built binary path to runner commands; this script intentionally
# ignores those args and always boots the bootimage artifact.
$null = $CargoArgs

$TimeoutSeconds = 90
if ($env:AXIOM_QEMU_TIMEOUT_SECONDS) {
    $parsed = 0
    if ([int]::TryParse($env:AXIOM_QEMU_TIMEOUT_SECONDS, [ref]$parsed) -and $parsed -gt 0) {
        $TimeoutSeconds = $parsed
    }
}

$smpCores = [Environment]::ProcessorCount
if ($env:AXIOM_QEMU_SMP) {
    $parsedSmp = 0
    if ([int]::TryParse($env:AXIOM_QEMU_SMP, [ref]$parsedSmp) -and $parsedSmp -gt 0) {
        $smpCores = $parsedSmp
    }
}

$tcgThreadMode = "multi"
if ($env:AXIOM_QEMU_TCG_THREAD) {
    $requestedThreadMode = $env:AXIOM_QEMU_TCG_THREAD.ToLowerInvariant()
    if ($requestedThreadMode -eq "single") {
        $tcgThreadMode = "single"
    }
}

$qemu = "C:/Program Files/qemu/qemu-system-x86_64.exe"
if (-not (Test-Path $qemu)) {
    throw "QEMU executable not found at $qemu"
}

$profile = "debug"
if ($env:AXIOM_BOOT_PROFILE) {
    $requestedProfile = $env:AXIOM_BOOT_PROFILE.ToLowerInvariant()
    if ($requestedProfile -eq "release") {
        $profile = "release"
    }
}

$bootImage = "target/x86_64-unknown-none/$profile/bootimage-axiom.bin"
if (-not (Test-Path $bootImage)) {
    throw "Boot image not found: $bootImage. Run 'cargo +nightly-x86_64-pc-windows-gnu bootimage --$profile' first."
}

$weights = "axiom_weights.img"
if (-not (Test-Path $weights)) {
    # 1 MiB placeholder file-backed virtual disk; safe for host machine.
    fsutil file createnew $weights 1048576 | Out-Null
}

$serialLog = "axiom_serial.log"
$debugLog = "qemu_debug.log"
$bootTraceLog = "axiom_boottrace.log"
Remove-Item $serialLog, $debugLog, $bootTraceLog -ErrorAction SilentlyContinue

# Safety-first runner: headless, bounded runtime, optional host-parallel TCG.
$qemuArgs = @(
    '-drive', "format=raw,file=$bootImage",
    '-drive', "file=$weights,if=none,id=weights,format=raw",
    '-device', 'virtio-blk-pci-transitional,drive=weights',
    '-m', '512M',
    '-smp', "$smpCores",
    '-display', 'none',
    '-monitor', 'none',
    '-serial', "file:$serialLog",
    '-debugcon', "file:$bootTraceLog",
    '-global', 'isa-debugcon.iobase=0xe9',
    '-cpu', 'qemu64',
    '-accel', "tcg,thread=$tcgThreadMode",
    '-snapshot',
    '-no-reboot',
    '-d', 'guest_errors',
    '-D', $debugLog
)

Write-Output "[SAFE-RUN] Boot profile: $profile"
Write-Output "[SAFE-RUN] SMP cores: $smpCores (set AXIOM_QEMU_SMP to override)"
Write-Output "[SAFE-RUN] TCG thread mode: $tcgThreadMode"

$proc = Start-Process -FilePath $qemu -ArgumentList $qemuArgs -PassThru -NoNewWindow
$timedOut = $false
try {
    Wait-Process -Id $proc.Id -Timeout $TimeoutSeconds -ErrorAction Stop
} catch {
    $timedOut = $true
}

if ($timedOut) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Write-Output "[SAFE-RUN] QEMU timed out after $TimeoutSeconds seconds and was stopped."
    if (Test-Path $serialLog) {
        Write-Output "[SAFE-RUN] Serial log: $serialLog"
        Get-Content $serialLog | Select-Object -Last 80
    }
    if (Test-Path $debugLog) {
        Write-Output "[SAFE-RUN] Debug log: $debugLog"
    }
    if (Test-Path $bootTraceLog) {
        Write-Output "[SAFE-RUN] Boot trace: $bootTraceLog"
        Get-Content $bootTraceLog | Select-Object -Last 80
    }
    exit 0
}

if (Test-Path $serialLog) {
    Write-Output "[SAFE-RUN] Serial log: $serialLog"
    Get-Content $serialLog | Select-Object -Last 80
}

if (Test-Path $bootTraceLog) {
    Write-Output "[SAFE-RUN] Boot trace: $bootTraceLog"
    Get-Content $bootTraceLog | Select-Object -Last 80
}

if ($proc.ExitCode -ne 0) {
    Write-Output "[SAFE-RUN] QEMU exited with code $($proc.ExitCode)."
    if (Test-Path $debugLog) {
        Write-Output "[SAFE-RUN] Debug log: $debugLog"
    }
}

exit $proc.ExitCode
