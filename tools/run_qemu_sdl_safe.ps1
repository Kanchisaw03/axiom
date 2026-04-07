param(
    [int]$TimeoutSeconds = 45
)

$qemu = "C:/Program Files/qemu/qemu-system-x86_64.exe"
if (-not (Test-Path $qemu)) {
    throw "QEMU executable not found at $qemu"
}

$bootImage = "target/x86_64-unknown-none/debug/bootimage-axiom.bin"
if (-not (Test-Path $bootImage)) {
    throw "Boot image not found: $bootImage"
}

$weights = "axiom_weights.img"
if (-not (Test-Path $weights)) {
    throw "Weights image not found: $weights"
}

$serialLog = "axiom_serial.log"
$debugLog = "qemu_debug.log"
$bootTraceLog = "axiom_boottrace.log"
$stdoutLog = "qemu_sdl_stdout.log"
$stderrLog = "qemu_sdl_stderr.log"
Remove-Item $serialLog, $debugLog, $bootTraceLog, $stdoutLog, $stderrLog -ErrorAction SilentlyContinue

$qemuArgs = @(
    '-drive', "format=raw,file=$bootImage",
    '-drive', "file=$weights,if=none,id=weights,format=raw,snapshot=on",
    '-device', 'virtio-blk-pci-transitional,drive=weights',
    '-boot', 'order=c',
    '-m', '512M',
    '-smp', '1',
    '-cpu', 'qemu64',
    '-accel', 'tcg,thread=single',
    '-no-shutdown',
    '-display', 'sdl',
    '-serial', "file:$serialLog",
    '-debugcon', "file:$bootTraceLog",
    '-global', 'isa-debugcon.iobase=0xe9',
    '-d', 'guest_errors',
    '-D', $debugLog
)

$proc = Start-Process -FilePath $qemu -ArgumentList $qemuArgs -PassThru -NoNewWindow -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
$timedOut = $false
try {
    Wait-Process -Id $proc.Id -Timeout $TimeoutSeconds -ErrorAction Stop
} catch {
    $timedOut = $true
}

if ($timedOut) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Write-Output "[SDL-SAFE] Timed out after $TimeoutSeconds seconds and stopped QEMU."
} else {
    Write-Output "[SDL-SAFE] QEMU exited with code $($proc.ExitCode)."
}

if (Test-Path $stdoutLog) {
    $out = Get-Content $stdoutLog -ErrorAction SilentlyContinue
    if ($out) {
        Write-Output "[SDL-SAFE] STDOUT (tail):"
        $out | Select-Object -Last 80
    }
}

if (Test-Path $stderrLog) {
    $err = Get-Content $stderrLog -ErrorAction SilentlyContinue
    if ($err) {
        Write-Output "[SDL-SAFE] STDERR (tail):"
        $err | Select-Object -Last 80
    }
}

if (Test-Path $serialLog) {
    Write-Output "[SDL-SAFE] Serial log: $serialLog"
    Get-Content $serialLog -ErrorAction SilentlyContinue | Select-Object -Last 80
}

if (Test-Path $bootTraceLog) {
    Write-Output "[SDL-SAFE] Boot trace: $bootTraceLog"
    Get-Content $bootTraceLog -ErrorAction SilentlyContinue | Select-Object -Last 80
}

if (Test-Path $debugLog) {
    Write-Output "[SDL-SAFE] Debug log: $debugLog"
}
