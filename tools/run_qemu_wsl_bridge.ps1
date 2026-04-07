param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CargoArgs
)

# Cargo appends artifact args to runner commands; ignore them.
$null = $CargoArgs

function Convert-ToWslPath {
    param([string]$Path)

    $normalized = $Path -replace '\\', '/'
    if ($normalized -match '^[A-Za-z]:') {
        $drive = $normalized.Substring(0, 1).ToLowerInvariant()
        $rest = $normalized.Substring(2)
        if ($rest.StartsWith('/')) {
            $rest = $rest.Substring(1)
        }
        return "/mnt/$drive/$rest"
    }

    return $normalized
}

$repoPath = (Resolve-Path ".").Path
$repoWsl = Convert-ToWslPath -Path $repoPath

$profile = if ($env:AXIOM_BOOT_PROFILE) { $env:AXIOM_BOOT_PROFILE } else { "debug" }
$smp = if ($env:AXIOM_QEMU_SMP) { $env:AXIOM_QEMU_SMP } else { [Environment]::ProcessorCount }
$thread = if ($env:AXIOM_QEMU_TCG_THREAD) { $env:AXIOM_QEMU_TCG_THREAD } else { "multi" }
$timeout = if ($env:AXIOM_QEMU_TIMEOUT_SECONDS) { $env:AXIOM_QEMU_TIMEOUT_SECONDS } else { "90" }

$bashCmd = "set -euo pipefail; cd '$repoWsl'; AXIOM_BOOT_PROFILE='$profile' AXIOM_QEMU_SMP='$smp' AXIOM_QEMU_TCG_THREAD='$thread' AXIOM_QEMU_TIMEOUT_SECONDS='$timeout' tools/run_qemu_wsl_safe.sh"

& wsl -e bash -lc "$bashCmd"
exit $LASTEXITCODE
