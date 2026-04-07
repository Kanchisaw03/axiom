param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CargoArgs
)

$null = $CargoArgs

$qemu = "C:/Program Files/qemu/qemu-system-x86_64.exe"
if (-not (Test-Path $qemu)) {
    throw "QEMU executable not found at $qemu"
}

$bootImage = "target/x86_64-unknown-none/debug/bootimage-axiom.bin"
if (-not (Test-Path $bootImage)) {
    throw "Boot image not found: $bootImage. Run 'cargo +nightly-x86_64-pc-windows-gnu bootimage' first."
}

$weights = "axiom_weights.img"
if (-not (Test-Path $weights)) {
    throw "Weights image not found: $weights. Run pack_weights.py first."
}

& $qemu `
    -drive format=raw,file=$bootImage `
    -drive file=$weights,if=none,id=weights,format=raw `
    -device virtio-blk-pci-transitional,drive=weights `
    -m 512M `
    -cpu qemu64 `
    -accel tcg `
    -snapshot `
    -no-reboot `
    -display none `
    -serial stdio
