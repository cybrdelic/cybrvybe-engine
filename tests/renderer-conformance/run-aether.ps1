param(
    [Parameter(Mandatory=$true)][string]$Checkout,
    [Parameter(Mandatory=$true)][string]$AetherExe,
    [string]$Output = (Join-Path $PSScriptRoot 'aether-out')
)
$ErrorActionPreference = 'Stop'
$Checkout = (Resolve-Path $Checkout).Path
$AetherExe = (Resolve-Path $AetherExe).Path
$Output = (New-Item -ItemType Directory -Force $Output).FullName
Push-Location $Checkout
try {
    foreach ($Strength in @(0, 4, 200000000)) {
        $Fixture = Join-Path $PSScriptRoot "matte-$Strength.gltf"
        $Stem = Join-Path $Output "aether-$Strength"
        $Samples = if ($Strength -eq 0) { 64 } else { 1024 }
        & $AetherExe --headless --reference --gltf $Fixture --neutral-gltf --scene-exposure-scale 1 `
            --width 65 --height 65 --cam-pos '0,0,3' --cam-target '0,0,0' --focal 50 --samples $Samples `
            --render-frame "$Stem.png" --linear-pfm "$Stem.pfm"
        if ($LASTEXITCODE -ne 0) { throw "Aether render failed for emitter strength $Strength ($LASTEXITCODE)" }
        python (Join-Path $PSScriptRoot 'matte_probe.py') verify "$Stem.pfm" --model aether_direct --strength $Strength |
            Out-File -Encoding ascii "$Stem-check.json"
        if ($LASTEXITCODE -ne 0) { throw "Radiance verification failed for emitter strength $Strength ($LASTEXITCODE)" }
    }
} finally {
    Pop-Location
}
