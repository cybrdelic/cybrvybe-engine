<#
.SYNOPSIS
    Creates branded Windows Desktop shortcuts for every CYBRVYBE Engine standalone C++20 example
    under Desktop\CYBR Examples\03 Cybrvybe-Engine\.
#>
[CmdletBinding()]
param(
    [string]$BuildDir    = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build-examples'),
    [string]$DesktopRoot = (Join-Path ([Environment]::GetFolderPath('Desktop')) 'CYBR Examples\03 Cybrvybe-Engine')
)

$ErrorActionPreference = 'Stop'
$examplesDir = $PSScriptRoot
$repoRoot    = Split-Path -Parent $examplesDir
$outDir      = Join-Path $examplesDir 'out'

$iconCandidate = Join-Path (Split-Path -Parent $repoRoot) 'shortcut-icons\cybrvybe-scenes.ico'
$iconLoc = if (Test-Path $iconCandidate) { "$iconCandidate,0" } else { "$env:SystemRoot\System32\SHELL32.dll,21" }

New-Item -ItemType Directory -Force -Path $DesktopRoot | Out-Null
$wsh = New-Object -ComObject WScript.Shell

function Resolve-ExampleExe([string]$ExeName) {
    foreach ($cand in @(
        (Join-Path $BuildDir $ExeName),
        (Join-Path $BuildDir "Release\$ExeName"),
        (Join-Path $repoRoot "build\Release\$ExeName")
    )) {
        if (Test-Path $cand) { return (Resolve-Path $cand).Path }
    }
    throw "Example executable '$ExeName' not found under '$BuildDir'. Build with -DAETHER_BUILD_EXAMPLES=ON first."
}

function New-Shortcut {
    param([string]$Name, [string]$Target, [string]$Arguments, [string]$WorkingDir, [string]$Description)
    $lnkPath = Join-Path $DesktopRoot "$Name.lnk"
    $sc = $wsh.CreateShortcut($lnkPath)
    $sc.TargetPath       = $Target
    $sc.Arguments        = $Arguments
    $sc.WorkingDirectory = $WorkingDir
    $sc.IconLocation     = $iconLoc
    $sc.Description      = $Description
    $sc.Save()
    Write-Host "  [OK] $lnkPath"
}

$exeDir = Split-Path -Parent (Resolve-ExampleExe 'cybrvybe_ex01_minimal_world_plugin.exe')

Write-Host "Installing CYBRVYBE Engine example shortcuts -> $DesktopRoot"

# Live Interactive Vulkan 1.3 RT Studio shortcuts (01, 02, 05, 06)
$interactive = @(
    @{ Name = '01 Minimal World Plugin (Live RT)';         Exe = 'cybrvybe_ex01_minimal_world_plugin.exe';     Desc = 'Interactive Vulkan 1.3 RT Studio loaded with a minimal IWorldModule plugin' }
    @{ Name = '02 OpenPBR Materials & Camera (Live RT)';   Exe = 'cybrvybe_ex02_pbr_materials_and_camera.exe'; Desc = '5-sphere OpenPBR calibration gallery & ISO 2720 PhysicalCamera' }
    @{ Name = '05 Volumetric 3D Fire & Fog (Live RT)';     Exe = 'cybrvybe_ex05_volumetric_fire_fluid.exe';    Desc = '3D Navier-Stokes fire braziers, dark smoke & froxel volumetric fog' }
    @{ Name = '06 Skeletal LBS & Asset Spawner (Live RT)'; Exe = 'cybrvybe_ex06_skeletal_and_spawner.exe';     Desc = '15-bone skinned Cyber-Knight Sentinel + built-in catalog props' }
)
foreach ($item in $interactive) {
    $exePath = Resolve-ExampleExe $item.Exe
    New-Shortcut `
        -Name $item.Name `
        -Target $exePath `
        -Arguments '' `
        -WorkingDir $exeDir `
        -Description $item.Desc
}

# Example 03: Headless callback streaming -> renders PNG & auto-opens it
$ex03 = Resolve-ExampleExe 'cybrvybe_ex03_headless_stream_callback.exe'
$ex03Out = Join-Path $outDir '03_headless_stream.png'
New-Shortcut `
    -Name '03 Headless RT Stream Callback (Render & Open)' `
    -Target $ex03 `
    -Arguments "--width 960 --height 540 --frames 12 --out `"$ex03Out`" --show" `
    -WorkingDir $exeDir `
    -Description 'Streams 12 frames via Renderer::runHeadlessSession and opens the resulting PNG'

# Example 04: Pure-CPU 3D Timoshenko DSM + Jolt v5.2.0 Collapse -> pauses on console
$ex04 = Resolve-ExampleExe 'cybrvybe_ex04_structural_dsm_jolt_collapse.exe'
New-Shortcut `
    -Name '04 Structural DSM & Jolt Collapse (CPU)' `
    -Target $ex04 `
    -Arguments '--pause' `
    -WorkingDir $exeDir `
    -Description 'Pure-CPU 3D Timoshenko DSM & Jolt v5.2.0 6-DOF hinge progressive collapse proof'

# Run All Engine Examples (Headless Verification)
$pwshExe = (Get-Command pwsh -ErrorAction SilentlyContinue)?.Source
if (-not $pwshExe) { $pwshExe = (Get-Command powershell -ErrorAction Stop).Source }
New-Shortcut `
    -Name 'Run All Engine Examples (Headless Verify)' `
    -Target $pwshExe `
    -Arguments "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $examplesDir 'run_all.ps1')`" -BuildDir `"$BuildDir`" -Pause" `
    -WorkingDir $repoRoot `
    -Description 'Run all 6 CYBRVYBE Engine standalone examples in headless verification mode'

Write-Host "Installed 7 CYBRVYBE Engine shortcuts successfully."
