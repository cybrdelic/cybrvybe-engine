<#
.SYNOPSIS
    Runs all 6 CYBRVYBE Engine standalone C++20 module examples in headless verification mode
    and checks exit codes + non-empty rendered PNGs under examples\out\.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build-examples'),
    [switch]$Pause
)

$ErrorActionPreference = 'Stop'
$examplesDir = $PSScriptRoot
$repoRoot    = Split-Path -Parent $examplesDir
$outDir      = Join-Path $examplesDir 'out'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Resolve-Exe([string]$Name) {
    foreach ($cand in @(
        (Join-Path $BuildDir $Name),
        (Join-Path $BuildDir "Release\$Name"),
        (Join-Path $repoRoot "build\Release\$Name")
    )) {
        if (Test-Path $cand) { return (Resolve-Path $cand).Path }
    }
    throw "Executable '$Name' not found under '$BuildDir'. Build with -DAETHER_BUILD_EXAMPLES=ON first."
}

$runs = @(
    @{ Name = '01_minimal_world_plugin';         Exe = 'cybrvybe_ex01_minimal_world_plugin.exe';         Png = (Join-Path $outDir '01_minimal_world_plugin.png');   Args = @('--headless', '--samples', '16', '--width', '960', '--height', '540', '--render-frame') }
    @{ Name = '02_pbr_materials_and_camera';     Exe = 'cybrvybe_ex02_pbr_materials_and_camera.exe';     Png = (Join-Path $outDir '02_pbr_materials_camera.png');   Args = @('--headless', '--samples', '16', '--width', '960', '--height', '540', '--render-frame') }
    @{ Name = '03_headless_stream_callback';     Exe = 'cybrvybe_ex03_headless_stream_callback.exe';     Png = (Join-Path $outDir '03_headless_stream.png');        Args = @('--width', '960', '--height', '540', '--frames', '12', '--out') }
    @{ Name = '04_structural_dsm_jolt_collapse'; Exe = 'cybrvybe_ex04_structural_dsm_jolt_collapse.exe'; Png = $null;                                             Args = @() }
    @{ Name = '05_volumetric_fire_fluid';        Exe = 'cybrvybe_ex05_volumetric_fire_fluid.exe';        Png = (Join-Path $outDir '05_volumetric_fire_fluid.png');  Args = @('--headless', '--samples', '16', '--width', '960', '--height', '540', '--render-frame') }
    @{ Name = '06_skeletal_and_spawner';         Exe = 'cybrvybe_ex06_skeletal_and_spawner.exe';         Png = (Join-Path $outDir '06_skeletal_and_spawner.png');   Args = @('--headless', '--samples', '16', '--width', '960', '--height', '540', '--render-frame') }
)

$swAll = [Diagnostics.Stopwatch]::StartNew()
$results = @()
Push-Location $BuildDir
try {
    foreach ($r in $runs) {
        $exe = Resolve-Exe $r.Exe
        $argv = @($r.Args)
        if ($r.Png) {
            if (Test-Path $r.Png) { Remove-Item -Force $r.Png }
            $argv += $r.Png
        }
        Write-Host "`n--- Running $($r.Name) ---"
        $sw = [Diagnostics.Stopwatch]::StartNew()
        & $exe @argv
        $code = $LASTEXITCODE
        $sw.Stop()
        $ok = ($code -eq 0)
        if ($ok -and $r.Png) {
            $ok = (Test-Path $r.Png) -and ((Get-Item $r.Png).Length -gt 8192)
        }
        $results += [PSCustomObject]@{ Name = $r.Name; Ok = $ok; Sec = [Math]::Round($sw.Elapsed.TotalSeconds, 2); Png = $r.Png }
    }
} finally {
    Pop-Location
}

$swAll.Stop()
Write-Host "`n=== CYBRVYBE Engine Examples Summary ==="
$passed = 0
foreach ($res in $results) {
    $tag = if ($res.Ok) { $passed++; 'PASS' } else { 'FAIL' }
    Write-Host ("  [{0}] {1,-34} {2,6:F2}s" -f $tag, $res.Name, $res.Sec)
}
Write-Host ("Total: {0}/{1} passed in {2:F2}s | Outputs: {3}" -f $passed, $results.Count, $swAll.Elapsed.TotalSeconds, $outDir)

if ($Pause) {
    Write-Host ''
    Read-Host 'Press Enter to close' | Out-Null
}
if ($passed -ne $results.Count) { exit 1 }
