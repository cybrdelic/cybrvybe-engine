param(
    [switch]$Studio,
    [switch]$All,
    [switch]$Reconfigure,
    [switch]$NoSyncRelease,
    [string]$BuildDir = "build-fast"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildPath = Join-Path $RepoRoot $BuildDir
$DepsCache = Join-Path $env:USERPROFILE ".cache\aether_deps"

# 1. Seed shared external dependency cache once from existing build/_deps if present (avoids re-cloning 400 MB DLSS SDK)
if (-not (Test-Path (Join-Path $DepsCache "stb-src\stb_image.h"))) {
    $LegacyDeps = Join-Path $RepoRoot "build\_deps"
    if (Test-Path (Join-Path $LegacyDeps "stb-src\stb_image.h")) {
        Write-Host "[dev_build] Seeding shared deps cache -> $DepsCache (one-time move of build/_deps/*-src)..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $DepsCache | Out-Null
        Get-ChildItem $LegacyDeps -Directory -Filter "*-src" | ForEach-Object {
            $dst = Join-Path $DepsCache $_.Name
            if (-not (Test-Path $dst)) {
                Copy-Item $_.FullName $dst -Recurse -Force
            }
        }
    }
}

# 2. Locate Ninja and VS2022 BuildTools vcvars64.bat
$NinjaExe = "C:\VSBuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path $NinjaExe)) {
    $cmdNinja = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmdNinja) { $NinjaExe = $cmdNinja.Source }
}
$VcVars = "C:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $VcVars)) {
    $VcVars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
}

$Targets = if ($All) { @("cybrvybe_engine", "cybrvybe_studio") }
           elseif ($Studio) { @("cybrvybe_studio") }
           else { @("cybrvybe_engine") }
$TargetArgs = ($Targets | ForEach-Object { "--target $_" }) -join " "

$t0 = Get-Date
$NeedConfigure = $Reconfigure -or (-not (Test-Path (Join-Path $BuildPath "build.ninja")))

$ConfigCmd = if ($NeedConfigure) {
    "cmake -G Ninja -B `"$BuildPath`" -S `"$RepoRoot`" -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM=`"$NinjaExe`" -DAETHER_DEPS_DIR=`"$($DepsCache -replace '\\','/')`""
} else { "" }

$BuildCmd = "cmake --build `"$BuildPath`" $TargetArgs"
$FullCmd = if ($ConfigCmd) { "`"$VcVars`" >nul && $ConfigCmd && $BuildCmd" } else { "`"$VcVars`" >nul && $BuildCmd" }

cmd.exe /c $FullCmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (-not $NoSyncRelease) {
    $RelDir = Join-Path $RepoRoot "build\Release"
    if (Test-Path $RelDir) {
        foreach ($t in $Targets) {
            $srcExe = Join-Path $BuildPath "$t.exe"
            if (Test-Path $srcExe) {
                Copy-Item $srcExe (Join-Path $RelDir "$t.exe") -Force
            }
        }
    }
}

$elapsed = ((Get-Date) - $t0).TotalSeconds
Write-Host ("[dev_build] Done ({0}) in {1:N2} s" -f ($Targets -join ", "), $elapsed) -ForegroundColor Green
