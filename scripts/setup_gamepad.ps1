$ErrorActionPreference = 'Stop'
$folder = Join-Path $PSScriptRoot '../out/pad-sdk'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$archive = Join-Path $folder 'SDL3-devel-3.2.28-VC.zip'
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest 'https://github.com/libsdl-org/SDL/releases/download/release-3.2.28/SDL3-devel-3.2.28-VC.zip' -OutFile $archive
}
if ((Get-FileHash -LiteralPath $archive).Hash -ne 'DC8328A923643A19A53E54CA418E8E2AC49F3CF6C95E90BBEBF758CD3A00C2FB') {
    throw "Unexpected SHA-256 for $archive"
}
Expand-Archive -LiteralPath $archive -DestinationPath $folder -Force
Write-Output 'SDL3 ready. Reconfigure CMake and build Studio.'
