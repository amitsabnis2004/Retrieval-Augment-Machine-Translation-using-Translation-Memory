# One-time setup on Windows: .\setup.ps1 <folder with the two ramt-*.zip files>
param([Parameter(Mandatory = $true)][string]$Zips)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Zips -PathType Container)) { Write-Host "There is no folder $Zips"; exit 1 }
$Zips = (Resolve-Path -LiteralPath $Zips).ProviderPath
Push-Location $PSScriptRoot
try {
    docker compose build
    if ($LASTEXITCODE -ne 0) { Write-Host "The images could not be built. Is Docker Desktop running?"; exit 1 }
    New-Item -ItemType Directory -Force bundle | Out-Null
    docker run --rm --network none --user root --mount "type=bind,source=$Zips,target=/zips,readonly" --mount "type=bind,source=$PSScriptRoot\bundle,target=/out" ramt-api python -m src.app.bundle unpack --from /zips --to /out
    if ($LASTEXITCODE -ne 0) { Write-Host "Setup stopped, see the error above."; exit 1 }
    Write-Host "Setup is done. Start the app with: docker compose up"
} finally { Pop-Location }
