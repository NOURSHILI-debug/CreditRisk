$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$BuildDir = Join-Path $PSScriptRoot 'build'
$StageDir = Join-Path $BuildDir 'package'
$ZipPath = Join-Path $BuildDir 'lambda-parquet.zip'

if (Test-Path -LiteralPath $BuildDir) {
    Remove-Item -LiteralPath $BuildDir -Recurse -Force
}
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $StageDir 'ingestion') -Force | Out-Null

Copy-Item -LiteralPath (Join-Path $ProjectRoot 'src\lambda_processing\handler.py') -Destination (Join-Path $StageDir 'handler.py') -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot 'src\ingestion\__init__.py') -Destination (Join-Path $StageDir 'ingestion\__init__.py') -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot 'src\ingestion\event_validator.py') -Destination (Join-Path $StageDir 'ingestion\event_validator.py') -Force

Compress-Archive -Path (Join-Path $StageDir '*') -DestinationPath $ZipPath -CompressionLevel Optimal -Force
Get-Item -LiteralPath $ZipPath | Select-Object FullName, Length
