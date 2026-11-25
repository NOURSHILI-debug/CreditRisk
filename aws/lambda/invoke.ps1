param(
    [string]$FunctionName = 'credit-risk-lambda-parquet',
    [string]$Region = 'us-east-1',
    [string[]]$Key = @(),
    [switch]$All
)

$ErrorActionPreference = 'Continue'

function Assert-LastExitCode([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Message failed with exit code $LASTEXITCODE"
    }
}

$Account = aws sts get-caller-identity --region $Region --query 'Account' --output text
Assert-LastExitCode 'aws sts get-caller-identity'
$Bucket = 'credit-risk-{0}' -f $Account

if ($All -and $Key.Count -gt 0) {
    throw 'Use either -All or -Key, not both.'
}

if ($All) {
    $keysJson = aws s3api list-objects-v2 --bucket $Bucket --region $Region --prefix 'raw/date=' --query "Contents[?ends_with(Key, '.json')].Key" --output json
    Assert-LastExitCode 'aws s3api list-objects-v2'
    $listed = if ($keysJson) { $keysJson | ConvertFrom-Json } else { @() }
    $Keys = @($listed)
} elseif ($Key.Count -gt 0) {
    $Keys = @($Key)
} else {
    throw 'Provide -All or at least one -Key.'
}

$Records = foreach ($item in $Keys) {
    @{
        eventSource = 'aws:s3'
        eventName = 'ObjectCreated:Put'
        s3 = @{
            bucket = @{ name = $Bucket }
            object = @{ key = $item }
        }
    }
}
$Payload = @{ Records = @($Records) } | ConvertTo-Json -Depth 10 -Compress

$BuildDir = Join-Path $PSScriptRoot 'build'
if (-not (Test-Path -LiteralPath $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}
$PayloadPath = Join-Path $BuildDir 'invoke-payload.json'
$ResponsePath = Join-Path $BuildDir 'invoke-response.json'
[System.IO.File]::WriteAllText($PayloadPath, $Payload, (New-Object System.Text.UTF8Encoding($false)))

aws lambda invoke --function-name $FunctionName --region $Region --payload "fileb://$PayloadPath" --cli-binary-format raw-in-base64-out $ResponsePath
Assert-LastExitCode 'aws lambda invoke'

Get-Content -LiteralPath $ResponsePath -Raw
