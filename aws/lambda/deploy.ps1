param(
    [string]$FunctionName = 'credit-risk-lambda-parquet',
    [string]$Region = 'us-east-1',
    [string]$LayerArn = 'arn:aws:lambda:us-east-1:336392948345:layer:AWSSDKPandas-Python313:17',
    [int]$TimeoutSeconds = 60,
    [int]$MemoryMb = 512
)

$ErrorActionPreference = 'Continue'

function Assert-LastExitCode([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Message failed with exit code $LASTEXITCODE"
    }
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ZipPath = Join-Path $ProjectRoot 'aws\lambda\build\lambda-parquet.zip'
if (-not (Test-Path -LiteralPath $ZipPath)) {
    throw 'Lambda zip is missing; run aws\lambda\build.ps1 first.'
}
$ZipUri = 'fileb://' + ($ZipPath -replace '\\', '/')

$Account = aws sts get-caller-identity --region $Region --query 'Account' --output text
Assert-LastExitCode 'aws sts get-caller-identity'
$RoleArn = 'arn:aws:iam::{0}:role/LabRole' -f $Account
$Bucket = 'credit-risk-{0}' -f $Account
$Environment = 'Variables={CREDIT_RISK_BUCKET=' + $Bucket + '}'

aws lambda get-function --function-name $FunctionName --region $Region --query 'Configuration.FunctionName' --output text 2>$null | Out-Null
$FunctionExists = $LASTEXITCODE -eq 0

if ($FunctionExists) {
    aws lambda update-function-code --function-name $FunctionName --region $Region --zip-file $ZipUri
    Assert-LastExitCode 'aws lambda update-function-code'

    $updateArgs = @(
        'lambda', 'update-function-configuration',
        '--function-name', $FunctionName,
        '--region', $Region,
        '--role', $RoleArn,
        '--layers', $LayerArn,
        '--timeout', $TimeoutSeconds,
        '--memory-size', $MemoryMb,
        '--architectures', 'x86_64',
        '--environment', $Environment
    )
    aws @updateArgs
    Assert-LastExitCode 'aws lambda update-function-configuration'
} else {
    $createArgs = @(
        'lambda', 'create-function',
        '--function-name', $FunctionName,
        '--region', $Region,
        '--runtime', 'python3.13',
        '--handler', 'handler.lambda_handler',
        '--role', $RoleArn,
        '--layers', $LayerArn,
        '--timeout', $TimeoutSeconds,
        '--memory-size', $MemoryMb,
        '--architectures', 'x86_64',
        '--environment', $Environment,
        '--zip-file', $ZipUri
    )
    aws @createArgs
    Assert-LastExitCode 'aws lambda create-function'
}

aws lambda wait function-active --function-name $FunctionName --region $Region
Assert-LastExitCode 'aws lambda wait function-active'

aws lambda get-function --function-name $FunctionName --region $Region --query 'Configuration' --output json
Assert-LastExitCode 'aws lambda get-function'
