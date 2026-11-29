param(
    [string]$FunctionName = 'credit-risk-lambda-parquet',
    [string]$Region = 'us-east-1',
    [string]$StatementId = 's3-invoke-lambda-parquet',
    [string]$TriggerId = 'lambda-parquet-raw-json'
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

$FunctionArn = aws lambda get-function --function-name $FunctionName --region $Region --query 'Configuration.FunctionArn' --output text
Assert-LastExitCode 'aws lambda get-function'

$PermissionOutput = aws lambda add-permission --function-name $FunctionName --region $Region --statement-id $StatementId --action 'lambda:InvokeFunction' --principal 's3.amazonaws.com' --source-arn ('arn:aws:s3:::{0}' -f $Bucket) --source-account $Account --output json 2>&1
$PermissionText = ($PermissionOutput | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine
if ($LASTEXITCODE -ne 0) {
    if ($PermissionText -match 'ResourceConflictException') {
        $PermissionText
    } else {
        $PermissionText
        throw 'aws lambda add-permission failed; use manual invocation fallback.'
    }
} else {
    $PermissionText
}

$CurrentJson = aws s3api get-bucket-notification-configuration --bucket $Bucket --region $Region --output json 2>$null
Assert-LastExitCode 'aws s3api get-bucket-notification-configuration'
$Notification = if ($CurrentJson) { $CurrentJson | ConvertFrom-Json } else { '{}' | ConvertFrom-Json }

$LambdaConfigurations = @()
if ($Notification.PSObject.Properties.Name -contains 'LambdaFunctionConfigurations') {
    $LambdaConfigurations = @($Notification.LambdaFunctionConfigurations | Where-Object { $_.Id -ne $TriggerId })
}
$LambdaConfigurations += [pscustomobject]@{
    Id = $TriggerId
    LambdaFunctionArn = $FunctionArn
    Events = @('s3:ObjectCreated:Put')
    Filter = [pscustomobject]@{
        Key = [pscustomobject]@{
            FilterRules = @(
                [pscustomobject]@{ Name = 'prefix'; Value = 'raw/date=' },
                [pscustomobject]@{ Name = 'suffix'; Value = '.json' }
            )
        }
    }
}
$Notification | Add-Member -Force -NotePropertyName 'LambdaFunctionConfigurations' -NotePropertyValue $LambdaConfigurations
$NotificationJson = $Notification | ConvertTo-Json -Depth 12 -Compress

$BuildDir = Join-Path $PSScriptRoot 'build'
if (-not (Test-Path -LiteralPath $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}
$NotificationPath = Join-Path $BuildDir 'notification.json'
[System.IO.File]::WriteAllText($NotificationPath, $Notification, (New-Object System.Text.UTF8Encoding($false)))
$NotificationUri = 'file://' + ($NotificationPath -replace '\\', '/')

aws s3api put-bucket-notification-configuration --bucket $Bucket --region $Region --notification-configuration $NotificationJson
Assert-LastExitCode 'aws s3api put-bucket-notification-configuration'

aws s3api get-bucket-notification-configuration --bucket $Bucket --region $Region --output json
Assert-LastExitCode 'aws s3api get-bucket-notification-configuration'
