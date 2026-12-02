# One command to start the live demo (PowerShell, from anywhere):
#   .\scripts\start_demo.ps1
#
# 1. checks the AWS Learner Lab keys (stops with a message if they expired)
# 2. starts Docker/Redpanda if needed and checks the two Kafka topics
# 3. stops whatever listens on ports 8000 and 8501
# 4. picks the agent LLM (Gemini from .env; Ollama is stopped then)
# 5. opens two windows: the API (:8000) and the dashboard (:8501); each
#    restarts its server if it exits
# 6. waits until both answer, opens the dashboard in the browser
# 7. warms up the API and the agent so the first live answer is fast
#
# Options: -NoBrowser, -SkipWarmup. Stop everything: .\scripts\stop_demo.ps1
param(
    [ValidateSet("", "api", "dashboard")]
    [string]$Serve = "",
    [switch]$NoBrowser,
    [switch]$SkipWarmup
)

# "Continue": Windows PowerShell 5.1 turns stderr of native tools into
# errors; exit codes are checked explicitly instead.
$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "demo_env.ps1")
Set-Location $DemoRoot
$LogDir = Join-Path $DemoRoot "logs_local"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# ---------------------------------------------------------------------------
# Server mode: runs inside a window opened by this script.
# ---------------------------------------------------------------------------
if ($Serve) {
    if ($Serve -eq "api") {
        $Host.UI.RawUI.WindowTitle = "Credit Risk demo - API :8000 (close to stop)"
        $serverArgs = @("-m", "uvicorn", "api.main:app", "--app-dir", "src",
            "--host", "127.0.0.1", "--port", "8000")
        $logFile = Join-Path $LogDir "api_demo.log"
    } else {
        $Host.UI.RawUI.WindowTitle = "Credit Risk demo - dashboard :8501 (close to stop)"
        # No file watcher: nothing reloads during the talk, fewer threads.
        $serverArgs = @("-m", "streamlit", "run", "src/dashboard/app.py",
            "--server.address", "127.0.0.1", "--server.port", "8501",
            "--server.headless", "true", "--server.fileWatcherType", "none",
            "--browser.gatherUsageStats", "false")
        $logFile = Join-Path $LogDir "dashboard_demo.log"
    }
    Write-Host "Agent provider: $env:AGENT_LLM_PROVIDER | bucket: $env:CREDIT_RISK_BUCKET"
    while ($true) {
        Write-Host "[$(Get-Date -Format HH:mm:ss)] starting the $Serve (log: $logFile)" -ForegroundColor Cyan
        & $DemoPython @serverArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logFile -Append
        Write-Host "[$(Get-Date -Format HH:mm:ss)] the $Serve stopped (exit code $LASTEXITCODE); restarting in 3 s. Close this window to stop it." -ForegroundColor Yellow
        Start-Sleep -Seconds 3
    }
}

# ---------------------------------------------------------------------------
# Start mode.
# ---------------------------------------------------------------------------
function Step([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }
function Ok([string]$Text) { Write-Host "  OK  $Text" -ForegroundColor Green }
function Fail([string]$Text) {
    Write-Host ""
    Write-Host "STOPPED: $Text" -ForegroundColor Red
    exit 1
}
function Wait-Http([string]$Url, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri $Url
            if ($response.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Seconds 2
    }
    return $false
}
$started = Get-Date

Step "1/7 AWS credentials"
$account = aws sts get-caller-identity --query Account --output text 2>$null
if ($LASTEXITCODE -ne 0 -or -not $account) {
    Fail ("AWS keys are missing or expired. In the Learner Lab: Start Lab, open " +
        "'AWS Details', copy the AWS CLI credentials into $HOME\.aws\credentials, " +
        "then run this script again.")
}
Ok "account $account"

Step "2/7 Redpanda (Kafka) in Docker"
docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    $desktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (Test-Path $desktop) {
        Write-Host "  starting Docker Desktop (up to 3 min)..."
        Start-Process $desktop
    }
    $deadline = (Get-Date).AddMinutes(3)
    do {
        Start-Sleep -Seconds 5
        docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
    } until ($LASTEXITCODE -eq 0 -or (Get-Date) -gt $deadline)
    if ($LASTEXITCODE -ne 0) { Fail "Docker is not running. Start Docker Desktop, then run this script again." }
}
$running = docker inspect -f "{{.State.Running}}" redpanda 2>$null
if ($LASTEXITCODE -ne 0) {
    Fail "The 'redpanda' container does not exist. Create it with: docker compose up -d redpanda"
}
if ("$running".Trim() -ne "true") {
    docker start redpanda 2>$null | Out-Null
    Write-Host "  started the redpanda container"
}
$topics = @()
$deadline = (Get-Date).AddSeconds(60)
do {
    $topics = @(docker exec redpanda rpk topic list 2>$null)
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)
if ($LASTEXITCODE -ne 0) { Fail "Redpanda does not answer (docker exec redpanda rpk topic list)." }
foreach ($topic in "loan-applications", "loan-applications-dlq") {
    if (-not ($topics -match "^$topic\s")) {
        docker exec redpanda rpk topic create $topic 2>$null | Out-Null
        Write-Host "  created topic $topic"
    }
}
Ok "container running; topics loan-applications and loan-applications-dlq"

Step "3/7 Free ports 8000 and 8501"
& (Join-Path $PSScriptRoot "stop_demo.ps1") -KeepOllama
if ($LASTEXITCODE -ne 0) { Fail "Ports 8000/8501 are still in use; close the program that uses them." }

Step "4/7 Agent language model"
$model = if ($env:AGENT_LLM_MODEL) { $env:AGENT_LLM_MODEL } else { "provider default" }
if ($env:AGENT_LLM_PROVIDER -eq "gemini") {
    $ollama = Get-Process -Name "ollama app", "ollama" -ErrorAction SilentlyContinue
    if ($ollama) {
        $ollama | Stop-Process -Force -ErrorAction SilentlyContinue
        Write-Host "  stopped Ollama (not used with Gemini; it would take all CPU cores)"
    }
    Ok "Gemini API ($model); Ollama is not running"
} else {
    if (-not (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
        Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
        Write-Host "  started the Ollama server"
    }
    Ok "Ollama ($model)"
}

Step "5/7 API and dashboard windows"
foreach ($service in "api", "dashboard") {
    Start-Process -FilePath "powershell.exe" -WorkingDirectory $DemoRoot -ArgumentList @(
        "-NoExit", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", "`"$PSCommandPath`"", "-Serve", $service) | Out-Null
}
Ok "opened (each window restarts its server if it stops)"

Step "6/7 Waiting for the API and the dashboard"
if (-not (Wait-Http "http://127.0.0.1:8000/health" 240)) {
    Fail "The API did not answer within 4 min. See its window or logs_local\api_demo.log."
}
Ok "API      http://127.0.0.1:8000  (docs: http://127.0.0.1:8000/docs)"
if (-not (Wait-Http "http://127.0.0.1:8501/_stcore/health" 120)) {
    Fail "The dashboard did not answer within 2 min. See its window or logs_local\dashboard_demo.log."
}
Ok "dashboard http://127.0.0.1:8501"
if (Wait-Http "http://127.0.0.1:8000/pipeline/status" 90) {
    $status = Invoke-RestMethod -TimeoutSec 30 -Uri "http://127.0.0.1:8000/pipeline/status"
    $c = $status.counts
    Ok ("pipeline status from S3: raw $($c.raw), processed $($c.processed), " +
        "rejected $($c.rejected), predictions $($c.predictions)")
} else {
    Write-Warning "GET /pipeline/status does not answer yet (S3). Check the AWS keys, then restart."
}
if (-not $NoBrowser) { Start-Process "http://127.0.0.1:8501" }

Step "7/7 Warm-up"
if ($SkipWarmup) {
    Write-Host "  skipped (-SkipWarmup)"
} else {
    foreach ($path in "/models/comparison", "/predictions?limit=50",
        "/applications/188319/prediction?model=xgboost",
        "/applications/188319/prediction?model=lstm") {
        try {
            Invoke-WebRequest -UseBasicParsing -TimeoutSec 120 -Uri "http://127.0.0.1:8000$path" | Out-Null
        } catch { Write-Warning "warm-up GET $path failed: $($_.Exception.Message)" }
    }
    Ok "API endpoints used by the demo"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $answer = & $DemoPython -c "from agent.graph import run_agent; s = run_agent('What are the main dashboard metrics?'); print(s.get('status'))" 2>$null
    $seconds = [math]::Round($watch.Elapsed.TotalSeconds, 1)
    $status = @($answer)[-1]
    if ($LASTEXITCODE -eq 0 -and $status -eq "answered") {
        Ok "agent answered a warm-up question in $seconds s"
    } else {
        Write-Warning "the agent warm-up did not answer (status '$status', $seconds s). Ask one question in the dashboard before presenting."
    }
}

Write-Host ""
Write-Host ("Demo ready in {0:N0} s. Dashboard: http://127.0.0.1:8501  API docs: http://127.0.0.1:8000/docs" -f ((Get-Date) - $started).TotalSeconds) -ForegroundColor Green
Write-Host "Replay events:  .\scripts\run_demo.ps1"
Write-Host "Stop:           .\scripts\stop_demo.ps1"
