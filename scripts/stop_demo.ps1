# Stops the demo: API (port 8000), dashboard (port 8501) and Ollama.
# Redpanda (Docker) keeps running.
#   .\scripts\stop_demo.ps1            # API + dashboard + Ollama
#   .\scripts\stop_demo.ps1 -KeepOllama
param([switch]$KeepOllama)

$ErrorActionPreference = "Continue"

function Stop-Ids([int[]]$Ids, [string]$What) {
    foreach ($id in ($Ids | Sort-Object -Unique)) {
        if ($id -le 4 -or $id -eq $PID) { continue }
        try {
            Stop-Process -Id $id -Force -ErrorAction Stop
            Write-Host "  stopped $What (pid $id)"
        } catch { }
    }
}

Write-Host "Stopping the demo services..."

# 1. The windows opened by start_demo.ps1 (their restart loops first).
$windows = Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" |
    Where-Object { $_.CommandLine -match 'start_demo\.ps1.*-Serve' }
Stop-Ids @($windows | ForEach-Object { [int]$_.ProcessId }) "demo window"

# 2. The API and dashboard Python processes, wherever they were started.
$servers = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'uvicorn\s+api\.main:app|streamlit\s+run\s+\S*dashboard[\\/]app\.py' }
Stop-Ids @($servers | ForEach-Object { [int]$_.ProcessId }) "server"

# 3. Anything else still listening on the demo ports.
$listeners = Get-NetTCPConnection -State Listen -LocalPort 8000, 8501 -ErrorAction SilentlyContinue
Stop-Ids @($listeners | ForEach-Object { [int]$_.OwningProcess }) "listener on port 8000/8501"

# 4. Ollama (it uses all CPU cores while a model is loaded).
if (-not $KeepOllama) {
    $ollama = Get-Process -Name "ollama app", "ollama" -ErrorAction SilentlyContinue
    Stop-Ids @($ollama | ForEach-Object { $_.Id }) "Ollama"
}

# Wait until the ports are free.
$deadline = (Get-Date).AddSeconds(15)
while ((Get-Date) -lt $deadline) {
    $busy = Get-NetTCPConnection -State Listen -LocalPort 8000, 8501 -ErrorAction SilentlyContinue
    if (-not $busy) { break }
    Start-Sleep -Milliseconds 500
}
$busy = Get-NetTCPConnection -State Listen -LocalPort 8000, 8501 -ErrorAction SilentlyContinue
if ($busy) {
    Write-Warning "Still listening: port(s) $(($busy | ForEach-Object LocalPort | Sort-Object -Unique) -join ', ')"
    exit 1
}
Write-Host "Ports 8000 and 8501 are free."
exit 0
