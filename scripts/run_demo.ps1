<#
.SYNOPSIS
  Live demo step: replay fresh held-out applicants end to end with
  scripts\demo_e2e.py --storage s3, showing only the check lines.

.DESCRIPTION
  Uses the same environment as start_demo.ps1 (demo_env.ps1). The full
  output, including request logs, goes to logs_local\demo_run.log.
  The run takes about 2-3 minutes. The replay steps come first, so the
  pipeline counts grow after about 1 minute; the API, dashboard and agent
  checks follow.

.EXAMPLE
  .\scripts\run_demo.ps1              # all checks (31)
  .\scripts\run_demo.ps1 -SkipAgent   # no assistant questions (saves Gemini quota)
#>
param([switch]$SkipAgent)

$ErrorActionPreference = "Continue"
. "$PSScriptRoot\demo_env.ps1"
Set-Location $DemoRoot

$log = Join-Path $DemoRoot "logs_local\demo_run.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$demoArgs = @("scripts\demo_e2e.py", "--storage", "s3")
if ($SkipAgent) { $demoArgs += "--skip-agent" }

Write-Host "Agent provider: $env:AGENT_LLM_PROVIDER | full log: $log" -ForegroundColor DarkGray
& $DemoPython @demoArgs 2>&1 |
    ForEach-Object { "$_" } |
    Tee-Object -FilePath $log |
    ForEach-Object {
        if ($_ -match '^\[PASS\]') { Write-Host $_ -ForegroundColor Green }
        elseif ($_ -match '^\[FAIL\]') { Write-Host $_ -ForegroundColor Red }
        elseif ($_ -match '^Simulated streaming|checks passed') { Write-Host $_ -ForegroundColor Cyan }
    }
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "demo_e2e.py exited with code $code; see $log" -ForegroundColor Red
}
exit $code
