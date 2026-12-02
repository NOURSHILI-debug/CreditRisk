# Environment for the live demo. Dot-source it so the variables stay in your
# shell:   . .\scripts\demo_env.ps1
# start_demo.ps1 uses it for the API and dashboard windows.
#
# From .env only the agent settings below are read; values are never printed.
# Other .env entries (for example old AWS keys) are deliberately ignored:
# AWS access comes from the Learner Lab credentials (aws sts must work).

$DemoRoot = Split-Path -Parent $PSScriptRoot
$DemoPython = Join-Path $DemoRoot ".venv\Scripts\python.exe"
$DemoBucket = "credit-risk-498265543404"

$AgentEnvNames = @(
    "AGENT_LLM_PROVIDER", "AGENT_LLM_MODEL",
    "GEMINI_BASE_URL", "GEMINI_FALLBACK_MODELS", "GEMINI_REASONING_EFFORT",
    "OLLAMA_BASE_URL", "OLLAMA_ALLOW_REMOTE"
)

function Read-DotEnvNames {
    # Returns a hashtable name -> value for the allowlisted names (+ whether
    # GEMINI_API_KEY is set, as a boolean). Nothing is written to the console.
    $found = @{}
    $envFile = Join-Path $DemoRoot ".env"
    if (-not (Test-Path $envFile)) { return $found }
    foreach ($raw in [System.IO.File]::ReadAllLines($envFile)) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        if ($line.StartsWith("export ")) { $line = $line.Substring(7).TrimStart() }
        $eq = $line.IndexOf("=")
        if ($eq -lt 1) { continue }
        $name = $line.Substring(0, $eq).Trim()
        $value = $line.Substring($eq + 1).Trim()
        if ($value.Length -ge 2 -and ($value[0] -eq '"' -or $value[0] -eq "'") -and $value[-1] -eq $value[0]) {
            $value = $value.Substring(1, $value.Length - 2)
        } else {
            $value = ($value -split " #", 2)[0].Trim()
        }
        if ($name -eq "GEMINI_API_KEY") { $found["GEMINI_API_KEY_SET"] = [bool]$value; continue }
        if ($AgentEnvNames -contains $name -and $value) { $found[$name] = $value }
    }
    return $found
}

$dotEnv = Read-DotEnvNames
foreach ($name in $AgentEnvNames) {
    # A value already set in this shell wins over .env.
    if ($dotEnv.ContainsKey($name) -and -not [Environment]::GetEnvironmentVariable($name)) {
        Set-Item -Path "Env:$name" -Value $dotEnv[$name]
    }
}
$geminiKeySet = [bool]$env:GEMINI_API_KEY -or ($dotEnv["GEMINI_API_KEY_SET"] -eq $true)
if (-not $env:AGENT_LLM_PROVIDER) {
    # The agent code reads GEMINI_API_KEY itself (environment or .env).
    $env:AGENT_LLM_PROVIDER = if ($geminiKeySet) { "gemini" } else { "ollama" }
}
$env:AGENT_LLM_PROVIDER = $env:AGENT_LLM_PROVIDER.Trim().ToLower()
if (@("gemini", "ollama") -notcontains $env:AGENT_LLM_PROVIDER) {
    # Paid APIs are never used for the demo.
    Write-Warning "AGENT_LLM_PROVIDER '$($env:AGENT_LLM_PROVIDER)' is not allowed for the demo; using gemini."
    $env:AGENT_LLM_PROVIDER = "gemini"
}
if ($env:AGENT_LLM_PROVIDER -eq "gemini" -and -not $geminiKeySet) {
    Write-Warning "AGENT_LLM_PROVIDER is gemini but no GEMINI_API_KEY is set (environment or .env)."
}

$env:PYTHONPATH = Join-Path $DemoRoot "src"
$env:PYTHONUNBUFFERED = "1"
$env:CREDIT_RISK_BUCKET = $DemoBucket
$env:CREDIT_RISK_API_URL = "http://127.0.0.1:8000"
Remove-Item Env:CREDIT_RISK_ENABLE_MOCK -ErrorAction SilentlyContinue
