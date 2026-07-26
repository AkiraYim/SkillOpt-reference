[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$url = "http://127.0.0.1:7861/"
$port = 7861
$runtimeDir = Join-Path $repoRoot "outputs\skillopt_official_webui"
$pidFile = Join-Path $runtimeDir "webui.pid"
$stdoutLog = Join-Path $runtimeDir "webui.stdout.log"
$stderrLog = Join-Path $runtimeDir "webui.stderr.log"

New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null

function Get-OfficialWebUiListener {
    $connection = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $connection) {
        return $null
    }
    return Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)" -ErrorAction SilentlyContinue
}

function Resolve-SkillOptPython {
    $candidates = [System.Collections.Generic.List[string]]::new()
    $candidates.Add((Join-Path $repoRoot ".venv\Scripts\python.exe"))
    if ($env:LOCALAPPDATA) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"))
    }
    foreach ($command in @(Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
        $candidates.Add($command.Source)
    }

    foreach ($candidate in @($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            continue
        }
        try {
            $resolved = & $candidate -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path -LiteralPath $resolved -PathType Leaf)) {
                return [string]$resolved
            }
        }
        catch {
            continue
        }
    }
    throw "Python 3.12 was not found. Install Python or create .venv first."
}

try {
    $listener = Get-OfficialWebUiListener
    if ($listener) {
        if ($listener.CommandLine -match "skillopt_webui(?:\.app)?") {
            Set-Content -LiteralPath $pidFile -Value $listener.ProcessId -Encoding ascii
            Write-Host "SkillOpt official WebUI is already running (PID $($listener.ProcessId))."
            Write-Host "Address: $url"
            if (-not $NoBrowser) {
                Start-Process $url
            }
            exit 0
        }
        throw "Port $port is occupied by another process (PID $($listener.ProcessId))."
    }

    $python = Resolve-SkillOptPython
    Write-Host "Using Python: $python"

    Push-Location $repoRoot
    try {
        & $python -c "import gradio; import skillopt_webui.app" 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "WebUI dependencies are missing. Run: python -m pip install -e .[webui]"
        }
    }
    finally {
        Pop-Location
    }

    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUNBUFFERED = "1"

    $process = Start-Process `
        -FilePath $python `
        -ArgumentList @("-m", "skillopt_webui.app", "--host", "127.0.0.1", "--port", "$port") `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog `
        -PassThru

    Set-Content -LiteralPath $pidFile -Value $process.Id -Encoding ascii
    Write-Host "Starting SkillOpt official WebUI (PID $($process.Id))..."

    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Milliseconds 500
        $process.Refresh()
        if ($process.HasExited) {
            break
        }
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                $ready = $true
                break
            }
        }
        catch {
            continue
        }
    }

    if (-not $ready) {
        if (-not $process.HasExited) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
        Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
        Write-Host "Official WebUI did not become ready. Recent error log:"
        if (Test-Path -LiteralPath $stderrLog) {
            Get-Content -LiteralPath $stderrLog -Tail 30
        }
        throw "SkillOpt official WebUI startup timed out."
    }

    Write-Host "SkillOpt official WebUI is ready: $url"
    Write-Host "Logs: $stdoutLog and $stderrLog"
    if (-not $NoBrowser) {
        Start-Process $url
    }
    exit 0
}
catch {
    Write-Error $_.Exception.Message
    exit 1
}
