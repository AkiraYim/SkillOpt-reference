[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$url = "http://127.0.0.1:7860/"
$port = 7860
$outputDir = Join-Path $repoRoot "outputs\meeting_actions_demo"
$pidFile = Join-Path $outputDir "webui.pid"
$stdoutLog = Join-Path $outputDir "webui.stdout.log"
$stderrLog = Join-Path $outputDir "webui.stderr.log"

New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

function Get-DemoListener {
    $connection = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $connection) {
        return $null
    }
    return Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)" -ErrorAction SilentlyContinue
}

function Resolve-DemoPython {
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
    $listener = Get-DemoListener
    if ($listener) {
        if ($listener.CommandLine -match "demos\.meeting_actions\.app") {
            Set-Content -LiteralPath $pidFile -Value $listener.ProcessId -Encoding ascii
            Write-Host "SkillOpt Demo is already running (PID $($listener.ProcessId))."
            if (-not $NoBrowser) {
                Start-Process $url
            }
            exit 0
        }
        throw "Port $port is occupied by another process (PID $($listener.ProcessId))."
    }

    $python = Resolve-DemoPython
    Write-Host "Using Python: $python"

    Push-Location $repoRoot
    try {
        & $python -c "import gradio; import demos.meeting_actions.app" 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "Demo dependencies are missing. Run: python -m pip install -e .[webui,dev]"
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
        -ArgumentList @("-m", "demos.meeting_actions.app") `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog `
        -PassThru

    Set-Content -LiteralPath $pidFile -Value $process.Id -Encoding ascii
    Write-Host "Starting SkillOpt Demo (PID $($process.Id))..."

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
        Write-Host "Demo did not become ready. Recent error log:"
        if (Test-Path -LiteralPath $stderrLog) {
            Get-Content -LiteralPath $stderrLog -Tail 30
        }
        throw "SkillOpt Demo startup timed out."
    }

    Write-Host "SkillOpt Demo is ready: $url"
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
