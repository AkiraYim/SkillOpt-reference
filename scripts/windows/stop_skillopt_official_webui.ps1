[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$port = 7861
$runtimeDir = Join-Path $repoRoot "outputs\skillopt_official_webui"
$pidFile = Join-Path $runtimeDir "webui.pid"

function Get-ProcessInfo([int]$ProcessId) {
    return Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}

try {
    $targetId = 0
    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($listener) {
        $listenerProcess = Get-ProcessInfo $listener.OwningProcess
        if ($listenerProcess -and $listenerProcess.CommandLine -match "skillopt_webui(?:\.app)?") {
            $targetId = [int]$listener.OwningProcess
        }
        elseif ($listenerProcess) {
            throw "Port $port belongs to another process (PID $($listenerProcess.ProcessId)); it was not stopped."
        }
    }

    if (-not $targetId -and (Test-Path -LiteralPath $pidFile)) {
        $savedPid = 0
        if ([int]::TryParse((Get-Content -LiteralPath $pidFile -Raw).Trim(), [ref]$savedPid)) {
            $savedProcess = Get-ProcessInfo $savedPid
            if ($savedProcess -and $savedProcess.CommandLine -match "skillopt_webui(?:\.app)?") {
                $targetId = $savedPid
            }
        }
    }

    if (-not $targetId) {
        Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
        Write-Host "SkillOpt official WebUI is not running."
        exit 0
    }

    Stop-Process -Id $targetId -Force -ErrorAction Stop
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    Write-Host "SkillOpt official WebUI has been closed (PID $targetId)."
    Write-Host "If training was launched, use the Stop button before closing the WebUI."
    exit 0
}
catch {
    Write-Error $_.Exception.Message
    exit 1
}
