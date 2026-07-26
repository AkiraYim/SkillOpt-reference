[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$port = 7860
$outputDir = Join-Path $repoRoot "outputs\meeting_actions_demo"
$pidFile = Join-Path $outputDir "webui.pid"

function Get-ProcessInfo([int]$ProcessId) {
    return Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}

try {
    $targetIds = [System.Collections.Generic.HashSet[int]]::new()

    if (Test-Path -LiteralPath $pidFile) {
        $savedPid = 0
        if ([int]::TryParse((Get-Content -LiteralPath $pidFile -Raw).Trim(), [ref]$savedPid)) {
            $savedProcess = Get-ProcessInfo $savedPid
            if ($savedProcess -and $savedProcess.CommandLine -match "demos\.meeting_actions\.app") {
                [void]$targetIds.Add($savedPid)
            }
        }
    }

    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($listener) {
        $listenerProcess = Get-ProcessInfo $listener.OwningProcess
        if ($listenerProcess -and $listenerProcess.CommandLine -match "demos\.meeting_actions\.app") {
            [void]$targetIds.Add([int]$listener.OwningProcess)
        }
        elseif ($listenerProcess) {
            throw "Port $port belongs to another process (PID $($listenerProcess.ProcessId)); it was not stopped."
        }
    }

    $workers = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "demos\.meeting_actions\.worker" })
    foreach ($worker in $workers) {
        if ($worker.CommandLine -match '--run-id\s+([^\s"]+)') {
            $runId = $Matches[1].Trim('"')
            $runDir = Join-Path $outputDir $runId
            if (Test-Path -LiteralPath $runDir -PathType Container) {
                Set-Content -LiteralPath (Join-Path $runDir ".cancel_requested") -Value "1" -Encoding ascii
            }
        }
        [void]$targetIds.Add([int]$worker.ProcessId)
    }

    if ($targetIds.Count -eq 0) {
        Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
        Write-Host "SkillOpt Demo is not running."
        exit 0
    }

    foreach ($targetId in $targetIds) {
        Stop-Process -Id $targetId -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped Demo process PID $targetId."
    }

    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    Write-Host "SkillOpt Demo has been closed."
    exit 0
}
catch {
    Write-Error $_.Exception.Message
    exit 1
}
