[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Backend,

  [string]$GcsBucket = '',

  [string]$SccachePath = '',

  [string]$ExpectedProcessName = 'sccache',

  [int]$StopTimeoutMs = 5000,

  [int]$PortFreeGraceMs = 2000,

  [int]$PortFreeKillMs = 3000,

  [int]$StatsTimeoutMs = 3000,

  [string]$LockName = ''
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

if (-not $env:RUNNER_NAME) {
  throw 'RUNNER_NAME must be set on self-hosted runners.'
}
if (-not $env:RUNNER_TOOL_CACHE) {
  throw 'RUNNER_TOOL_CACHE must be set on self-hosted runners.'
}
if (-not $env:GITHUB_ENV) {
  throw 'GITHUB_ENV must be set.'
}

$sccache = if ($SccachePath) {
  (Resolve-Path -LiteralPath $SccachePath -ErrorAction Stop).Path
} else {
  (Get-Command sccache -CommandType Application -ErrorAction Stop).Source
}

function Normalize-DirPath([string]$PathValue) {
  if (-not $PathValue) { return '' }
  $trimmed = $PathValue.Trim().Trim('"')
  if (-not $trimmed) { return '' }
  try {
    $trimmed = [System.IO.Path]::GetFullPath($trimmed)
  } catch {
  }
  return ($trimmed -replace '\\', '/').TrimEnd('/').ToLowerInvariant()
}

function Get-ListeningPids([int]$LocalPort) {
  if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
    try {
      return @(
        Get-NetTCPConnection -LocalPort $LocalPort -State Listen -ErrorAction SilentlyContinue |
          Select-Object -ExpandProperty OwningProcess -Unique |
          Where-Object { $_ -gt 0 }
      )
    } catch {
      # Fall back to netstat if CIM queries are unavailable.
    }
  }
  $ownerPids = [System.Collections.Generic.HashSet[int]]::new()
  $pattern = "^\s*TCP\s+\S+:$LocalPort\s+\S+\s+LISTENING\s+(\d+)\s*$"
  foreach ($line in (& netstat -ano -p tcp 2>$null)) {
    if ($line -match $pattern) {
      $ownerPid = [int]$Matches[1]
      if ($ownerPid -gt 0) { [void]$ownerPids.Add($ownerPid) }
    }
  }
  return @($ownerPids)
}

function Get-ProcessIdentity([int]$ProcessId) {
  try {
    $proc = Get-Process -Id $ProcessId -ErrorAction Stop
    $startTicks = $proc.StartTime.ToUniversalTime().Ticks
    $exePath = ''
    try {
      if ($proc.Path) {
        $exePath = [System.IO.Path]::GetFullPath($proc.Path)
      }
    } catch {
      $exePath = ''
    }
    return [pscustomobject]@{
      Pid        = $proc.Id
      Name       = $proc.ProcessName
      StartTicks = [long]$startTicks
      Path       = $exePath
    }
  } catch {
    return $null
  }
}

function Test-SameProcessAlive([int]$ProcessId, [long]$ExpectedStartTicks, [string]$ProcName) {
  $id = Get-ProcessIdentity $ProcessId
  if (-not $id) { return $false }
  return ($id.StartTicks -eq $ExpectedStartTicks -and $id.Name -ieq $ProcName)
}

function Wait-ProcessExit([int]$ProcessId, [long]$ExpectedStartTicks, [string]$ProcName, [int]$TimeoutMs) {
  $deadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMs)
  while ([DateTime]::UtcNow -lt $deadline) {
    if (-not (Test-SameProcessAlive $ProcessId $ExpectedStartTicks $ProcName)) { return $true }
    Start-Sleep -Milliseconds 100
  }
  return (-not (Test-SameProcessAlive $ProcessId $ExpectedStartTicks $ProcName))
}

function Wait-PortFree([int]$LocalPort, [int]$TimeoutMs) {
  $deadline = [DateTime]::UtcNow.AddMilliseconds($TimeoutMs)
  while ([DateTime]::UtcNow -lt $deadline) {
    if ((Get-ListeningPids $LocalPort).Count -eq 0) { return $true }
    Start-Sleep -Milliseconds 100
  }
  return ((Get-ListeningPids $LocalPort).Count -eq 0)
}

function Test-PortBindable([int]$LocalPort) {
  if ((Get-ListeningPids $LocalPort).Count -gt 0) { return $false }
  $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $LocalPort)
  try {
    $listener.ExclusiveAddressUse = $true
    $listener.Start()
    return $true
  } catch {
    return $false
  } finally {
    try { $listener.Stop() } catch {}
  }
}

function Invoke-BoundedProcess(
  [string]$FilePath,
  [string]$Arguments,
  [hashtable]$EnvOverrides,
  [int]$TimeoutMs,
  [string]$WorkingDirectory = ''
) {
  if ($FilePath -match '\.(cmd|bat)$') {
    $comspec = if ($env:ComSpec) { $env:ComSpec } else { 'cmd.exe' }
    $psi = [System.Diagnostics.ProcessStartInfo]::new($comspec, "/d /c `"`"$FilePath`" $Arguments`"")
  } else {
    $psi = [System.Diagnostics.ProcessStartInfo]::new($FilePath, $Arguments)
  }
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  if ($WorkingDirectory) {
    $psi.WorkingDirectory = $WorkingDirectory
  }
  if ($EnvOverrides) {
    foreach ($entry in $EnvOverrides.GetEnumerator()) {
      $psi.Environment[$entry.Key] = [string]$entry.Value
    }
  }
  $proc = [System.Diagnostics.Process]::Start($psi)
  try {
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $exited = $proc.WaitForExit($TimeoutMs)
    $timedOut = -not $exited
    if ($timedOut) {
      try { $proc.Kill($true) } catch { try { $proc.Kill() } catch {} }
      [void]$proc.WaitForExit(2000)
    }
    $stdout = ''
    $stderr = ''
    try {
      if ($outTask.Wait(1000)) { $stdout = $outTask.Result }
    } catch {}
    try {
      if ($errTask.Wait(1000)) { $stderr = $errTask.Result }
    } catch {}
    return [pscustomobject]@{
      TimedOut = $timedOut
      ExitCode = if ($timedOut) { -1 } else { $proc.ExitCode }
      StdOut   = $stdout
      StdErr   = $stderr
    }
  } finally {
    $proc.Dispose()
  }
}

function Test-ClaimedByOtherSlot([string]$RuntimeDir, [string]$MySlotKey, [int]$ProcessId, [long]$StartTicks) {
  foreach ($file in (Get-ChildItem -LiteralPath $RuntimeDir -Filter 'slot-*.json' -File -ErrorAction SilentlyContinue)) {
    try {
      $record = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
    } catch {
      continue
    }
    if (-not $record -or $record.slot_key -eq $MySlotKey) { continue }
    if ([int]$record.pid -eq $ProcessId -and [long]$record.start_time_utc_ticks -eq $StartTicks) {
      return $true
    }
  }
  return $false
}

function Test-SameSlotLegacyStats([int]$Port) {
  $res = Invoke-BoundedProcess `
    -FilePath $sccache `
    -Arguments '--show-stats' `
    -EnvOverrides @{ SCCACHE_SERVER_PORT = "$Port" } `
    -TimeoutMs $StatsTimeoutMs
  if ($res.TimedOut -or $res.ExitCode -ne 0) {
    return $false
  }

  $baseMatch = [regex]::Match($res.StdOut, '(?m)^\s*Base directories\s+(.+?)\s*$')
  if (-not $baseMatch.Success) { return $false }
  $expectedWorkspace = Normalize-DirPath $env:GITHUB_WORKSPACE
  if (-not $expectedWorkspace) { return $false }
  $reportedBases = @(
    $baseMatch.Groups[1].Value -split ',' |
      ForEach-Object { Normalize-DirPath $_ } |
      Where-Object { $_ }
  )
  if ($reportedBases -notcontains $expectedWorkspace) { return $false }

  $locMatch = [regex]::Match($res.StdOut, '(?m)^\s*Cache location\s+(.+?)\s*$')
  if (-not $locMatch.Success) { return $false }
  $locValue = $locMatch.Groups[1].Value.Trim()
  if ($GcsBucket) {
    $bucketMatch = [regex]::Match($locValue, '\bname:\s*([^,\s]+)')
    $prefixMatch = [regex]::Match($locValue, '\bprefix:\s*([^,\s]+)')
    if (-not $bucketMatch.Success -or -not $prefixMatch.Success) { return $false }
    $arch = if ($env:RUNNER_ARCH) { $env:RUNNER_ARCH.ToLowerInvariant() } else { 'x64' }
    $expectedPrefix = "inferssd/windows/$arch/$Backend".Trim('/').ToLowerInvariant()
    $actualBucket = $bucketMatch.Groups[1].Value.Trim()
    $actualPrefix = $prefixMatch.Groups[1].Value.Trim('/').ToLowerInvariant()
    return ($actualBucket -ceq $GcsBucket -and $actualPrefix -eq $expectedPrefix)
  }

  $diskMatch = [regex]::Match($locValue, '^Local disk:\s*(.+)$')
  if (-not $diskMatch.Success) { return $false }
  $expectedDir = Normalize-DirPath $env:SCCACHE_DIR
  if (-not $expectedDir) { return $false }
  return ((Normalize-DirPath $diskMatch.Groups[1].Value) -eq $expectedDir)
}

function Stop-OwnedDaemon([int]$Port, [int]$OwnerPid, [long]$OwnerStartTicks) {
  if (-not (Test-SameProcessAlive $OwnerPid $OwnerStartTicks $ExpectedProcessName)) {
    return
  }

  $listeners = @(Get-ListeningPids $Port)
  if ($listeners.Count -eq 1 -and $listeners[0] -eq $OwnerPid) {
    $stopRes = Invoke-BoundedProcess `
      -FilePath $sccache `
      -Arguments '--stop-server' `
      -EnvOverrides @{ SCCACHE_SERVER_PORT = "$Port" } `
      -TimeoutMs $StopTimeoutMs
    if ($stopRes.TimedOut) {
      Write-Warning "sccache --stop-server on port $Port timed out after $($StopTimeoutMs)ms; terminating stop client."
    } elseif ($stopRes.ExitCode -eq 0) {
      Write-Host "Stopped previous sccache server (PID $OwnerPid) on port $Port."
    }
  }

  if (-not (Wait-ProcessExit $OwnerPid $OwnerStartTicks $ExpectedProcessName $PortFreeGraceMs)) {
    if (Test-SameProcessAlive $OwnerPid $OwnerStartTicks $ExpectedProcessName) {
      Write-Warning "Force-terminating lingering same-slot sccache daemon PID $OwnerPid on port $Port."
      Stop-Process -Id $OwnerPid -Force -ErrorAction SilentlyContinue
    }
    if (-not (Wait-ProcessExit $OwnerPid $OwnerStartTicks $ExpectedProcessName $PortFreeKillMs)) {
      throw "Same-slot sccache daemon PID $OwnerPid on port $Port did not exit after force termination."
    }
  }
  [void](Wait-PortFree $Port $PortFreeKillMs)
}

$slotKey = "$($env:RUNNER_NAME):$Backend"
$hash = [System.Security.Cryptography.SHA256]::Create().ComputeHash(
  [System.Text.Encoding]::UTF8.GetBytes($slotKey)
)
$slotId = ([System.BitConverter]::ToString($hash) -replace '-', '').Substring(0, 16).ToLowerInvariant()
$portBase = 4230
$portSpan = 700
$preferredPort = $portBase + ([BitConverter]::ToUInt16($hash, 0) % $portSpan)
$safeBackend = $Backend -replace '[^A-Za-z0-9._-]', '_'

# Keep runtime state and logs outside GITHUB_WORKSPACE and RUNNER_TEMP so the daemon
# never holds open handles in per-job directories cleaned between runs.
$runtimeDir = Join-Path $env:RUNNER_TOOL_CACHE 'inferssd-sccache-runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
$slotStatePath = Join-Path $runtimeDir "slot-$slotId.json"

$mutex = $null
$candidateLocks = if ($LockName) {
  @($LockName)
} else {
  @('Global\inferssd-sccache-port-alloc', 'Local\inferssd-sccache-port-alloc')
}
foreach ($name in $candidateLocks) {
  try {
    $mutex = [System.Threading.Mutex]::new($false, $name)
    break
  } catch [System.UnauthorizedAccessException] {
    continue
  }
}

$hasLock = $false
try {
  if ($mutex) {
    try {
      $hasLock = $mutex.WaitOne(30000)
    } catch [System.Threading.AbandonedMutexException] {
      $hasLock = $true
    }
    if (-not $hasLock) {
      throw 'Timed out waiting for sccache port allocation lock.'
    }
  }

  # 1. Stop any leftover daemon previously recorded for this exact slot.
  $handledRecorded = $false
  if (Test-Path -LiteralPath $slotStatePath -PathType Leaf) {
    $state = $null
    try {
      $state = Get-Content -LiteralPath $slotStatePath -Raw | ConvertFrom-Json
    } catch {
      $state = $null
    }
    if ($state -and $state.slot_key -eq $slotKey) {
      $recPid = [int]$state.pid
      $recTicks = [long]$state.start_time_utc_ticks
      $recPort = [int]$state.port
      if (Test-SameProcessAlive $recPid $recTicks $ExpectedProcessName) {
        Stop-OwnedDaemon -Port $recPort -OwnerPid $recPid -OwnerStartTicks $recTicks
        $handledRecorded = $true
      }
    }
    Remove-Item -LiteralPath $slotStatePath -Force -ErrorAction SilentlyContinue
  }

  # 2. One-time legacy bootstrap: if an unrecorded pre-existing sccache daemon is on
  #    this slot's preferred port, reset it ONLY when executable path, slot claims, and
  #    read-only --show-stats all prove it belongs to this exact runner slot.
  if (-not $handledRecorded) {
    $legacyPids = @(Get-ListeningPids $preferredPort)
    if ($legacyPids.Count -eq 1) {
      $candId = Get-ProcessIdentity $legacyPids[0]
      $exeMatches = $false
      if ($candId -and $candId.Name -ieq $ExpectedProcessName) {
        if ($sccache.EndsWith('.exe', [System.StringComparison]::OrdinalIgnoreCase)) {
          $exeMatches = ($candId.Path -and ($candId.Path -ieq $sccache))
        } else {
          $exeMatches = $true
        }
      }
      if ($exeMatches -and
          -not (Test-ClaimedByOtherSlot -RuntimeDir $runtimeDir -MySlotKey $slotKey -ProcessId $candId.Pid -StartTicks $candId.StartTicks) -and
          (Test-SameSlotLegacyStats -Port $preferredPort)) {
        Stop-OwnedDaemon -Port $preferredPort -OwnerPid $candId.Pid -OwnerStartTicks $candId.StartTicks
      } else {
        Write-Host "Port $preferredPort is held by another slot or process (PID $($legacyPids[0])); leaving it untouched."
      }
    } elseif ($legacyPids.Count -gt 1) {
      Write-Host "Port $preferredPort has multiple listeners; leaving them untouched."
    }
  }

  # 3. Select an exclusive free port, preferring the slot's deterministic port when free.
  $selectedPort = 0
  for ($offset = 0; $offset -lt $portSpan; $offset++) {
    $candidate = $portBase + (($preferredPort - $portBase + $offset) % $portSpan)
    if (Test-PortBindable $candidate) {
      $selectedPort = $candidate
      break
    }
  }
  if ($selectedPort -le 0) {
    throw "No free loopback port available in range $portBase..$($portBase + $portSpan - 1)."
  }
  if ($selectedPort -ne $preferredPort) {
    Write-Host "Slot preferred port $preferredPort was busy; selected free port $selectedPort."
  }

  $errorLog = Join-Path $runtimeDir "sccache-$safeBackend-$selectedPort.log"
  if (Test-Path -LiteralPath $errorLog) {
    Remove-Item -LiteralPath $errorLog -Force -ErrorAction SilentlyContinue
  }

  $startRes = Invoke-BoundedProcess `
    -FilePath $sccache `
    -Arguments '--start-server' `
    -EnvOverrides @{
      SCCACHE_SERVER_PORT = "$selectedPort"
      SCCACHE_ERROR_LOG   = $errorLog
    } `
    -TimeoutMs 30000 `
    -WorkingDirectory $runtimeDir

  if ($startRes.StdOut) { Write-Host $startRes.StdOut.TrimEnd() }
  if ($startRes.StdErr) { Write-Host $startRes.StdErr.TrimEnd() }

  if ($startRes.TimedOut -or $startRes.ExitCode -ne 0) {
    if (Test-Path -LiteralPath $errorLog) {
      Write-Host '--- sccache error log ---'
      Get-Content -LiteralPath $errorLog -Tail 100
    }
    if ($startRes.TimedOut) {
      throw "sccache --start-server on port $selectedPort timed out."
    }
    exit $startRes.ExitCode
  }

  # Record the exact daemon identity for this slot before releasing the allocation lock.
  $daemonIdentity = $null
  $deadline = [DateTime]::UtcNow.AddSeconds(3)
  while ([DateTime]::UtcNow -lt $deadline) {
    foreach ($listenerPid in (Get-ListeningPids $selectedPort)) {
      $id = Get-ProcessIdentity $listenerPid
      if ($id -and $id.Name -ieq $ExpectedProcessName) {
        $daemonIdentity = $id
        break
      }
    }
    if ($daemonIdentity) { break }
    Start-Sleep -Milliseconds 50
  }
  if (-not $daemonIdentity) {
    throw "Started sccache server on port $selectedPort, but could not identify listening '$ExpectedProcessName' process."
  }

  $record = [ordered]@{
    slot_key             = $slotKey
    port                 = $selectedPort
    pid                  = $daemonIdentity.Pid
    start_time_utc_ticks = $daemonIdentity.StartTicks
    process_name         = $daemonIdentity.Name
    executable_path      = $daemonIdentity.Path
  }
  $tmpStatePath = "$slotStatePath.tmp.$PID"
  ($record | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $tmpStatePath -Encoding utf8
  Move-Item -LiteralPath $tmpStatePath -Destination $slotStatePath -Force

  "SCCACHE_SERVER_PORT=$selectedPort" >> $env:GITHUB_ENV
  "SCCACHE_ERROR_LOG=$errorLog" >> $env:GITHUB_ENV
  Write-Host "Started fresh sccache server (PID $($daemonIdentity.Pid)) on port $selectedPort."
} finally {
  if ($hasLock -and $mutex) {
    try { $mutex.ReleaseMutex() } catch {}
  }
  if ($mutex) {
    $mutex.Dispose()
  }
}
