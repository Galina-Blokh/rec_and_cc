param([Parameter(Mandatory)][string]$ExpectedSid)
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if ($identity.User.Value -ne $ExpectedSid -or $identity.Name -notmatch '\\rccqa[0-9a-f]{10}$' -or
    $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) -or
    (Split-Path -Leaf $PSScriptRoot) -notmatch '^RecAndCC-QA-[0-9a-f]{32}$') { throw 'Invalid disposable guest.' }
$results = Join-Path $PSScriptRoot 'results'
$receipt = Join-Path $results 'acceptance.txt'
function Assert-Guest($Condition, [string]$Label) {
    if (!$Condition) { throw $Label }
    Add-Content -LiteralPath $receipt -Value "PASS $Label"
}
function Run-Setup($Exe, [string[]]$Options, [bool]$ShouldPass = $true) {
    $configBeforeSetup = (Get-FileHash -LiteralPath $config).Hash
    $process = Start-Process -FilePath $Exe -ArgumentList (@('/VERYSILENT','/NORESTART','/SUPPRESSMSGBOXES') + $Options) -WindowStyle Hidden -PassThru -Wait
    Assert-Guest (($process.ExitCode -eq 0) -eq $ShouldPass) ('setup exit, expected success=' + $ShouldPass)
    Assert-Guest ((Get-FileHash -LiteralPath $config).Hash -eq $configBeforeSetup) 'setup preserves the current configuration'
}
function Test-Installed($Build, [string[]]$Command) {
    & $cli @Command | Out-Null
    Assert-Guest ($LASTEXITCODE -eq 0) ("installed CLI runs on " + $Build.slot)
    & "$installRoot/v-$($Build.revision)/python.exe" -I -B "$PSScriptRoot/check_installed_tray.py" (Join-Path $installRoot 'RecAndCC.exe')
    Assert-Guest ($LASTEXITCODE -eq 0) ("installed native tray launches and exits on " + $Build.slot)
}
try {
    $guestProfile = [Environment]::GetFolderPath('UserProfile')
    Assert-Guest ($env:USERPROFILE -eq $guestProfile) 'guest has its own profile'
    $tempProbe = [IO.Path]::GetTempFileName()
    try { Assert-Guest ([IO.File]::Exists("$guestProfile\AppData\Local\Temp\$([IO.Path]::GetFileName($tempProbe))")) 'TEMP maps to the guest profile' }
    finally { [IO.File]::Delete($tempProbe) }
    $inherited = Get-ChildItem Env: | Where-Object { $_.Name -match '^(RUNNER_|GITHUB_|ACTIONS_)' -and $_.Value -cne [Environment]::GetEnvironmentVariable($_.Name,'Machine') }
    Assert-Guest (!$inherited) 'guest has no runner-specific process environment'
    $env:PATH = Join-Path $env:SystemRoot 'System32'
    $env:HF_HUB_OFFLINE = '1'
    $env:HF_HUB_DISABLE_TELEMETRY = '1'
    $local = [Environment]::GetFolderPath('LocalApplicationData')
    $installRoot = Join-Path $local 'Programs\RecAndCC\App'
    $configDir = Join-Path $local 'RecAndCC'
    $cuda = Join-Path $local 'Programs\RecAndCC\cuda'
    $recordings = Join-Path ([Environment]::GetFolderPath('MyDocuments')) ('RecAndCC QA ' + [char]0x05d1)
    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    $expected = '"' + (Join-Path $installRoot 'RecAndCC.exe') + '" run'
    $previous, $current = (Get-Content -Raw "$PSScriptRoot/builds.json" | ConvertFrom-Json)
    Assert-Guest ($previous.slot -ceq 'previous' -and $current.slot -ceq 'current' -and $previous.revision -ne $current.revision) 'two distinct Git builds in order'
    Assert-Guest (!(Test-Path -LiteralPath $installRoot)) 'fresh profile'
    Assert-Guest (!(Get-Command python.exe,uv.exe -ErrorAction SilentlyContinue)) 'standalone PATH'
    $hf = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.cache/huggingface/hub'
    $sentinels = @("$cuda/keep.txt","$configDir/notes-fixture","$configDir/voices/keep.txt",
        "$configDir/Cache/models/keep.txt","$hf/keep.txt","$recordings/pending-fixture")
    foreach ($file in $sentinels) { [IO.Directory]::CreateDirectory((Split-Path -Parent $file)) | Out-Null }
    foreach ($file in $sentinels) { [IO.File]::WriteAllText($file, 'synthetic') }
    $config = Join-Path $configDir 'config.toml'
    $setting = @("hotkey = ''",("output_dir = '{0}'" -f $recordings),"[detection]","mode = 'off'")
    [IO.File]::WriteAllLines($config, $setting)
    $first = Join-Path $PSScriptRoot 'previous.exe'
    $second = Join-Path $PSScriptRoot 'current.exe'
    Assert-Guest ((Get-FileHash $first).Hash -eq $previous.sha256 -and (Get-FileHash $second).Hash -eq $current.sha256) 'guest verifies both installer digests'
    Run-Setup $first @('/TASKS=startup')
    Assert-Guest ((Get-ItemPropertyValue $runKey RecAndCC) -ceq $expected) 'stable login command'
    $cli = Join-Path $installRoot 'rcc.exe'
    Test-Installed $previous @('--help')
    $seed = @'
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys, wave
from recandcc.models import SessionInfo, Track, TriggerKind
folder = Path(sys.argv[1]) / '2026-01-01' / '120000_manual'
folder.mkdir(parents=True)
with wave.open(str(folder / 'others.wav'), 'wb') as wav:
    wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
    wav.writeframes(bytes(32000))
start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
SessionInfo(folder.name, folder, start, TriggerKind.MANUAL, ended_at=start + timedelta(seconds=1),
            tracks={Track.OTHERS: 'others.wav'}).save()
'@
    & "$installRoot/v-$($previous.revision)/python.exe" -I -B -c $seed $recordings
    Assert-Guest ($LASTEXITCODE -eq 0) 'previous runtime saves a finished session awaiting transcription'
    $runtime = [Threading.Mutex]::new($false, 'Global\RecAndCC.' + $ExpectedSid + '.Runtime')
    try { Run-Setup $second @() $false } finally { $runtime.Dispose() }
    Assert-Guest ((Get-Content -Raw "$installRoot/current.txt").Trim() -eq ('v-' + $previous.revision)) 'busy upgrade preserves active build'
    & $cli autostart off | Out-Null
    Assert-Guest ($LASTEXITCODE -eq 0) 'installed app disables its own login entry'
    [IO.File]::WriteAllBytes($cli, [byte[]](1,2,3))
    Run-Setup $first @()
    & $cli --help | Out-Null
    Assert-Guest ($LASTEXITCODE -eq 0) 'repair restores the CLI'
    Assert-Guest (!(Get-ItemProperty -Path $runKey -Name RecAndCC -ErrorAction SilentlyContinue)) 'silent repair respects login off'
    & $cli autostart on | Out-Null
    Assert-Guest ($LASTEXITCODE -eq 0) 'installed app enables login'
    Run-Setup $second @()
    Assert-Guest ((Get-Content -Raw "$installRoot/current.txt").Trim() -eq ('v-' + $current.revision)) 'upgrade selects new revision'
    $discover = @'
from pathlib import Path
import sys
from recandcc.ui.common import untranscribed_sessions
session, = untranscribed_sessions(Path(sys.argv[1]))
assert session.id == '120000_manual' and (session.directory / 'others.wav').stat().st_size > 32000
session.transcribed = True  # keep the test audio and avoid inference during the tray smoke
session.save()
'@
    & "$installRoot/v-$($current.revision)/python.exe" -I -B -c $discover $recordings
    Assert-Guest ($LASTEXITCODE -eq 0) 'new runtime pending-session scan finds the session and track'
    Assert-Guest ((Get-ItemPropertyValue $runKey RecAndCC) -ceq $expected) 'login survives upgrade'
    Test-Installed $current @('autostart','on')
    Run-Setup $first @()
    Assert-Guest ((Get-Content -Raw "$installRoot/current.txt").Trim() -eq ('v-' + $previous.revision)) 'rollback selects previous revision'
    $uninstall = Join-Path $installRoot 'unins000.exe'
    Run-Setup $uninstall @()
    Assert-Guest (!(Get-ItemProperty -Path $runKey -Name RecAndCC -ErrorAction SilentlyContinue)) 'owned login entry removed'
    Run-Setup $second @()
    $foreign = 'unrelated synthetic program'
    New-ItemProperty -Path $runKey -Name RecAndCC -PropertyType String -Value $foreign -Force | Out-Null
    $active = (Get-Content -Raw "$installRoot/current.txt").Trim()
    Assert-Guest ($active -match '^v-[a-f0-9]{40}$') 'validated runtime directory'
    [IO.File]::WriteAllBytes((Join-Path $installRoot "$active/python.exe"), [byte[]](1,2,3))
    Run-Setup $uninstall @()
    Assert-Guest (!(Test-Path -LiteralPath $cli)) 'damaged runtime can be removed'
    Assert-Guest ((Get-ItemPropertyValue $runKey RecAndCC) -ceq $foreign) 'foreign login entry retained'
    Assert-Guest ((Get-Item -LiteralPath "$recordings/2026-01-01/120000_manual/others.wav").Length -gt 32000) 'session audio survives removal'
    foreach ($file in $sentinels) { Assert-Guest ([IO.File]::ReadAllText($file) -ceq 'synthetic') 'adjacent or user data retained' }
    [IO.File]::WriteAllText((Join-Path $results 'passed'), 'yes')
} catch {
    Add-Content -LiteralPath $receipt -Value ("FAIL " + $_.Exception.Message)
    exit 1
}
