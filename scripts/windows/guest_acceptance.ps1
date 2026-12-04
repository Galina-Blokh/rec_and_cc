$ErrorActionPreference = 'Stop'
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'A disposable GitHub-hosted Windows runner is required.'
}
$qa = Join-Path $env:RUNNER_TEMP 'recandcc-acceptance'
$evidence = Join-Path $env:RUNNER_TEMP 'recandcc-evidence'
$workspace = Join-Path ([Environment]::GetFolderPath('CommonDocuments')) ('RecAndCC-QA-' + [guid]::NewGuid().ToString('N'))
$results = Join-Path $workspace 'results'
$guest = 'rccqa' + [guid]::NewGuid().ToString('N').Substring(0,10)
$password = ConvertTo-SecureString ('Aa1!' + [guid]::NewGuid().ToString('N')) -AsPlainText -Force
$account = New-LocalUser -Name $guest -Password $password -Description 'RecAndCC disposable CI guest'
try {
    $users = Get-LocalGroup -SID 'S-1-5-32-545'
    if ($account.SID -notin @((Get-LocalGroupMember -Group $users).SID)) { Add-LocalGroupMember -Group $users -Member $account }
    [IO.Directory]::CreateDirectory($results) | Out-Null
    $sid = '*' + $account.SID.Value
    & icacls.exe $workspace /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' ($sid + ':(OI)(CI)RX') | Out-Null
    if ($LASTEXITCODE) { throw 'Cannot grant guest read access.' }
    & icacls.exe $results /grant ($sid + ':(OI)(CI)M') | Out-Null
    if ($LASTEXITCODE) { throw 'Cannot grant guest evidence access.' }
    Copy-Item -LiteralPath "$PSScriptRoot/test_installed_runtime.ps1","$PSScriptRoot/check_installed_tray.py","$evidence/builds.json" -Destination $workspace
    foreach ($build in (Get-Content -Raw "$evidence/builds.json" | ConvertFrom-Json)) {
        $installer = Join-Path "$qa/$($build.slot)-output" $build.file
        Copy-Item -LiteralPath $installer -Destination "$workspace/$($build.slot).exe"
    }
    $shell = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
    $start = [Diagnostics.ProcessStartInfo]::new($shell)
    $start.UserName = $guest
    $start.Domain = $env:COMPUTERNAME
    $start.Password = $password
    $start.LoadUserProfile = $true
    $start.UseShellExecute = $false
    $start.WindowStyle = 'Hidden'
    $start.WorkingDirectory = $workspace
    foreach ($arg in '-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',"$workspace/test_installed_runtime.ps1",'-ExpectedSid',$account.SID.Value) {
        $start.ArgumentList.Add($arg)
    }
    $result = [Diagnostics.Process]::Start($start) # Windows supplies this user's environment.
    if (!$result.WaitForExit(1800000)) { $result.Kill($true); throw 'Standard-user acceptance timed out.' }
    if ($result.ExitCode -ne 0 -or !(Test-Path -LiteralPath "$results/passed")) { throw 'Standard-user acceptance failed.' }
} finally {
    if (Test-Path -LiteralPath "$results/acceptance.txt") {
        Copy-Item -LiteralPath "$results/acceptance.txt" -Destination $evidence
        Get-Content -LiteralPath "$results/acceptance.txt"
    }
    Remove-LocalUser -SID $account.SID -ErrorAction Continue
}
