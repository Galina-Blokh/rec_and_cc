$ErrorActionPreference = 'Stop'
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'This acceptance build requires a disposable GitHub-hosted Windows runner.'
}
$root = Resolve-Path (Join-Path $PSScriptRoot '../..')
$qa = Join-Path $env:RUNNER_TEMP 'recandcc-acceptance'
$evidence = Join-Path $env:RUNNER_TEMP 'recandcc-evidence'
foreach ($dir in @($qa, $evidence)) {
    if (Test-Path -LiteralPath $dir) { throw 'Expected a fresh workspace.' }
    [IO.Directory]::CreateDirectory($dir) | Out-Null
}
function Get-VerifiedFile($Uri, $Destination, $Digest) {
    Invoke-WebRequest -Uri $Uri -OutFile $Destination
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash -ne $Digest) {
        throw 'Build tool digest mismatched.'
    }
}
$roslyn = Join-Path $qa 'roslyn.nupkg'
Get-VerifiedFile 'https://api.nuget.org/v3-flatcontainer/microsoft.net.compilers.toolset/4.14.0/microsoft.net.compilers.toolset.4.14.0.nupkg' $roslyn '941a9cf3ea618d88d01a3dd6b1a45a06bcf07716a9f81ce4031caa3edd24a845'
$inno = Join-Path $qa 'inno.exe'
Get-VerifiedFile 'https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe' $inno '8a5a6711c3766a6e5fb74f280ba0e3551e719ce94538d901fdbd1f8f9920b3f0'
$compiler = Join-Path $qa 'compiler'
$install = Start-Process -FilePath $inno -ArgumentList @('/VERYSILENT','/SUPPRESSMSGBOXES',
    '/CURRENTUSER','/NORESTART','/NOICONS',('/DIR="{0}"' -f $compiler)) -Wait -PassThru -WindowStyle Hidden
if ($install.ExitCode) { throw 'Inno compiler setup failed.' }

$previous = Join-Path $qa 'previous'
$current = Join-Path $qa 'current'
git -C $root config --local core.autocrlf false
if ($LASTEXITCODE) { throw 'Cannot select deterministic archive line endings.' }
git -C $root worktree add --detach $previous HEAD^1
if ($LASTEXITCODE) { throw 'Cannot check out previous revision.' }
git -C $root worktree add --detach $current HEAD
if ($LASTEXITCODE) { throw 'Cannot check out current revision.' }
& uv python install 3.12.16
if ($LASTEXITCODE) { throw 'Cannot provision the build interpreter.' }
$buildPython = & uv python find --managed-python 3.12.16
if ($LASTEXITCODE -or !(Test-Path -LiteralPath $buildPython)) { throw 'Cannot locate the build interpreter.' }
$provenance = [ordered]@{ event=$env:GITHUB_EVENT_NAME; ref=$env:GITHUB_REF; sha=$env:GITHUB_SHA; pr_head=$env:RCC_PR_HEAD
    run=$env:GITHUB_RUN_ID; attempt=$env:GITHUB_RUN_ATTEMPT; image=$env:ImageOS; image_version=$env:ImageVersion
    roslyn_sha256=(Get-FileHash $roslyn).Hash; inno_sha256=(Get-FileHash $inno).Hash; uv=(& uv --version) }
$provenance | ConvertTo-Json | Set-Content -Encoding utf8 "$evidence/provenance.json"
$runs = @()
foreach ($slot in @('previous','current')) {
    $source = if ($slot -eq 'current') { $current } else { $previous }
    $rev = git -C $source rev-parse HEAD
    if ($LASTEXITCODE -or $rev -notmatch '^[a-f0-9]{40}$') { throw 'Invalid Git revision.' }
    $dirty = git -C $source status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $dirty) { throw 'Build scripts and inputs must match the source revision.' }
    $stage = Join-Path $qa "$slot-stage"
    $tools = Join-Path $source 'scripts/windows'
    $out = Join-Path $qa "$slot-output"
    [IO.Directory]::CreateDirectory($out) | Out-Null
    & "$tools/build_launchers.ps1" -CompilerPackage $roslyn -Output $stage
    & $buildPython "$tools/build_runtime.py" "$stage/v-$rev" --cache "$qa/input-cache"
    if ($LASTEXITCODE) { throw "Runtime build failed for $slot." }
    $notices = Join-Path $tools 'stage_upstream_notices.ps1'
    $fallback = !(Test-Path -LiteralPath $notices)
    if ($fallback) { $notices = "$current/scripts/windows/stage_upstream_notices.ps1" }
    & $notices -Runtime "$stage/v-$rev"
    $runtimePython = "$stage/v-$rev/python.exe"
    & $runtimePython -I -B -c "import faster_whisper, sherpa_onnx, uharfbuzz, PIL, numpy, tkinter, keyring; assert tkinter.Tcl().eval('info patchlevel'); assert type(keyring.get_keyring()).__name__ == 'WinVaultKeyring'"
    if ($LASTEXITCODE) { throw 'Bundled native library, Tcl or credential backend smoke failed.' }
    [IO.File]::WriteAllText("$stage/current.txt", "v-$rev")
    & $buildPython -X utf8 "$tools/payload_sbom.py" $stage > "$evidence/$slot.cdx.json"
    if ($LASTEXITCODE) { throw 'Inventory failed.' }
    $version = if ($slot -eq 'current') { '0.1.1' } else { '0.1.0' }
    & "$compiler/ISCC.exe" /Qp "/DStage=$stage" "/DRevision=$rev" "/DProductVersion=$version" "/O$out" "$tools/recandcc.iss"
    if ($LASTEXITCODE) { throw 'Installer compilation failed.' }
    $files = @(Get-ChildItem -LiteralPath $out -File -Filter '*.exe')
    if ($files.Count -ne 1) { throw 'Expected one unsigned setup file.' }
    $runs += [ordered]@{ slot=$slot; revision=$rev; file=$files[0].Name; bytes=$files[0].Length;
        notices_revision=$(if ($fallback) {git -C $current rev-parse HEAD} else {$rev}); notices_sha256=(Get-FileHash $notices).Hash
        sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $files[0].FullName).Hash }
}
$runs | ConvertTo-Json | Set-Content -Encoding utf8 "$evidence/builds.json"
