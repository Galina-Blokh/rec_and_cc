[CmdletBinding()]
param([Parameter(Mandatory)][string]$CompilerPackage, [Parameter(Mandatory)][string]$Output)

$ErrorActionPreference = 'Stop'
$expected = '941A9CF3EA618D88D01A3DD6B1A45A06BCF07716A9F81CE4031CAA3EDD24A845'
$pkg = Get-Item -LiteralPath $CompilerPackage
if ((Get-FileHash -LiteralPath $pkg.FullName -Algorithm SHA256).Hash -ne $expected) {
    throw 'Expected the Microsoft.Net.Compilers.Toolset 4.14.0 NuGet archive.'
}
$dest = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $dest) { throw 'Choose a new output directory.' }
$parent = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
$stage = Join-Path $parent.FullName ([Guid]::NewGuid().ToString('N'))
$compiler = Join-Path $stage 'compiler'
$outDir = Join-Path $stage 'launchers'
[IO.Directory]::CreateDirectory($outDir) | Out-Null
try {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($pkg.FullName, $compiler)
    $csc = Join-Path $compiler 'tasks/net472/csc.exe'
    $framework = Join-Path $env:SystemRoot 'Microsoft.NET/Framework64/v4.0.30319'
    $source = Join-Path $PSScriptRoot 'Launcher.cs'
    $options = @('/nologo', '/noconfig', '/nostdlib+', '/optimize+', '/deterministic+',
        '/platform:x64', "/reference:$framework/mscorlib.dll", "/reference:$framework/System.dll",
        "/reference:$framework/System.Windows.Forms.dll")
    & $csc @options /target:winexe /define:GUI "/out:$outDir/RecAndCC.exe" $source
    if ($LASTEXITCODE -ne 0) {throw 'GUI launcher compilation failed.'}
    & $csc @options /target:exe "/out:$outDir/rcc.exe" $source
    if ($LASTEXITCODE -ne 0) {throw 'Console launcher compilation failed.'}
    [IO.Directory]::Move($outDir, $dest)
} finally {
    # The only removable directory is the GUID staging child created by this invocation.
    if ((Split-Path -Parent $stage) -eq $parent.FullName -and
        (Split-Path -Leaf $stage) -match '^[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
