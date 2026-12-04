[CmdletBinding()]
param([Parameter(Mandatory)][string]$Runtime)

# These four locked wheels omit their upstream license file from RECORD.
$ErrorActionPreference = 'Stop'
$packages = (Get-Content -LiteralPath (Join-Path $Runtime 'build-inputs.json') -Raw | ConvertFrom-Json).packages
$apache = 'CFC7749B96F63BD31C3C42B5C471BF756814053E847C10F3EB003417BC523D30'
$pins = @(
    @('ctranslate2', '4.8.4', 'OpenNMT/CTranslate2', '5de572ef60b67a0276c5989ee73d0072808ff4c3', '54AA79D9FE3C09E67A16DCD95B9E88676405A6EC174EFDA31036983CF7672ECB'),
    @('flatbuffers', '25.12.19', 'google/flatbuffers', '7e163021e59cca4f8e1e35a7c828b5c6b7915953', $apache),
    @('sherpa-onnx-core', '2.0.0', 'k2-fsa/sherpa-onnx', '8abb7c8f87eae85b2e75f9a4115236c978980add', $apache),
    @('tokenizers', '0.23.3', 'huggingface/tokenizers', '301277072263fb3830eb66eec7e47adadf76f1dc', 'C71D239DF91726FC519C6EB72D318EC65820627232B2F796219E87DCF35D0AB4')
)
foreach ($pin in $pins) {
    $name, $version, $repo, $revision, $digest = $pin
    if ($packages.$name -ne $version) { throw "Review upstream license pin for $name." }
    $dir = Join-Path $Runtime "licenses/upstream/$name-$version"
    [IO.Directory]::CreateDirectory($dir) | Out-Null
    $file = Join-Path $dir 'LICENSE'
    if (Test-Path -LiteralPath $file) {
        if ((Get-FileHash -LiteralPath $file).Hash -ne $digest) { throw "Unexpected staged license for $name." }
        continue
    }
    $pending = Join-Path $dir ([guid]::NewGuid().ToString('N'))
    try {
        Invoke-WebRequest -Uri "https://raw.githubusercontent.com/$repo/$revision/LICENSE" -OutFile $pending
        if ((Get-FileHash -LiteralPath $pending).Hash -ne $digest) { throw "License digest mismatch for $name." }
        [IO.File]::Move($pending, $file)
    } finally {
        if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
    }
}
