# Release tooling only. Use the x64 tool from the verified SDK package in windows-signing.md.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$File,
    [Parameter(Mandatory)][string]$SignTool,
    [Parameter(Mandatory)][string]$ExpectedSubject,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$ExpectedCertificateSha256
)

$ErrorActionPreference = 'Stop'
$sdkHash = 'A96BF5C2AC6152A7A4BC01B02C85FB6F58A6372EF4D145C951AEB4F49E760430'

function Get-CertificateDigest([System.Security.Cryptography.X509Certificates.X509Certificate2]$Cert) {
    $hasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        return [BitConverter]::ToString($hasher.ComputeHash($Cert.RawData)).Replace('-', '')
    } finally {
        $hasher.Dispose()
    }
}

$artifact = Get-Item -LiteralPath $File
$sdk = Get-Item -LiteralPath $SignTool
if ($artifact.Extension -notin '.exe', '.dll', '.pyd') {
    throw 'Expected a release EXE, DLL or PYD.'
}
# Deny replacement or modification between the identity check and the receipt.
$artifactStream = [IO.File]::Open($artifact.FullName, 'Open', 'Read', 'Read')
try {
    $toolStream = [IO.File]::Open($sdk.FullName, 'Open', 'Read', 'Read')
    try {
        if ((Get-FileHash -InputStream $toolStream -Algorithm SHA256).Hash -ne $sdkHash) {
            throw 'Unexpected Windows SDK SignTool digest.'
        }
        # SignTool exit 2 means warnings, including missing timestamps under /tw.
        $details = & $sdk.FullName verify /pa /all /tw /v $artifact.FullName 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "SignTool rejected the artifact (exit $LASTEXITCODE)."
        }
    } finally {
        $toolStream.Dispose()
    }
    # Get-AuthenticodeSignature prefers the catalog signer when both signatures exist.
    # Give each invocation a fresh type so Add-Type cannot reuse an older helper.
    if (![Environment]::Is64BitProcess) { throw 'Use 64-bit PowerShell.' }
    $namespace = 'RecAndCC.Release_' + [guid]::NewGuid().ToString('N')
    $typeName = "$namespace.EmbeddedSignature"
    if ($typeName -as [type]) { throw 'Unexpected existing signature reader.' }
    $source = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'EmbeddedSignature.cs'))
    $types = @(Add-Type -TypeDefinition ($source.Replace('RecAndCC.Release', $namespace)) -PassThru |
        Where-Object FullName -CEQ $typeName)
    if ($types.Count -ne 1) { throw 'Cannot load the embedded signature reader.' }
    $reader = $types[0]
    $der = $reader::Read($artifactStream)
    if ($der.Length -ne 2 -or !$der[0] -or !$der[1]) {
        throw 'The Authenticode signer or timestamp certificate is missing.'
    }
    $cert = [Security.Cryptography.X509Certificates.X509Certificate2]::new($der[0])
    $timestamp = $null
    try {
        $timestamp = [Security.Cryptography.X509Certificates.X509Certificate2]::new($der[1])
        $leaf = Get-CertificateDigest $cert
        if ($cert.Subject -cne $ExpectedSubject -or $leaf -ne $ExpectedCertificateSha256) {
            throw 'The primary signer does not match the approved release identity.'
        }
        $artifactStream.Position = 0
        [ordered]@{
            file = $artifact.Name
            signed_sha256 = (Get-FileHash -InputStream $artifactStream -Algorithm SHA256).Hash
            signer_subject = $cert.Subject
            signer_certificate_sha256 = $leaf
            timestamp_certificate_sha256 = (Get-CertificateDigest $timestamp)
        } | ConvertTo-Json -Compress
    } finally {
        if ($timestamp) { $timestamp.Dispose() }
        $cert.Dispose()
    }
} finally {
    $artifactStream.Dispose()
}
