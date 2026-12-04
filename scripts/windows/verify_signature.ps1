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
    $signature = Get-AuthenticodeSignature -LiteralPath $artifact.FullName
    if ($signature.Status -ne 'Valid' -or $signature.SignatureType -ne 'Authenticode') {
        throw 'The file requires a valid embedded Authenticode signature.'
    }
    if (-not $signature.TimeStamperCertificate) {
        throw 'The Authenticode timestamp certificate is missing.'
    }
    $cert = $signature.SignerCertificate
    $leaf = Get-CertificateDigest $cert
    if ($cert.Subject -cne $ExpectedSubject -or $leaf -ne $ExpectedCertificateSha256) {
        throw 'The primary signer does not match the approved release identity.'
    }
    [ordered]@{
        file = $artifact.Name
        signed_sha256 = (Get-FileHash -InputStream $artifactStream -Algorithm SHA256).Hash
        signer_subject = $cert.Subject
        signer_certificate_sha256 = $leaf
        timestamp_certificate_sha256 = (Get-CertificateDigest $signature.TimeStamperCertificate)
    } | ConvertTo-Json -Compress
} finally {
    $artifactStream.Dispose()
}
