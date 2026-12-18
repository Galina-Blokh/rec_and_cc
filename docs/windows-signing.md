# Windows release signature verification

Windows releases need an owner-approved Authenticode identity. The verification command
below checks a signed release file and prints a JSON receipt. RecAndCC never invokes it.
The [public signing proposal](https://github.com/Galina-Blokh/rec_and_cc/issues/207) closed
without a signed release. These instructions apply to a future signed build.

## Building a release candidate

Use a protected tag and a clean, reviewer-approved Windows signing host. Keep the
[unsigned test build](windows-installer.md) and PR jobs separate. They have no access to
the signing tool or its credentials. See the
[packaging decision](adr/0011-stack-and-packaging-after-v0-1.md) and the
[Windows acceptance checklist](https://github.com/Galina-Blokh/rec_and_cc/issues/5).

1. Match the checkout to the approved tag. Record the commit and the
   [unsigned inventory](windows-payload-inventory.md). Check each dependency against
   the approved vendor policy. Stop on any unclassified or changed binary.
2. Sign both owned launchers and any individually approved unsigned dependencies
   in a separate stage. Preserve vendor signatures. Verify all staged binaries as
   described below and reconcile a fresh inventory with the receipts.
3. From 64-bit PowerShell 7 (`pwsh`), compile with the pinned Inno Setup 7.1.1 compiler and the approved host's signing
   wrapper. Use a new empty output directory. Supply the absolute path of the pinned
   wrapper executable from trusted host configuration outside the checkout.
   Set `$sdkRoot`, `$approvedSubject` and `$approvedCertificateSha256` as described
   [below](#verifying-each-file). Use the identity approved for the final installer.

```powershell
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7 -or ![Environment]::Is64BitProcess) {
    throw 'Use 64-bit PowerShell 7'
}
foreach ($dir in @($stage, $output)) {
    if (!$dir -or ![IO.Path]::IsPathFullyQualified($dir) -or
        !(Test-Path -LiteralPath $dir -PathType Container)) { throw 'Invalid release directory' }
}
if (Get-ChildItem -LiteralPath $output -Force) { throw 'Expected an empty output directory' }
foreach ($tool in @($wrapper, $iscc)) {
    if (!$tool -or $tool -match '[$"]' -or ![IO.Path]::IsPathFullyQualified($tool) -or
        !(Test-Path -LiteralPath $tool -PathType Leaf)) { throw 'Invalid release tool path' }
}
$signer = '--signtool=RecAndCCRelease=$q' + $wrapper + '$q $f'
& $iscc --no-ide-signtools $signer /DRCCRelease=1 "/O$output" `
    "/DStage=$stage" "/DRevision=$commit" "/DProductVersion=$version" scripts/windows/recandcc.iss
if ($LASTEXITCODE) { throw 'Release compilation failed' }
$setup = @(Get-ChildItem -LiteralPath $output -File -Filter '*.exe')
if ($setup.Count -ne 1 -or $setup[0].Name -cne "RecAndCC-$version-x64-CANDIDATE.exe") {
    throw 'Unexpected release output'
}
$receipt = ./scripts/windows/verify_signature.ps1 -File $setup[0].FullName `
    -SignTool "$sdkRoot/bin/10.0.28000.0/x64/signtool.exe" `
    -ExpectedSubject $approvedSubject -ExpectedCertificateSha256 $approvedCertificateSha256 |
    ConvertFrom-Json
if (!$receipt -or $receipt.signed_sha256 -cne (Get-FileHash -LiteralPath $setup[0].FullName).Hash) {
    throw 'Missing or mismatched installer receipt'
}
```

Test the guard with a relative wrapper path in a disposable shell. It must stop with
`Invalid release tool path` before invoking the compiler.

The [compiler](https://jrsoftware.org/inno-setup/documentation/topic_setup_signtool.htm)
calls the named wrapper for the generated uninstaller and Setup. The wrapper must
restrict requests to this approved build, record the input SHA-256 before each call,
request SHA-256 signing and an RFC 3161 SHA-256 timestamp, verify the resulting file
and retain its JSON receipt alongside the input digest. Return a failure on any error.
Use short-lived credentials limited to the approved signing profile or an attended
hardware token. Keep credentials out of compiler arguments and logs.

The recipe uses `signcheck` on the launchers. The pre-build inventory review and
receipt checks enforce vendor policy. Inno copies the runtime tree without checking
or changing individual dependency signatures.
The compiler can invoke the uninstaller signer before checking the launchers. Finish the
staging review before invoking it. A successful signer exit code alone cannot establish
that Setup was signed. Verify the final file independently. Reject signing overrides
such as `--no-signing` and `--no-signcheck` on the release host. Keep the
`CANDIDATE` output private until its signed hash matches the final receipt and the
clean-client checks pass. Only then publish the signed installer and its SHA-256.

## Verifying each file

Use a clean release workspace and a fresh 64-bit PowerShell 7 (`pwsh`) session. Keep
`scripts/windows/EmbeddedSignature.cs` beside `verify_signature.ps1` in the same
trusted checkout. PowerShell compiles the helper with `Add-Type` during verification.
Obtain Microsoft's x64 SignTool from the
[Windows SDK BuildTools 10.0.28000.3231 package](https://www.nuget.org/packages/Microsoft.Windows.SDK.BuildTools/10.0.28000.3231).
Verify the entire downloaded NuGet archive before extracting it into an empty directory.
Its SHA-256 is `8a4264ae5b6294fbe74718f954fe276a5ee88c0df2b2483a6e5f53ce2be963d0`.
Keep the extracted SDK tree together so Windows can load its side-by-side manifests.

```powershell
./scripts/windows/verify_signature.ps1 -File $releaseFile `
    -SignTool "$sdkRoot/bin/10.0.28000.0/x64/signtool.exe" `
    -ExpectedSubject $approvedSubject -ExpectedCertificateSha256 $approvedCertificateSha256
```

Supply the expected subject and SHA-256 of the signing certificate's DER bytes from the
separately approved release identity record. A short-lived managed certificate needs a new
authenticated record when it rotates. Reading the expected values from the artifact being
checked would allow any trusted publisher to pass.

The command checks all embedded signatures under the Windows Authenticode trust policy,
rejects warnings and missing timestamps, then matches the primary signer against that record.
For files that also appear in a signed catalog, [PowerShell's signature lookup](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/get-authenticodesignature#description)
prefers the catalog. The verifier calls [WinVerifyTrust](https://learn.microsoft.com/en-us/windows/win32/api/wintrust/nf-wintrust-winverifytrust)
on the locked file and selects embedded signature index 0. It requests chain revocation
checks (`WTD_REVOKE_WHOLECHAIN` and `WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT`) and
reads both the signer and timestamp certificates from that verification. Windows can
leave the verified index unset. In every case the verifier checks the signature bytes
from WinTrust against the single top-level signer in the file's embedded PKCS #7 message.
A catalog signature alone cannot supply either certificate. Multiple timestamp countersigners
on the primary signature are ambiguous and fail verification.

It holds the file open against replacement while verifying it and computing the signed digest.
Use this on every inventoried PE file, including owned launchers, vendor binaries with their
expected vendor identities, the generated Inno uninstaller and the final installer. Trusted
timestamp verification can require access to certificate infrastructure on the release machine.
The signing operation must request RFC 3161 with SHA-256. The receipt identifies the timestamp
certificate and does not distinguish RFC 3161 from a legacy countersignature by itself.

Before signing, record each input's SHA-256 in the approved unsigned build inventory.
Preserve existing vendor signatures. Each unsigned vendor file needs an explicit publisher
decision and license review. Sign owned inner binaries before building the installer, sign
the Inno uninstaller during compilation, then sign the installer. Save before/after digests
with the tag, signing approval and timestamp information. Publish the signed installer digest.
Check a disposable modified copy fails. Verify both the installed files and installer on a
fresh Windows system, with SmartScreen and Smart App Control On assessed separately.

## Choosing the publisher

The publisher is the name Windows will show to people installing the app. Verify that
the owner wants that name public before enrolling. Check current prices and eligibility
before purchasing. The following comparison is for planning only.

| Option | Eligibility and operation | Budget basis |
|---|---|---|
| Microsoft Artifact Signing | [Public Trust eligibility](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart) depends on the organization's country. Individuals must be in the US or Canada. Managed hardware and short-lived certificates support an automated signing host. | [Azure pricing](https://azure.microsoft.com/en-us/pricing/details/artifact-signing/) includes 5,000 signatures per month on Basic. Compare the regional monthly quote and overage rate with the number of files signed per release. |
| Hardware token | The issuer validates the individual or organization. The owner keeps the token and attends signing on a dedicated host. | [SSL.com](https://www.ssl.com/products/software-integrity/signing-service/) lists a one-year individual or organization certificate at USD 129 plus a USD 249 token. Confirm validation, shipping and renewal charges with the issuer. |

The owner chooses the provider, confirms eligibility and pricing, and approves the vendor
binary policy before a public release. Limit signing to protected release tags and a
reviewer-approved environment. PR jobs have no signing permission. Rotate identity records
through a reviewed change. If trust is lost, disable signing access, revoke the certificate
with the provider, withdraw the affected release and publish the last verified compatible build.
[Microsoft Artifact Signing](https://learn.microsoft.com/en-us/azure/artifact-signing/overview)
and [SignTool verification](https://learn.microsoft.com/en-us/windows/win32/seccrypto/signtool).
