# Windows release signature verification

Windows releases need an owner-approved Authenticode identity. The verification command
below checks a signed release file and prints a JSON receipt. RecAndCC never invokes it.
Public signing and clean-system acceptance are tracked in [#207](https://github.com/Galina-Blokh/rec_and_cc/issues/207).

Use a clean release workspace and a fresh 64-bit PowerShell session. Keep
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

Microsoft Artifact Signing uses managed hardware and short-lived certificates. A hardware
token keeps the private key in the owner's possession and needs an attended signing host.
The owner chooses the provider, confirms eligibility and pricing, and approves the vendor
binary policy before a public release. Limit signing to protected release tags and a
reviewer-approved environment. PR jobs have no signing permission. Rotate identity records
through a reviewed change. If trust is lost, disable signing access, revoke the certificate
with the provider, withdraw the affected release and publish the last verified compatible build.
[Microsoft Artifact Signing](https://learn.microsoft.com/en-us/azure/artifact-signing/overview)
and [SignTool verification](https://learn.microsoft.com/en-us/windows/win32/seccrypto/signtool).
