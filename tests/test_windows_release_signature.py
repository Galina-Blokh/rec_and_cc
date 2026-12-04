"""Exercise release verification offline with a disposable signer and SDK test double.

Stories: none.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
VERIFIER = Path(__file__).resolve().parents[1] / "scripts/windows/verify_signature.ps1"


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("valid", None),
        ("invalid-tool", "Unexpected Windows SDK"),
        ("warning", "SignTool rejected"),
        ("tampered", "SignTool rejected"),
        ("no-timestamp", "timestamp certificate is missing"),
        ("foreign-signer", "approved release identity"),
        ("foreign-certificate", "approved release identity"),
        ("catalog", "embedded Authenticode"),
    ],
)
def test_signature_receipt(tmp_path, scenario, expected):
    # No certificate is installed in a store. The SDK double checks the actual arguments.
    powershell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    artifact = tmp_path / "release with spaces.exe"
    artifact.write_bytes(b"unsigned test fixture")
    sdk = tmp_path / "sdk.cmd"
    sdk.write_text(
        '@echo off\nif not "%1 %2 %3 %4 %5"=="verify /pa /all /tw /v" exit /b 19\n'
        'if not "%~f6"=="%RCC_TEST_ARTIFACT%" exit /b 20\nexit /b %RCC_TEST_SDK_EXIT%\n'
    )
    wrapper = tmp_path / "verify-case.ps1"
    wrapper.write_text(
        r"""
$ErrorActionPreference = 'Stop'
$rsa = [Security.Cryptography.RSA]::Create()
$request = [Security.Cryptography.X509Certificates.CertificateRequest]::new(
    'CN=Fixture', $rsa, 'SHA256', [Security.Cryptography.RSASignaturePadding]::Pkcs1)
$now = [DateTimeOffset]::Now
$cert = $request.CreateSelfSigned($now.AddMinutes(-1), $now.AddHours(1))
$hash = [Security.Cryptography.SHA256]::Create().ComputeHash($cert.RawData)
$pin = [BitConverter]::ToString($hash).Replace('-', '')
function Get-AuthenticodeSignature {
    param($LiteralPath)
    $type = if ($env:RCC_TEST_CASE -eq 'catalog') {'Catalog'} else {'Authenticode'}
    $ts = if ($env:RCC_TEST_CASE -ne 'no-timestamp') {$cert}
    [pscustomobject]@{
        Status='Valid'; SignatureType=$type; SignerCertificate=$cert; TimeStamperCertificate=$ts
    }
}
function Get-FileHash {
    param($InputStream, $Algorithm)
    if ($InputStream.Name -eq $env:RCC_TEST_SDK -and $env:RCC_TEST_CASE -ne 'invalid-tool') {
        return @{Hash='A96BF5C2AC6152A7A4BC01B02C85FB6F58A6372EF4D145C951AEB4F49E760430'}
    }
    Microsoft.PowerShell.Utility\Get-FileHash -InputStream $InputStream -Algorithm $Algorithm
}
$subject = if ($env:RCC_TEST_CASE -eq 'foreign-signer') {'CN=Wrong'} else {$cert.Subject}
if ($env:RCC_TEST_CASE -eq 'foreign-certificate') {$pin = '0' * 64}
& $env:RCC_TEST_VERIFIER -File $env:RCC_TEST_ARTIFACT -SignTool $env:RCC_TEST_SDK `
    -ExpectedSubject $subject -ExpectedCertificateSha256 $pin
""",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PSMODULEPATH": str(powershell.parent / "Modules"),
        "RCC_TEST_VERIFIER": str(VERIFIER),
        "RCC_TEST_ARTIFACT": str(artifact),
        "RCC_TEST_SDK": str(sdk),
        "RCC_TEST_CASE": scenario,
        "RCC_TEST_SDK_EXIT": {"warning": "2", "tampered": "1"}.get(scenario, "0"),
    }
    result = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "RemoteSigned",
            "-File",
            wrapper,
        ],
        env=env,
        capture_output=True,
        timeout=45,
    )
    if expected:
        assert result.returncode != 0
        assert expected in result.stderr.decode(errors="replace")
    else:
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        receipt = json.loads(result.stdout)
        assert receipt["file"] == artifact.name
        assert receipt["signer_subject"] == "CN=Fixture"
        assert receipt["signed_sha256"].lower() == hashlib.sha256(artifact.read_bytes()).hexdigest()
