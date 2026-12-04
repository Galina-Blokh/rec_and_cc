# Inventory a Windows build

Point the build tool at a clean staging folder with the GUI and console launchers,
the version pointer and its single versioned runtime. It reads wheel metadata and
hashes every staged EXE, DLL, PYD and discovered license or notice. Run it before
signing and repeat on the signed files for the release record. Use PowerShell 7
for UTF-8 output without a byte-order mark. The [runtime builder](adr/0015-windows-runtime.md)
writes `build-inputs.json` with the Git revision, Python version and wheel versions.
Put that runtime in `v-<40-digit-commit>`, copy its directory name to `current.txt`,
and keep both [native launchers](windows-launchers.md) beside it.

~~~powershell
uv run python scripts/windows/payload_sbom.py $stage | Set-Content -Encoding utf8 $bomPath
if ($LASTEXITCODE) { throw 'Windows inventory failed' }
~~~

The CycloneDX 1.6 JSON uses relative paths and records wheel membership for bundled
binaries. Compare the resulting paths and digests with release signature receipts.
A notice-review entry identifies a wheel with no notice file among its installed
RECORD entries. Inspect its upstream source, the component's redistribution terms
and any bundled third-party libraries before publication. Review Python, Tcl/Tk and
the Visual C++ redistributables separately from wheel metadata.
[CycloneDX 1.6 JSON reference](https://cyclonedx.org/docs/1.6/json/).
