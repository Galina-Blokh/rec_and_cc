# Standalone Windows launchers

The proposed per-user layout places two stable executables next to `current.txt`, which
contains `v-` followed by the 40 lowercase hexadecimal digits of the release's Git commit.
That sibling directory contains the portable x64 interpreter and RecAndCC's installed wheel.

Use **RecAndCC.exe** for the tray or a login entry. Opening it starts the tray.
Use **rcc.exe** in a terminal or script to run the same commands, with normal redirection and
exit codes. The install directory can contain spaces and Unicode. For example, on PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\RecAndCC\App\rcc.exe" --help
```

Both launchers start the bundled interpreter in isolated mode, preserve the original argument
quoting, and use the install's Tcl/Tk configuration. The console interpreter uses UTF-8 for
redirected output. Windows PowerShell 5.1 callers reading that output can set
`[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)`. User-installed CUDA libraries
remain discoverable through the normal Windows DLL search.

On the build machine, supply the official [Microsoft.Net.Compilers.Toolset 4.14.0 NuGet
archive](https://www.nuget.org/packages/Microsoft.Net.Compilers.Toolset/4.14.0) to
`scripts/windows/build_launchers.ps1 -CompilerPackage <archive> -Output <new-directory>`.
The build checks the SHA-256 of the entire archive and invokes its compiler in deterministic
mode. The installed launchers use the Windows 11 .NET Framework. The Roslyn package is a
build input and stays outside the runtime distribution.

During setup, the per-user `Global\RecAndCC.<SID>.Setup` mutex prevents new launchers from
starting an interpreter. While a child runs, its launcher holds the corresponding `Runtime`
mutex for setup to check. The separate install/upgrade and release-signature acceptance
checks are tracked in [#210](https://github.com/Galina-Blokh/rec_and_cc/issues/210).
