# Windows installer acceptance in CI

On pull requests the Windows Server 2025 runner builds two unsigned installers from the base commit and GitHub's proposed merge commit.
A fresh standard user launches the installed CLI and native tray in Off mode with only System32 on PATH.
The test checks busy refusal, repair after a login opt-out, upgrade, rollback and removal with a damaged interpreter.
A one-second silent session under a Unicode path verifies that the new runtime's pending-session scan, used at tray startup, finds work saved by the previous version.
Removal checks cover the owned and foreign login entries, configuration, recordings, voice profiles, model caches and the adjacent CUDA directory.

The evidence artifact contains both CycloneDX inventories, installer sizes and hashes, the guest's results, the runner image and tool versions.
It records the tested Git revisions and the revision and digest of the script used to stage each build's notices.
When the previous revision predates that script, the build supplies the proposed version's script and records its revision.

For local packaging, run `scripts/windows/stage_upstream_notices.ps1 -Runtime <versioned-directory>` before inventorying the runtime.
It fetches license texts for CTranslate2, FlatBuffers, sherpa-onnx-core and tokenizers at pinned revisions, checking the package version and file digest.
Review bundled native libraries such as FFmpeg and libsndfile alongside the wheel's own notice before distribution.

The runner and its temporary profile are discarded. Physical audio, Windows 11 client sign-in, production signing and Smart App Control have separate checks.
