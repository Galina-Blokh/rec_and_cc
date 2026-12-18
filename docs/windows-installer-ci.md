# Windows installer acceptance in CI

Packaging, dependency, autostart and Windows helper changes trigger this job. Use manual dispatch for other changes.
The Windows Server 2025 runner builds unsigned installers for the PR base and proposed merge. A fresh standard user launches both native trays and CLIs with only System32 on PATH.
The guest checks busy refusal, repair after login opt-out, upgrade, rollback and removal with a damaged interpreter. A silent session under a Unicode path exercises the pending-session scan and survives uninstall alongside settings, model caches, voices and the adjacent CUDA directory.

The evidence artifact records the runner, tools, both Git revisions, installer sizes and hashes, CycloneDX inventories and guest checks. It identifies which revision and digest supplied each build's notices, including when the previous version uses the proposed script.

For local builds, run `scripts/windows/stage_upstream_notices.ps1 -Runtime <versioned-directory>` before creating the inventory. It verifies the wheel version and notice digest for CTranslate2, FlatBuffers, sherpa-onnx-core and tokenizers. Review bundled native libraries such as FFmpeg and libsndfile before distribution.
Physical audio, Windows 11 client sign-in, production signing and Smart App Control have separate checks.

The [Windows 11 client test](EVALUATION.md#windows-11-clean-install) ran separately from CI.
It kept the new account's process PATH and checked for Python and uv both before and after
installation. This adds one assertion to the 49 in the Windows Server test.
