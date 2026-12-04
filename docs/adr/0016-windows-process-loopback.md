# 0016. Capture an identified application process tree on Windows

- Status: Accepted
- Date: 2026-12-04

## Context

Endpoint loopback captures unrelated output. Windows application loopback targets a PID and its descendants across render endpoints.

## Decision

Keep `detection.system_audio_scope = "all"` as the default. On Windows 11 build
22000 and later, `"app"` requests process-tree loopback through the existing
system source factory. The sample lists build 20348 and the API documentation gives a different minimum. Manual and room recordings start system-wide.

Check both the observed executable and its creation time. A silent process must
belong to a unique matching tree. An unverified WebView/Teams owner, multiple
candidate roots or an activation failure requires an explicit scope fallback.
Bind the process object across activation to prevent PID reuse. After its exit,
preserve silence until a unique active replacement with the same path appears.

Request shared 16 kHz mono PCM and retry at 44.1 kHz stereo only for an unsupported
format. The MTA capture worker releases the native buffer before enqueueing its copy.
A separate worker resamples, maps QPC timestamps to the recorder clock and fills silence.
An MTA worker checks additional targets with a one-second wait. An early conversion failure declines scope confirmation. A later failure ends the Others stream.
Diagnostics count restarts, interruptions, timestamp errors and conversion failures.

## Alternatives and consequences

PyAudioWPatch selects endpoints. A native helper would require building, distributing and signing another binary per architecture.
The COM adapter uses installed Windows libraries and requires no additional downloads.

Application scope includes the whole process tree, including browser tabs and
other executables it launches. A second call app can require a visible, recorded switch to system-wide output.
Consented meetings, packaged attribution and physical output changes still need verification. The [Windows hardware results](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7421808851) describe the controlled tests.

## Sources

- [Microsoft application loopback sample](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/)
- Microsoft API contracts for [activation](https://learn.microsoft.com/en-us/windows/win32/api/mmdeviceapi/nf-mmdeviceapi-activateaudiointerfaceasync) and [packet reads](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudiocaptureclient-getbuffer)
- [Original per-app selection](0012-per-app-system-audio-tap.md), [Windows capture tracking](https://github.com/Galina-Blokh/rec_and_cc/issues/209), [packaging](https://github.com/Galina-Blokh/rec_and_cc/issues/210)
