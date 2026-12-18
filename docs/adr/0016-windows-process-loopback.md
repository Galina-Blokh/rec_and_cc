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
[Windows hardware results](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7421808851)
cover controlled sources. [Built-in audio checks](../EVALUATION.md#built-in-speakers-and-microphone)
use one output and two native players. Packaged client attribution used simulated sessions.

## Timing evidence

On December 18, 2026, an offline Windows 11 guest tested `bbf2da4af6df` with two
virtual outputs. All four measured intervals had 201 overlapping 160-frame packets
and zero change in device position across all 200 adjacent pairs. Treating every
repeated position as a gap can turn timestamp jitter into inserted silence or
trimmed audio. The [converter](../ARCHITECTURE.md) uses a bounded timestamp check
when the device counter stays fixed.

The guest also failed the separate audio quality check. Minimum target and control
band shares were 30.8458% and 39.8700% on the shared output, then 99.8924% and
100.0000% after the target moved. All 128,000 incoming samples matched the output
of the converter exactly. The timestamp change addresses a synthetic jitter case.
The poor signal already present in the guest input remains unexplained.

## Sources

- [Microsoft application loopback sample](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/)
- Microsoft API contracts for [activation](https://learn.microsoft.com/en-us/windows/win32/api/mmdeviceapi/nf-mmdeviceapi-activateaudiointerfaceasync) and [packet reads](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudiocaptureclient-getbuffer)
- [Original per-app selection](0012-per-app-system-audio-tap.md), [Windows capture tracking](https://github.com/Galina-Blokh/rec_and_cc/issues/209), [packaging](https://github.com/Galina-Blokh/rec_and_cc/issues/210)
