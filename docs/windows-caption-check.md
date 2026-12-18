# Checking Windows caption layout

On Windows with Tk installed, run this optional check from the repository root in
a fresh PowerShell session.

```powershell
$env:RECANDCC_TEST_CAPTION_LAYOUT = '1'
uv run --locked pytest -m slow tests/test_windows_caption_layout.py --no-cov
```

The test sends mixed Hebrew and English fixtures through `TkCaptions` on a separate
desktop that receives no user input. It renders short and repeated phrases at widths
of 760 and 380 pixels. It reads only its own text widget into memory, saves no images
and opens no audio devices.

The test hides each foreground colour in turn while keeping the text and fonts
fixed. Changed pixels identify the speaker label and body independently, including
the edges of anti-aliased letters. It checks for a positive gap on the first display
line, the label on the expected side and wrapping in the longer cases.

Each `cases` entry in the pytest properties gives the width, Hebrew-first flag,
repetition count, displayed line count, gap in pixels and number of first-line body
pixels that the older blue colour test classified as label pixels. The last count is
diagnostic. In the [Windows checks](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7845193227)
on Tk 8.6.12, all eight cases passed. The gap was 8 pixels with Hebrew first and
23 pixels with English first. The long cases wrapped to three lines at 760 pixels
and six at 380. The check rejected both deliberately misplaced labels as expected.
