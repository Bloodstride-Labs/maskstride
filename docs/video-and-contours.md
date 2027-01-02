# Camera, video and contours

The examples below target the current source checkout. Some options are newer than the 0.3.0 wheel. [Install the wheel](../README.md#install) or build the tagged source with Python 3.12 and Blood 0.0.25.

## Run a video through the library

```sh
python process_video.py --pattern --limit 120 --output outlines.mp4
python process_video.py --input outlines.mp4 --mode mask --codec FFV1 --output masks.mkv
python process_video.py --list-cameras
python process_video.py --camera 0 --limit 150 --output capture.mp4
```

The first two commands require no camera. The last one opens a physical or virtual video device and writes a local recording. Choose an available index and a fresh output path. Camera sessions require a frame limit in the CLI. Stop with Ctrl+C. The writer flushes buffered packets on context exit. Use `python -m maskstride.process_video` in place of `python process_video.py` after installing the candidate wheel.

Modes are `gray` (luminance), `mask` (Otsu and 3 × 3 opening) and `outline` (the same processing followed by external contour tracing and drawing). The default outline area cutoff is 16 square pixels. Use `--min-area` to adjust. Otsu picks a cutoff for each frame. For the same cutoff on every frame, pass `--threshold` with a value from 0 to 255: pixels above it are foreground. `gray` makes no mask and does not use the value. For persistent IDs, use --tracks with a fresh JSONL path in mask or outline mode. See [video tracking](../README.md#track-components-through-video).

## Read, transform and write

```python
import maskstride as ms

with ms.VideoCapture("input.mp4") as source:
    width = int(source.get(ms.CAP_PROP_FRAME_WIDTH))
    height = int(source.get(ms.CAP_PROP_FRAME_HEIGHT))
    fps = source.get(ms.CAP_PROP_FPS) or 30
    with ms.VideoWriter("result.mkv", "FFV1", fps, (width, height)) as writer:
        for frame in source:
            gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
            _, mask = ms.threshold(gray, 0, 255, ms.THRESH_OTSU)
            curves, hierarchy = ms.findContours(mask, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
            ms.drawContours(frame, curves, -1, (0, 80, 255))
            writer.write(frame)
```

Use `ms.VideoCapture.test_pattern(size=(320, 240), fps=25, frames=30)` for a finite generated feed. The Python adapter uses [PyAV](https://pyav.org/docs/stable/api/_globals.html) for FFmpeg capture, decoding and encoding. The image operations and tracing run in Blood. OpenCV is only a test and benchmark dependency.

- **Devices.** `ms.listCameras()` enumerates inputs. `ms.VideoCapture(0)` or `ms.VideoCapture.camera(0, size=(640, 480), fps=30)` explicitly opens a device. Windows also accepts a DirectShow friendly name via `.camera("Name")`. Use PyAV 19.1+ for Windows enumeration. Linux uses V4L2, macOS uses AVFoundation. Device support, formats, rates, drivers and permissions depend on the host and its [FFmpeg build](https://ffmpeg.org/ffmpeg-devices.html). Enumeration does not establish that the camera can deliver frames.
- **Reading.** Only local file paths and explicit camera inputs are accepted. Frames are H × W × 3 uint8 BGR arrays. `read()` returns `(True, frame)` or `(False, None)`. Inspect `last_error` to distinguish a decoding error from EOF. The iterator raises on decoding errors. Separate `grab()` and `retrieve()` calls are supported. `release()` is idempotent. Use a context manager for deterministic cleanup.
- **Position.** Width, height, FPS, frame count, current frame number and time in milliseconds are available via `get()`. Unknown values return zero. Frame counts inferred from duration may be approximate. `set(ms.CAP_PROP_POS_FRAMES, n)` positions a local file by decoding forward, reopening for a backward move. This is linear in the distance replayed. A live source cannot seek.
- **Writing.** Output is constant-rate video without audio. Provide `--fps` if the rate is unknown. Use FFV1 with Matroska for pixel-exact masks. MJPG with AVI, mp4v with MP4 and avc1/H264 with MP4 are lossy and require even dimensions here. Encoder availability varies. Fresh paths are required unless the Python caller explicitly passes `overwrite=True`. Device reads may block while waiting for the next frame.
- **Browser preview.** Select a local compatible video or explicitly start the camera. Preview frames have a maximum side of 640 pixels at up to 12 samples per second. Browser camera access requires HTTPS or localhost. Stop closes tracks and revokes object URLs. Hiding the tab ends camera capture. The contour overlay leaves the downloadable binary mask unchanged. There is no video upload, audio capture or browser recording.

## Contour semantics

`findContours(mask, mode, method, offset=(dx, dy))` expects a single-channel uint8 image. Every nonzero pixel is foreground. It leaves the input intact. The return value is a tuple of int32 contours in (N, 1, 2) layout and a (1, count, 4) hierarchy. An empty image foreground returns `((), None)`. Indexes are next sibling, previous sibling, first child and parent, with −1 for absent links.

| Operation | Supported behavior |
| --- | --- |
| Retrieval | `RETR_EXTERNAL` selects outermost shapes. `RETR_LIST` flattens all curves. `RETR_CCOMP` gives a two-level hierarchy. `RETR_TREE` preserves nesting. |
| Approximation | `CHAIN_APPROX_NONE` emits the boundary walk. `CHAIN_APPROX_SIMPLE` removes intermediate horizontal, vertical and diagonal points. |
| Geometry | `contourArea(curve, oriented=False)` measures polygon area through pixel centers. Use `countNonZero` for actual pixel counts. `arcLength(curve, closed)` uses Euclidean distances. `boundingRect` accepts int32 contours or a uint8 mask. |
| Drawing | `drawContours(image, curves, index, color, thickness=1)` draws 8-connected, one-pixel outlines in place. Use a negative index for all. Input points must lie inside the image. Filled polygons, clipping and antialiasing are outside this API. |

The tracer follows directed boundary edges, preferring diagonal foreground at a four-edge junction. A scan tracks containment at vertical crossings. Iterative preorder traversal avoids recursion on nested islands. The native implementation uses two 32-bit edge marks per input pixel plus storage proportional to the traced outline. Input size is capped at 268,435,455 pixels in the native adapter and 4,194,304 in the WebAssembly adapter. Extremely fragmented images can require substantial memory. The supported subset follows the [OpenCV hierarchy convention](https://docs.opencv.org/4.x/d9/d8b/tutorial_py_contours_hierarchy.html).

### Drawing contours from a crop onto the full image

NumPy slices are indexed as `[row_start:row_stop, col_start:col_stop]`, while `offset=(dx, dy)` uses `(x, y)` column-then-row order. Pass the crop origin `(x, y)` so returned contours map directly back to full-image coordinates:

```python
import numpy as np
import maskstride as ms

mask = np.zeros((12, 16), dtype=np.uint8)
mask[4:7, 6:10] = 255

# Crop starts at x = 4 (col), y = 3 (row)
crop = mask[3:9, 4:12]
curves, _ = ms.findContours(crop, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE, offset=(4, 3))

rect = ms.boundingRect(curves[0])  # (6, 4, 4, 3) in full-image coordinates
canvas = np.zeros((12, 16, 3), dtype=np.uint8)
ms.drawContours(canvas, curves, -1, (0, 255, 0), thickness=1)
assert rect == (6, 4, 4, 3)
assert tuple(canvas[4, 6]) == (0, 255, 0)
```

The contour already contains the full-image coordinates. Adding the crop origin again would shift the outline four columns right and three rows down.

## End of input and publication

A failed read can mean clean exhaustion or a decoding error. Check the capture state before reading and inspect last_error immediately after a failed read. Iteration raises OSError on a reported decode failure. A codec that silently ends a truncated stream cannot be distinguished from clean EOF without an external expected count.

~~~python
from pathlib import Path
from tempfile import TemporaryDirectory
import maskstride as ms

with ms.VideoCapture.test_pattern((64, 48), 12, 4) as capture:
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            if capture.last_error:
                raise OSError(capture.last_error)
            break
        count += 1
    assert count == 4

with TemporaryDirectory() as folder:
    missing = ms.VideoCapture(Path(folder) / "missing.mkv")
    assert not missing.isOpened() and missing.last_error
    print(missing.last_error)
~~~

process_video.process requires fresh output names on filesystems with hard-link support. It stages each file in its destination directory. The video name appears only after successful encoding and publication of any requested sidecar. If the video path is taken during encoding, the competing file is left intact and the new sidecar is rolled back. This is not a crash-atomic two-file transaction. After a hard kill, inspect orphaned staging directories or a sidecar without its video. A requested frame limit is a successful stop.

### Verify a recording before publishing

Run both commands in a scratch directory using fresh output names. The first creates a four-frame FFV1 recording from a generated pattern without opening a camera. Its JSON result includes `"frames": 4` and `"verified": true`.

~~~sh
python process_video.py --pattern --limit 4 --codec FFV1 --output demo.mkv --expected-frames 4 --verify-output
~~~

- `--expected-frames` checks the processed segment count (including any `--limit`). It catches a short or truncated input—such as silent early EOF—before either staged output is published. It does not catch dropped frames replaced by duplicates.
- `--verify-output` re-decodes the staged file after the encoder closes to check frame dimensions, frame count, and playback rate (0.1 percent relative tolerance). It catches encoding or output-stream mismatches at the cost of a second sequential decode.

The second command processes four frames while expecting three. Set the expected count below the limit here. A count above the limit fails argument validation before processing starts.

~~~sh
python process_video.py --pattern --limit 4 --codec FFV1 --output demo-fail.mkv --expected-frames 3 --verify-output
~~~

This command exits with an error containing `Expected 3 frames, decoded 4`. The staged video is discarded and `demo-fail.mkv` remains absent. The successful recording is still available. Check both outcomes before removing it.

~~~sh
python -c "from pathlib import Path; assert not Path('demo-fail.mkv').exists(); Path('demo.mkv').unlink()"
~~~

## Raster area and polygon area

The number of foreground samples differs from the area inside their centerline contour. For a filled square with ten samples per side, the centers span nine units along each edge. A vertical line has ten samples but zero enclosed area.

~~~python
import numpy as np
import maskstride as ms

mask = np.zeros((16, 16), np.uint8)
mask[2:12, 2:12] = 255
curves, _ = ms.findContours(mask)
assert ms.countNonZero(mask) == 100
assert tuple(ms.boundingRect(mask)) == (2, 2, 10, 10)
assert ms.contourArea(curves[0]) == 81
assert ms.arcLength(curves[0], True) == 36

mask[:, 3:] = 0
line, _ = ms.findContours(mask)
assert ms.countNonZero(mask) == 10
assert ms.contourArea(line[0]) == 0
~~~

## Count directed crossings

Generate a deterministic, camera-free moving-square clip in a temporary directory (following `test_crossing_tracks` in `test_media.py` rather than `--pattern`), then run `process_video.py` with `--tracks` and `--line 160 0 160 359`:

~~~sh
TMP_DIR="$(mktemp -d)"
python - <<'EOF'
import os
import numpy as np
import maskstride as ms

tmp_dir = os.environ["TMP_DIR"]
source = os.path.join(tmp_dir, "moving_square.mkv")
with ms.VideoWriter(source, "FFV1", 30, (320, 360)) as writer:
    for i in range(60):
        frame = np.zeros((360, 320, 3), dtype=np.uint8)
        x = 20 + i * 4 if i < 30 else 260 - (i - 30) * 4
        frame[160:200, x:x + 40] = 255
        writer.write(frame)
EOF

python process_video.py --input "$TMP_DIR/moving_square.mkv" --limit 60 --fps 30 --mode mask --codec FFV1 \
  --tracks "$TMP_DIR/crossings.jsonl" --output "$TMP_DIR/crossings.mkv" \
  --line 160 0 160 359 --verify-output
~~~

When `--roi X Y WIDTH HEIGHT` is active, frames are cropped before processing and all ROI, track, and `--line` coordinates are **crop-local** (origin `(0, 0)` is the top-left corner of the crop).

For `--line 160 0 160 359`, the crossing sign convention is:
- `negative`: left-to-right across the line
- `positive`: right-to-left across the line

JSONL crossing rows written by the tracker use `id` for the track and nest `direction` and `previous_frame` under `crossing` (for example, `{"id": 1, "frame": ..., "crossing": {"direction": "negative", "previous_frame": ...}}`). Verify the actual `crossings` summary from your local or CI run rather than assuming counts without execution.

Remove the temporary directory when finished:

~~~sh
rm -rf "$TMP_DIR"
~~~

## Measure time inside a zone

~~~sh
python process_video.py --pattern --limit 60 --fps 30 --mode mask --codec FFV1 --tracks zone.jsonl --output zone.mkv --dwell-polygon 0 0 320 0 320 359 0 359 --verify-output
~~~

Pass 3–256 distinct integer vertices in perimeter order. The last edge closes automatically. Self-intersections, repeated vertices and backtracking edges are rejected. Coordinates use the cropped image when an ROI is active. In Python pass a list of (x, y) pairs as dwell_polygon, plus tracks and fps.

The centroid counts on the boundary. Each observed frame inside adds 1/fps seconds. No time is inferred for missed frames. An exit reports the final cumulative dwell and releases that ID. Read the exit event to get the total for one track. The summary adds track-seconds across all objects, so simultaneous visits can exceed the video duration. This uses the supplied constant playback rate and does not estimate wall time for variable-rate recordings. Omit the polygon to keep the original event schema.
