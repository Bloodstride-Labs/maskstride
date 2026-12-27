<a href="https://maskstride.vercel.app/"><img src="docs/overlap.svg" width="100%" alt="Maskstride — open the live website"></a>

[![Check](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml/badge.svg)](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml) · [Image lab](https://maskstride.vercel.app/#vision) · [Mask overlap](https://maskstride.vercel.app/#demo) · [Downloads](https://github.com/Bloodstride-Labs/maskstride/releases/latest) · [Benchmarks](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md)

**Maskstride 0.3.0** is a computer vision library written in Blood. Open a camera or video, segment a frame, trace outlines and holes, and compare batches of masks with IoU or Dice. Try the [interactive lab](https://maskstride.vercel.app/#vision) with a local video. The browser processes the frames on your device.

## Install

Use a **64-bit x86-64-v3 CPU** with AVX2 and **CPython 3.11 or newer** for the native packages. We recommend Python 3.12+ for current camera enumeration support. The Linux build was tested on Ubuntu 24.04. For JavaScript, use a WebAssembly SIMD runtime such as Node.js 18+.

Install [Maskstride 0.3.0 from PyPI](https://pypi.org/project/maskstride/0.3.0/) on Windows x64 or Linux x64 with glibc 2.36+. Both wheels require an x86-64-v3 processor.

```sh
python -m pip install maskstride==0.3.0
```

For JavaScript, install [Maskstride on npm](https://www.npmjs.com/package/maskstride) with Node.js 18+ or a bundler targeting browsers with WebAssembly SIMD.

```sh
npm install maskstride@0.3.0
```

Use `npm install maskstride` to follow the latest release. Save this example as `example.mjs` and run `node example.mjs` to check an installation.

```js
import { load } from "maskstride";

const overlap = await load();
const a = Uint8Array.of(1, 1, 0, 0);
const b = Uint8Array.of(0, 1, 1, 0);
console.log(overlap(a, b));          // 0.3333333333333333
console.log(overlap(a, b, "dice"));  // 0.5
```

<details>
<summary>Install Python wheels directly from the GitHub release</summary>

```sh
# Windows x64

[![Star maskstride on GitHub](https://img.shields.io/github/stars/Bloodstride-Labs/maskstride?style=flat&label=Star%20on%20GitHub&color=ef4b37)](https://github.com/Bloodstride-Labs/maskstride)
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.3.0/maskstride-0.3.0-cp311-abi3-win_amd64.whl

# Linux x64
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.3.0/maskstride-0.3.0-cp311-abi3-linux_x86_64.whl
```

</details>

[JavaScript examples](wasm/README.md) · [Image API](docs/vision.md) · [Camera, video and contours](docs/video-and-contours.md)

## Process a video

Generate a four-second test clip with traced outlines. This example leaves the camera off. Use a new output path.

```sh
python -m maskstride.process_video --pattern --limit 120 --output outlines.mp4
```

```python
import maskstride as ms

with ms.VideoCapture("outlines.mp4") as video:
    for frame in video:
        gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
        _, mask = ms.threshold(gray, 0, 255, ms.THRESH_OTSU)
        curves, hierarchy = ms.findContours(mask, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
        print([ms.contourArea(c) for c in curves])
```

Use `python -m maskstride.process_video --list-cameras` to list available devices. Start capture explicitly with `--camera INDEX --limit 120 --output capture.mp4`. PyAV provides video codecs and device access. The Blood kernels handle segmentation, contour tracing and geometry. Video exports are silent.

## Process a photograph

```python
import maskstride as ms

bgr = ms.imread("photo.jpg")
if bgr is None:
    raise FileNotFoundError("photo.jpg")
gray = ms.cvtColor(bgr, ms.COLOR_BGR2GRAY)
cutoff, binary = ms.threshold(gray, 0, 255, ms.THRESH_BINARY | ms.THRESH_OTSU)
mask = ms.morphologyEx(binary, ms.MORPH_OPEN)
n, labels, stats, centers = ms.connectedComponentsWithStats(mask)
print(n - 1, "foreground regions", ms.measure(mask))
ms.imwrite("mask.png", mask)
```

[Supported operations and differences from OpenCV](docs/vision.md) · [Command-line example](segment.py) · [Release notes](CHANGELOG.md)

OpenCV is used only for reference tests. The native kernels process uint8 images. Pillow provides file decoding and encoding. From a clone, run `python segment.py photo.jpg mask.png` to create a binary mask and print a JSON report.

### Portable Windows folder

For **Windows x64 with x86-64-v3 support** (including AVX2), unpack the Windows release archive and open a terminal inside the extracted directory. Use 64-bit CPython 3.11+ and run `python -m pip install -r requirements.txt`, then `python -m unittest -v`. Keep the extracted module, buffer adapter and DLL together.

## Compare masks

```python
import numpy as np
import maskstride as ms

a = np.array([[1, 1], [0, 0]], dtype=np.uint8)
b = np.array([[0, 1], [1, 0]], dtype=np.uint8)
print(ms.pairwise(a, b))                 # [[0.33333333]]
print(ms.pairwise(a, b, metric="dice"))  # [[0.5]]
```

For a tracker, cache the previous frame and reuse the result.

```python
previous = ms.pack(np.stack([a, b]))
current = ms.pack(np.stack([b, a]))
scores = ms.pairwise(previous, current)
for start, rows in ms.blocks(previous, current, rows=1):
    print(start, rows)
```

- Use H × W or N × H × W bool or uint8 arrays. Nonzero means foreground. Threshold floating-point model outputs first. Strided arrays may require a copy.
- Matrices are float64. Each row corresponds to a left mask and each column to a right mask. Both masks empty gives zero. Spatial dimensions must match and be positive. Empty batches are supported.
- `pack` takes an immutable snapshot. Keep the original arrays unchanged during a call. `blocks` bounds output allocation by row count. Use `packed.areas` and `packed.nbytes` to inspect a batch.
- This CPU release handles uint8 images and binary masks. It leaves model inference, tracking assignments and COCO crowd rules to the caller.

## Performance

Maskstride 0.3.0 had lower median latency than the OpenCV workflows in 18 of 18 comparisons and lower p95 latency in 17 of 18. These measurements come from one Intel Core i5-13420H laptop running Windows. The narrowest median lead was 3.9% for binary thresholding, where OpenCV won at p95. Compare all workloads and both statistics in the [interactive benchmark explorer](https://maskstride.vercel.app/#bench).

| Workload | Maskstride | OpenCV |
| --- | ---: | ---: |
| Foreground count and box, eight masks | 0.442 ms | 0.708 ms |
| Binary threshold, eight masks | 0.369 ms | 0.384 ms |
| Full segmentation pipeline, eight photos | 36.32 ms | 47.16 ms |
| One 128 × 128 pair including packing | 53.55 µs | 89.30 µs |
| 184 comparisons across eight scenes including packing | 9.15 ms | 42.51 ms |

[All 15 overlap comparisons](BENCHMARKS.md) · [Three image workflows](docs/vision.md#measurements) · [Raw overlap samples](results.json) · [Raw image samples](vision-results.json)

The Rust package ultrafast-pycocotools won the prepared 32 × 32 object comparison. Each displayed value is a median over 30 overlap samples or 100 image samples. Camera and video throughput are outside these benchmark claims.

### Other measured competitors

Median times in milliseconds for a full batch. Each overlap row comes from the same 30-sample run across all six workflows.

| Overlap | Maskstride | OpenCV | NumPy | Packed NumPy | pycocotools | ultrafast-pycocotools (Rust) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single · raw | 0.0536 | 0.0893 | 0.0945 | 0.1579 | 0.2537 | 0.0988 |
| COCO8-Seg · raw | 9.1473 | 42.5069 | 160.2230 | 112.2850 | 148.1560 | 89.1381 |
| COCO8-Seg · prepared | 0.4983 | 38.7976 | 149.8308 | 80.2053 | 2.4758 | 0.8894 |
| Crowded · prepared | 0.6833 | 84.5921 | 428.5227 | 276.2572 | 1.4155 | 0.5860 |

A [separate image comparison](compare_images.py) times count and bounds and fixed thresholding on eight binary masks. The four methods ran in shuffled order in one process using the COCO8-Seg fixture, with four warmups and 100 measured samples each. Every output matched OpenCV. Values are batch medians in milliseconds. This comparison includes allocating the results. The original segmentation pipeline above has only an OpenCV reference.

| Operation | Maskstride | OpenCV | NumPy | Pillow |
| --- | ---: | ---: | ---: | ---: |
| measure | 0.4495 | 0.6960 | 7.4804 | 10.0238 |
| threshold | 1.4576 | 1.4774 | 8.3274 | 8.2333 |

After the native build, install the versions in [bench-requirements.txt](bench-requirements.txt) and run `python compare_images.py path/to/coco8-seg.zip` to collect a new [raw report](image-comparison.json). Keep separately collected timings in separate tables.

## Build from source

Use [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25), Clang 16+ and 64-bit Python 3.12. On Windows install MSVC C++ Build Tools, Windows SDK and LLVM with lld-link. Put the toolchain on PATH. Start in the repository root.

```sh
python -m pip install -r requirements.txt
python build.py
python -m unittest -v
```

The build runs Blood check, lint and tests, then produces a shared library beside the adapter. The optimized CPython 3.11+ path also builds a small C buffer adapter from Python development headers. All kernels are in Blood. Set MASKSTRIDE_CTYPES=1 to exercise the ctypes path. For differential tests, install the additional packages in bench-requirements.txt. Blood users can call `pack`, `single` and `pairwise` in the [native package](native/lib.blood) directly. C callers can use the [generated header](maskstride.h). The foreign interface reserves 0 for traps and negative results for errors. Most calls return 1 on success. Labeling returns the label count and thresholding returns the cutoff plus one. Contour status 2 requests larger buffers using the two returned sizes. Do not consume partial image results.

For the interactive example, use LLVM with wasm-ld on PATH, Node.js for the smoke check and a WebAssembly SIMD browser.

```sh
cd native
blood build maskstride --target wasm32-unknown-unknown --emit cdylib -o ../site/maskstride.wasm
cd ..
node verify_wasm.js
node wasm/test.mjs
python -m http.server 8000 --directory site
```

Open http://localhost:8000. The static site uses no upload service. All demo inputs stay in your browser.

## Contributing

[Maintenance and release process](MAINTAINING.md) · [Security reporting](SECURITY.md)

[Report a reproducible problem](https://github.com/Bloodstride-Labs/maskstride/issues) or [share benchmark results](CONTRIBUTING.md). Hardware diversity and realistic mask batches are particularly useful. [Bloodstride Labs](https://bloodstride-labs.vercel.app) also maintains a [research roadmap](https://github.com/Bloodstride-Labs/.github/blob/main/PROJECTS.md).

[MIT](LICENSE) · Harshit Gupta · [Blood runtime license](site/BLOOD-LICENSE.txt)

## More from Bloodstride Labs

If Maskstride helps your work, [star the repository](https://github.com/Bloodstride-Labs/maskstride) to find it again. [Explore the other tools](https://bloodstride-labs.vercel.app/#projects) or [follow Bloodstride Labs](https://github.com/Bloodstride-Labs) for new projects.
