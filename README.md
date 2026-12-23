# CUDA Batch Edge Detection

Batch GPU edge detection pipeline written in C++14 and CUDA, using NVIDIA Performance Primitives (NPP) and a custom shared-memory Sobel kernel. Tested on all 500 images of the Berkeley Segmentation Dataset (BSDS500, 481x321 px).

## Pipeline

Each image goes through a 5-stage GPU pipeline on its assigned CUDA stream:

| Stage | Operation | Implementation |
|-------|-----------|----------------|
| 1 | Async host -> device RGB upload (pinned memory) | `cudaMemcpy2DAsync` |
| 2 | RGB -> grayscale conversion | NPP `nppiRGBToGray_8u_C3C1R_Ctx` |
| 3 | 5x5 Gaussian smoothing (replicated border) | NPP `nppiFilterGaussBorder_8u_C1R_Ctx` |
| 4 | Sobel gradient, thresholding & edge pixel count | Custom CUDA kernel (`SobelKernel` in `src/sobel.cu`) |
| 5 | Async device -> host download (edge map + counter) | `cudaMemcpy2DAsync` / `cudaMemcpyAsync` |

Outputs are written as 8-bit PNG edge maps in `data/output/` along with per-image statistics (`results.csv`).

## Design Notes

- **Multi-stream concurrency:** Images are dispatched round-robin across `N` non-blocking CUDA streams (default 4) so H2D/D2H transfers overlap with kernel execution.
- **Per-stream NPP contexts:** Uses NPP's `_Ctx` API (`NppStreamContext`) rather than legacy default-stream calls, ensuring NPP stages stay bound to their respective streams.
- **Preallocated buffers:** A lightweight header pass (`stbi_info`) finds the maximum image dimensions up front; each stream slot allocates pitched device buffers (`nppiMalloc_*`) and pinned host buffers (`cudaMallocHost`) once and reuses them for the entire batch.
- **Shared-memory Sobel + block reduction:** Each 16x16 thread block cooperatively loads an 18x18 tile (1-pixel halo with clamped borders) into shared memory, computes integer squared gradients (`gx*gx + gy*gy`), accumulates edge counts in shared memory, and performs a single global `atomicAdd` per block.
- **Bit-exact CPU verification (`--verify`):** Re-runs the Sobel stage on the CPU from the GPU-blurred buffer; integer squared-magnitude comparison guarantees 0 pixel mismatches.

## Project Structure

```
bin/                          compiled binary (bin/batchEdgeDetector)
data/input/                   input images (fetched via scripts/download_data.sh)
data/output/                  output edge maps (*_edges.png) and results.csv
include/                      project headers (image_io.h, sobel.h)
lib/                          third-party headers (stb_image.h, stb_image_write.h)
proof/                        execution logs, nvidia-smi output, results.csv, montage.jpg
scripts/bsds500_images.txt    manifest of the 500 BSDS500 image paths
scripts/download_data.sh      parallel curl downloader for BSDS500
scripts/make_montage.py       generates side-by-side input vs. edge montage
src/batch_edge_detector.cu    CLI, stream scheduling, NPP pipeline, benchmarking, CSV output
src/sobel.cu                  tiled shared-memory Sobel kernel + CPU reference
src/image_io.cpp              directory listing and stb image decode/encode wrappers
Makefile                      build, run, lint, clean targets
run.sh                        end-to-end download + build + run + proof capture
INSTALL                       detailed setup instructions
```

## Build & Run

Requires an NVIDIA GPU, CUDA Toolkit 11.x or 12.x (with NPP), `g++`, and `make`. Python 3 with Pillow is optional (used only by `scripts/make_montage.py`).

Quick start:

```bash
./run.sh
```

Or step by step:

```bash
bash scripts/download_data.sh
make
./bin/batchEdgeDetector --input data/input --output data/output --verify
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--input <dir>` | `data/input` | Input directory (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.pgm`, `.ppm`, `.tga`) |
| `--output <dir>` | `data/output` | Output directory for PNG edge maps |
| `--log <file>` | `<output>/results.csv` | Path to per-image CSV summary |
| `--threshold <int>` | `60` | Sobel gradient magnitude threshold |
| `--streams <int>` | `4` | Number of concurrent CUDA streams |
| `--max <int>` | `0` (all) | Limit number of processed images |
| `--magnitude` | off | Output clamped gradient magnitude instead of binary (0/255) edges |
| `--verify` | off | Verify GPU Sobel output pixel-by-pixel against CPU reference |

Example:

```bash
./bin/batchEdgeDetector --threshold 80 --streams 8 --magnitude
```

## Benchmark & Execution Output

Sample run on an NVIDIA L4 (500 BSDS500 images, full artifacts in `proof/`):

```
=== GPU Batch Edge Detector (CUDA + NPP) ===
GPU            : NVIDIA L4 (SM 8.9, 58 SMs)
CUDA driver    : 12.6, runtime 11.3
NPP version    : 11.3.3
Input folder   : data/input (500 images, largest 481x481)
Output folder  : data/output
Threshold      : 60   Streams: 4   Mode: binary edges   Verify: yes

  queued 50 / 500 images
  queued 100 / 500 images
  queued 150 / 500 images
  queued 200 / 500 images
  queued 250 / 500 images
  queued 300 / 500 images
  queued 350 / 500 images
  queued 400 / 500 images
  queued 450 / 500 images
  queued 500 / 500 images

=== Summary ===
Images processed        : 500
Total pixels            : 77.20 megapixels
Mean edge density       : 22.08 %
End-to-end wall time    : 15710.2 ms (incl. 1806.5 ms CPU decoding)
GPU timeline (events)   : 15710.3 ms -> 31.8 images/s, 4.9 MP/s
GPU-only pipeline bench : 0.104 ms per 481x321 image (H2D+gray+gauss+sobel+D2H) -> 1478.7 MP/s
Verification            : 500 images checked, 0 mismatching pixels -> PASSED
Per-image results       : data/output/results.csv
Edge maps written to    : data/output
```

## Observations

- **Host-side CPU work dominates end-to-end runtime:** In a separate 100-iteration single-image benchmark on one stream, the GPU pipeline (H2D + RGB->Gray + 5x5 Gauss + Sobel + D2H) takes **0.104 ms per 481x321 image** (~1478.7 MP/s). In contrast, the 500-image `--verify` run takes **15.7 s** end-to-end (including 1.8 s of timed CPU JPEG decoding), because most of the wall time is spent on single-threaded CPU work (PNG encoding and CPU Sobel verification). Multi-threading host work or offloading image I/O with `nvJPEG` would be the main next optimization.
- **Kernel fusion over NPP primitives:** While NPP handles color conversion and Gaussian filtering cleanly, writing a custom Sobel kernel allowed fusing `Gx`/`Gy` convolution, thresholding, and shared-memory edge pixel counting into a single memory pass.
- **NPP linking:** Pitched allocators (`nppiMalloc_*` / `nppiFree`) reside in `libnppisu`, which must be linked alongside `libnppc`, `libnppicc`, and `libnppif`.

## References

- BSDS500 dataset: P. Arbelaez, M. Maire, C. Fowlkes, J. Malik, *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI 2011 - https://github.com/BIDS/BSDS500
- `stb_image` / `stb_image_write` by Sean Barrett - https://github.com/nothings/stb
