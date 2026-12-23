// Batch image edge detection on GPU using CUDA streams, NPP, and a custom
// shared-memory Sobel kernel.

#include <cuda_runtime.h>
#include <npp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "image_io.h"
#include "sobel.h"

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    const cudaError_t error = (call);                                      \
    if (error != cudaSuccess) {                                            \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n", __FILE__, \
                   __LINE__, cudaGetErrorString(error), #call);            \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

#define NPP_CHECK(call)                                                  \
  do {                                                                   \
    const NppStatus status = (call);                                     \
    if (status != NPP_SUCCESS) {                                         \
      std::fprintf(stderr, "NPP error %d at %s:%d\n  in %s\n",           \
                   static_cast<int>(status), __FILE__, __LINE__, #call); \
      std::exit(EXIT_FAILURE);                                           \
    }                                                                    \
  } while (0)

namespace edge {
namespace {

constexpr int kBenchmarkIterations = 100;
constexpr int kProgressInterval = 50;

using Clock = std::chrono::steady_clock;

double MillisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string log_file;  // Defaults to <output_dir>/results.csv.
  int threshold = 60;    // Sobel magnitude threshold.
  int num_streams = 4;   // Concurrent CUDA streams.
  int max_images = 0;    // 0 means all images in the input folder.
  bool write_magnitude = false;
  bool verify = false;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input <dir>      input images (.jpg .png .bmp .pgm .ppm .tga),\n"
      "                     default data/input\n"
      "  --output <dir>     output edge maps, default data/output\n"
      "  --log <file>       per-image CSV, default <output>/results.csv\n"
      "  --threshold <int>  Sobel magnitude threshold, default 60\n"
      "  --streams <int>    number of CUDA streams, default 4\n"
      "  --max <int>        process at most N images (0 = all)\n"
      "  --magnitude        save gradient magnitude instead of binary edges\n"
      "  --verify           compare the GPU Sobel output with a CPU reference\n"
      "  --help             show this message\n",
      program);
}

Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (arg == "--input") {
      options.input_dir = next_value();
    } else if (arg == "--output") {
      options.output_dir = next_value();
    } else if (arg == "--log") {
      options.log_file = next_value();
    } else if (arg == "--threshold") {
      options.threshold = std::atoi(next_value().c_str());
    } else if (arg == "--streams") {
      options.num_streams = std::atoi(next_value().c_str());
    } else if (arg == "--max") {
      options.max_images = std::atoi(next_value().c_str());
    } else if (arg == "--magnitude") {
      options.write_magnitude = true;
    } else if (arg == "--verify") {
      options.verify = true;
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  if (options.num_streams < 1) options.num_streams = 1;
  if (options.threshold < 0) options.threshold = 0;
  if (options.log_file.empty()) {
    options.log_file = options.output_dir + "/results.csv";
  }
  return options;
}

// Per-stream buffers sized for the largest input image and reused across batch.
struct StreamSlot {
  cudaStream_t stream = nullptr;
  NppStreamContext npp_context;

  // Pitched device buffers allocated with nppiMalloc.
  Npp8u* device_rgb = nullptr;
  Npp8u* device_gray = nullptr;
  Npp8u* device_blur = nullptr;
  Npp8u* device_edges = nullptr;
  int pitch_rgb = 0;
  int pitch_gray = 0;
  int pitch_blur = 0;
  int pitch_edges = 0;
  uint64_t* device_edge_count = nullptr;

  // Pinned host buffers.
  uint8_t* host_rgb = nullptr;
  uint8_t* host_edges = nullptr;
  uint8_t* host_blur = nullptr;  // Only allocated with --verify.
  uint64_t* host_edge_count = nullptr;
  size_t rgb_capacity = 0;

  // The image currently in flight on this stream.
  bool busy = false;
  int image_index = -1;
  int width = 0;
  int height = 0;
};

struct ImageResult {
  std::string name;
  int width = 0;
  int height = 0;
  uint64_t edge_pixels = 0;
  bool verified = false;
  int64_t mismatches = 0;
};

NppStreamContext MakeNppContext(cudaStream_t stream, int device) {
  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  NppStreamContext context;
  std::memset(&context, 0, sizeof(context));
  context.hStream = stream;
  context.nCudaDeviceId = device;
  context.nMultiProcessorCount = properties.multiProcessorCount;
  context.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
  context.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
  context.nSharedMemPerBlock = properties.sharedMemPerBlock;
  context.nCudaDevAttrComputeCapabilityMajor = properties.major;
  context.nCudaDevAttrComputeCapabilityMinor = properties.minor;
#if defined(NPP_VERSION_MAJOR) && (NPP_VERSION_MAJOR >= 11)
  unsigned int flags = 0;
  CUDA_CHECK(cudaStreamGetFlags(stream, &flags));
  context.nStreamFlags = flags;
#endif
  return context;
}

void AllocateSlot(int max_width, int max_height, bool verify, int device,
                  StreamSlot* slot) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));
  slot->npp_context = MakeNppContext(slot->stream, device);

  slot->device_rgb = nppiMalloc_8u_C3(max_width, max_height, &slot->pitch_rgb);
  slot->device_gray =
      nppiMalloc_8u_C1(max_width, max_height, &slot->pitch_gray);
  slot->device_blur =
      nppiMalloc_8u_C1(max_width, max_height, &slot->pitch_blur);
  slot->device_edges =
      nppiMalloc_8u_C1(max_width, max_height, &slot->pitch_edges);
  if (!slot->device_rgb || !slot->device_gray || !slot->device_blur ||
      !slot->device_edges) {
    std::fprintf(stderr, "nppiMalloc failed for %dx%d\n", max_width,
                 max_height);
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaMalloc(&slot->device_edge_count, sizeof(uint64_t)));

  const size_t pixels = static_cast<size_t>(max_width) * max_height;
  slot->rgb_capacity = pixels * 3;
  CUDA_CHECK(cudaMallocHost(&slot->host_rgb, slot->rgb_capacity));
  CUDA_CHECK(cudaMallocHost(&slot->host_edges, pixels));
  if (verify) CUDA_CHECK(cudaMallocHost(&slot->host_blur, pixels));
  CUDA_CHECK(cudaMallocHost(&slot->host_edge_count, sizeof(uint64_t)));
}

void ReleaseSlot(StreamSlot* slot) {
  nppiFree(slot->device_rgb);
  nppiFree(slot->device_gray);
  nppiFree(slot->device_blur);
  nppiFree(slot->device_edges);
  cudaFree(slot->device_edge_count);
  cudaFreeHost(slot->host_rgb);
  cudaFreeHost(slot->host_edges);
  if (slot->host_blur != nullptr) cudaFreeHost(slot->host_blur);
  cudaFreeHost(slot->host_edge_count);
  cudaStreamDestroy(slot->stream);
}

// Enqueues the complete GPU pipeline for the image in `slot->host_rgb`.
void LaunchPipeline(const Options& options, StreamSlot* slot) {
  const int width = slot->width;
  const int height = slot->height;
  const NppiSize roi = {width, height};
  const NppiPoint origin = {0, 0};
  const size_t row_bytes_rgb = static_cast<size_t>(width) * 3;

  // 1. Upload.
  CUDA_CHECK(cudaMemcpy2DAsync(slot->device_rgb, slot->pitch_rgb,
                               slot->host_rgb, row_bytes_rgb, row_bytes_rgb,
                               height, cudaMemcpyHostToDevice, slot->stream));
  CUDA_CHECK(cudaMemsetAsync(slot->device_edge_count, 0, sizeof(uint64_t),
                             slot->stream));

  // 2. RGB -> grayscale (NPP).
  NPP_CHECK(nppiRGBToGray_8u_C3C1R_Ctx(slot->device_rgb, slot->pitch_rgb,
                                       slot->device_gray, slot->pitch_gray, roi,
                                       slot->npp_context));

  // 3. Gaussian 5x5 with replicated borders (NPP).
  NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
      slot->device_gray, slot->pitch_gray, roi, origin, slot->device_blur,
      slot->pitch_blur, roi, NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE,
      slot->npp_context));

  // 4. Sobel + threshold + edge count (custom kernel).
  LaunchSobel(slot->device_blur, slot->pitch_blur, slot->device_edges,
              slot->pitch_edges, width, height, options.threshold,
              options.write_magnitude, slot->device_edge_count, slot->stream);
  CUDA_CHECK(cudaGetLastError());

  // 5. Download.
  CUDA_CHECK(cudaMemcpy2DAsync(slot->host_edges, width, slot->device_edges,
                               slot->pitch_edges, width, height,
                               cudaMemcpyDeviceToHost, slot->stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->host_edge_count, slot->device_edge_count,
                             sizeof(uint64_t), cudaMemcpyDeviceToHost,
                             slot->stream));
  if (options.verify) {
    CUDA_CHECK(cudaMemcpy2DAsync(slot->host_blur, width, slot->device_blur,
                                 slot->pitch_blur, width, height,
                                 cudaMemcpyDeviceToHost, slot->stream));
  }
}

// Waits for the image in flight on `slot`, writes its edge map and records
// its result. Does nothing if the slot is idle.
void FinishSlot(const Options& options, const std::vector<std::string>& files,
                StreamSlot* slot, std::vector<ImageResult>* results) {
  if (!slot->busy) return;
  CUDA_CHECK(cudaStreamSynchronize(slot->stream));

  ImageResult& result = (*results)[slot->image_index];
  result.name = files[slot->image_index];
  result.width = slot->width;
  result.height = slot->height;
  result.edge_pixels = *slot->host_edge_count;

  const std::string out_path =
      options.output_dir + "/" + StripExtension(result.name) + "_edges.png";
  if (!WriteGrayPng(out_path, slot->host_edges, slot->width, slot->height)) {
    std::fprintf(stderr, "Warning: could not write %s\n", out_path.c_str());
  }

  if (options.verify) {
    std::vector<uint8_t> reference(static_cast<size_t>(slot->width) *
                                   slot->height);
    const uint64_t reference_edges =
        SobelCpu(slot->host_blur, slot->width, slot->height, options.threshold,
                 options.write_magnitude, reference.data());
    int64_t mismatches = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
      if (reference[i] != slot->host_edges[i]) ++mismatches;
    }
    if (reference_edges != result.edge_pixels) ++mismatches;
    result.verified = true;
    result.mismatches = mismatches;
  }
  slot->busy = false;
}

void PrintDeviceInfo(int device) {
  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  int driver_version = 0;
  int runtime_version = 0;
  cudaDriverGetVersion(&driver_version);
  cudaRuntimeGetVersion(&runtime_version);
  const NppLibraryVersion* npp_version = nppGetLibVersion();
  std::printf("=== GPU Batch Edge Detector (CUDA + NPP) ===\n");
  std::printf("GPU            : %s (SM %d.%d, %d SMs)\n", properties.name,
              properties.major, properties.minor,
              properties.multiProcessorCount);
  std::printf("CUDA driver    : %d.%d, runtime %d.%d\n", driver_version / 1000,
              (driver_version % 100) / 10, runtime_version / 1000,
              (runtime_version % 100) / 10);
  std::printf("NPP version    : %d.%d.%d\n", npp_version->major,
              npp_version->minor, npp_version->build);
}

// Writes the per-image CSV and returns the totals needed for the summary.
void WriteLog(const std::string& path, const std::vector<ImageResult>& results,
              double* density_sum, int* verified_count,
              int64_t* total_mismatches) {
  std::ofstream log(path);
  log << "image,width,height,edge_pixels,edge_density_percent,verified,"
         "mismatches\n";
  *density_sum = 0.0;
  *verified_count = 0;
  *total_mismatches = 0;
  for (const ImageResult& result : results) {
    if (result.name.empty()) continue;
    const double density = 100.0 * static_cast<double>(result.edge_pixels) /
                           (static_cast<double>(result.width) * result.height);
    *density_sum += density;
    log << result.name << "," << result.width << "," << result.height << ","
        << result.edge_pixels << "," << density << ","
        << (result.verified ? "yes" : "no") << ","
        << (result.verified ? std::to_string(result.mismatches) : "") << "\n";
    if (result.verified) {
      ++(*verified_count);
      *total_mismatches += result.mismatches;
    }
  }
}

int Run(const Options& options) {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    std::fprintf(stderr, "No CUDA device found.\n");
    return EXIT_FAILURE;
  }
  const int device = 0;
  CUDA_CHECK(cudaSetDevice(device));
  PrintDeviceInfo(device);

  // Collect input files.
  std::vector<std::string> files;
  if (!ListImages(options.input_dir, &files)) {
    std::fprintf(stderr, "Cannot open input folder '%s'\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }
  if (options.max_images > 0 &&
      static_cast<int>(files.size()) > options.max_images) {
    files.resize(options.max_images);
  }
  if (files.empty()) {
    std::fprintf(stderr,
                 "No images found in '%s'. Run scripts/download_data.sh.\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }

  // First pass: read headers only, to size the reusable buffers.
  int max_width = 0;
  int max_height = 0;
  std::vector<bool> readable(files.size(), false);
  for (size_t i = 0; i < files.size(); ++i) {
    int width = 0;
    int height = 0;
    const std::string path = options.input_dir + "/" + files[i];
    if (ReadImageSize(path, &width, &height)) {
      readable[i] = true;
      max_width = std::max(max_width, width);
      max_height = std::max(max_height, height);
    } else {
      std::fprintf(stderr, "Skipping unreadable file %s\n", path.c_str());
    }
  }
  std::printf("Input folder   : %s (%zu images, largest %dx%d)\n",
              options.input_dir.c_str(), files.size(), max_width, max_height);
  std::printf("Output folder  : %s\n", options.output_dir.c_str());
  std::printf("Threshold      : %d   Streams: %d   Mode: %s   Verify: %s\n\n",
              options.threshold, options.num_streams,
              options.write_magnitude ? "magnitude" : "binary edges",
              options.verify ? "yes" : "no");
  MakeDirectories(options.output_dir);

  std::vector<StreamSlot> slots(options.num_streams);
  for (StreamSlot& slot : slots) {
    AllocateSlot(max_width, max_height, options.verify, device, &slot);
  }
  std::vector<ImageResult> results(files.size());

  cudaEvent_t start_event;
  cudaEvent_t stop_event;
  CUDA_CHECK(cudaEventCreate(&start_event));
  CUDA_CHECK(cudaEventCreate(&stop_event));

  // Main loop: round-robin over the streams.
  const Clock::time_point wall_start = Clock::now();
  CUDA_CHECK(cudaEventRecord(start_event, 0));
  double decode_ms = 0.0;
  size_t processed = 0;
  uint64_t total_pixels = 0;
  for (size_t i = 0; i < files.size(); ++i) {
    if (!readable[i]) continue;
    StreamSlot& slot = slots[processed % slots.size()];
    // The previous image on this stream must finish before buffer reuse.
    FinishSlot(options, files, &slot, &results);

    const Clock::time_point decode_start = Clock::now();
    const std::string path = options.input_dir + "/" + files[i];
    int width = 0;
    int height = 0;
    if (!LoadRgb(path, slot.host_rgb, slot.rgb_capacity, &width, &height)) {
      std::fprintf(stderr, "Failed to decode %s\n", path.c_str());
      continue;
    }
    decode_ms += MillisecondsSince(decode_start);

    slot.width = width;
    slot.height = height;
    slot.image_index = static_cast<int>(i);
    slot.busy = true;
    LaunchPipeline(options, &slot);

    total_pixels += static_cast<uint64_t>(width) * height;
    ++processed;
    if (processed % kProgressInterval == 0) {
      std::printf("  queued %zu / %zu images\n", processed, files.size());
    }
  }
  for (StreamSlot& slot : slots) FinishSlot(options, files, &slot, &results);

  CUDA_CHECK(cudaEventRecord(stop_event, 0));
  CUDA_CHECK(cudaEventSynchronize(stop_event));
  float gpu_span_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&gpu_span_ms, start_event, stop_event));
  const double wall_ms = MillisecondsSince(wall_start);

  // GPU-only benchmark: repeat the pipeline on the last image of slot 0,
  // isolating GPU work from CPU-side JPEG decoding and PNG writing.
  float benchmark_ms = 0.0f;
  StreamSlot& bench_slot = slots[0];
  if (bench_slot.width > 0) {
    CUDA_CHECK(cudaEventRecord(start_event, bench_slot.stream));
    for (int k = 0; k < kBenchmarkIterations; ++k) {
      LaunchPipeline(options, &bench_slot);
    }
    CUDA_CHECK(cudaEventRecord(stop_event, bench_slot.stream));
    CUDA_CHECK(cudaEventSynchronize(stop_event));
    CUDA_CHECK(cudaEventElapsedTime(&benchmark_ms, start_event, stop_event));
  }

  double density_sum = 0.0;
  int verified_count = 0;
  int64_t total_mismatches = 0;
  WriteLog(options.log_file, results, &density_sum, &verified_count,
           &total_mismatches);

  const double megapixels = static_cast<double>(total_pixels) / 1e6;
  const double gpu_seconds = gpu_span_ms / 1000.0;
  std::printf("\n=== Summary ===\n");
  std::printf("Images processed        : %zu\n", processed);
  std::printf("Total pixels            : %.2f megapixels\n", megapixels);
  std::printf("Mean edge density       : %.2f %%\n",
              processed > 0 ? density_sum / processed : 0.0);
  std::printf(
      "End-to-end wall time    : %.1f ms (incl. %.1f ms CPU decoding)\n",
      wall_ms, decode_ms);
  std::printf("GPU timeline (events)   : %.1f ms -> %.1f images/s, %.1f MP/s\n",
              gpu_span_ms, processed / gpu_seconds, megapixels / gpu_seconds);
  if (benchmark_ms > 0.0f) {
    const double per_image_ms = benchmark_ms / kBenchmarkIterations;
    const double image_mp =
        static_cast<double>(bench_slot.width) * bench_slot.height / 1e6;
    std::printf(
        "GPU-only pipeline bench : %.3f ms per %dx%d image "
        "(H2D+gray+gauss+sobel+D2H) -> %.1f MP/s\n",
        per_image_ms, bench_slot.width, bench_slot.height,
        image_mp / (per_image_ms / 1000.0));
  }
  if (options.verify) {
    std::printf(
        "Verification            : %d images checked, %lld mismatching "
        "pixels -> %s\n",
        verified_count, static_cast<long long>(total_mismatches),
        total_mismatches == 0 ? "PASSED" : "FAILED");
  }
  std::printf("Per-image results       : %s\n", options.log_file.c_str());
  std::printf("Edge maps written to    : %s\n", options.output_dir.c_str());

  for (StreamSlot& slot : slots) ReleaseSlot(&slot);
  cudaEventDestroy(start_event);
  cudaEventDestroy(stop_event);
  return (options.verify && total_mismatches != 0) ? EXIT_FAILURE
                                                   : EXIT_SUCCESS;
}

}  // namespace
}  // namespace edge

int main(int argc, char** argv) {
  return edge::Run(edge::ParseArguments(argc, argv));
}
