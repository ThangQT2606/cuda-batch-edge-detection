#include "sobel.h"

#include <algorithm>
#include <cmath>

namespace edge {
namespace {

__device__ __forceinline__ int Clamp(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// Converts an exact squared magnitude into the 8-bit output value.
__host__ __device__ __forceinline__ uint8_t OutputValue(int magnitude_sq,
                                                        int threshold,
                                                        bool write_magnitude) {
  if (write_magnitude) {
    const int magnitude =
        static_cast<int>(sqrtf(static_cast<float>(magnitude_sq)));
    return static_cast<uint8_t>(magnitude > 255 ? 255 : magnitude);
  }
  return magnitude_sq >= threshold * threshold ? 255 : 0;
}

// Each 16x16 block loads an 18x18 tile (1-pixel halo, replicated borders)
// into shared memory, computes the Sobel response for its pixels and counts
// edge pixels with a shared counter plus one global atomic per block.
__global__ void SobelKernel(const uint8_t* __restrict__ src, int src_pitch,
                            uint8_t* __restrict__ dst, int dst_pitch, int width,
                            int height, int threshold, bool write_magnitude,
                            uint64_t* edge_count) {
  constexpr int kTileW = kTileWidth + 2;
  constexpr int kTileH = kTileHeight + 2;
  __shared__ uint8_t tile[kTileH][kTileW];
  __shared__ unsigned int block_edges;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int x = blockIdx.x * kTileWidth + tx;
  const int y = blockIdx.y * kTileHeight + ty;

  if (tx == 0 && ty == 0) block_edges = 0;

  // Cooperative load of the tile including its halo.
  const int base_x = blockIdx.x * kTileWidth - 1;
  const int base_y = blockIdx.y * kTileHeight - 1;
  for (int i = ty * kTileWidth + tx; i < kTileW * kTileH;
       i += kTileWidth * kTileHeight) {
    const int local_y = i / kTileW;
    const int local_x = i % kTileW;
    const int global_x = Clamp(base_x + local_x, 0, width - 1);
    const int global_y = Clamp(base_y + local_y, 0, height - 1);
    tile[local_y][local_x] = src[global_y * src_pitch + global_x];
  }
  __syncthreads();

  bool is_edge = false;
  if (x < width && y < height) {
    const int cx = tx + 1;
    const int cy = ty + 1;
    const int p00 = tile[cy - 1][cx - 1];
    const int p01 = tile[cy - 1][cx];
    const int p02 = tile[cy - 1][cx + 1];
    const int p10 = tile[cy][cx - 1];
    const int p12 = tile[cy][cx + 1];
    const int p20 = tile[cy + 1][cx - 1];
    const int p21 = tile[cy + 1][cx];
    const int p22 = tile[cy + 1][cx + 1];

    const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
    const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
    const int magnitude_sq = gx * gx + gy * gy;

    is_edge = magnitude_sq >= threshold * threshold;
    dst[y * dst_pitch + x] =
        OutputValue(magnitude_sq, threshold, write_magnitude);
  }

  if (is_edge) atomicAdd(&block_edges, 1u);
  __syncthreads();
  if (tx == 0 && ty == 0 && block_edges > 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(edge_count),
              static_cast<unsigned long long>(block_edges));
  }
}

}  // namespace

void LaunchSobel(const uint8_t* src, int src_pitch, uint8_t* dst, int dst_pitch,
                 int width, int height, int threshold, bool write_magnitude,
                 uint64_t* edge_count, cudaStream_t stream) {
  const dim3 block(kTileWidth, kTileHeight);
  const dim3 grid((width + kTileWidth - 1) / kTileWidth,
                  (height + kTileHeight - 1) / kTileHeight);
  SobelKernel<<<grid, block, 0, stream>>>(src, src_pitch, dst, dst_pitch, width,
                                          height, threshold, write_magnitude,
                                          edge_count);
}

uint64_t SobelCpu(const uint8_t* src, int width, int height, int threshold,
                  bool write_magnitude, uint8_t* dst) {
  auto at = [&](int x, int y) {
    x = std::min(std::max(x, 0), width - 1);
    y = std::min(std::max(y, 0), height - 1);
    return static_cast<int>(src[y * width + x]);
  };
  uint64_t edges = 0;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int gx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const int gy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      const int magnitude_sq = gx * gx + gy * gy;
      if (magnitude_sq >= threshold * threshold) ++edges;
      dst[y * width + x] =
          OutputValue(magnitude_sq, threshold, write_magnitude);
    }
  }
  return edges;
}

}  // namespace edge
