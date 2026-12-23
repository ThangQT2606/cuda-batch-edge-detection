#ifndef SOBEL_H_
#define SOBEL_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace edge {

// Thread-block (tile) size of the Sobel kernel.
constexpr int kTileWidth = 16;
constexpr int kTileHeight = 16;

// Enqueues the Sobel kernel on `stream`.
//
// `src` and `dst` are pitched 8-bit single-channel device images. For each
// pixel the squared gradient magnitude is compared with threshold^2. The
// output is either a binary edge map (0/255) or, if `write_magnitude` is true,
// the gradient magnitude clamped to 255. The number of edge pixels is added
// to `*edge_count` (device memory, must be zeroed by the caller).
void LaunchSobel(const uint8_t* src, int src_pitch, uint8_t* dst, int dst_pitch,
                 int width, int height, int threshold, bool write_magnitude,
                 uint64_t* edge_count, cudaStream_t stream);

// CPU reference of LaunchSobel for a tightly packed image (pitch == width).
// Writes the output image to `dst` and returns the number of edge pixels.
uint64_t SobelCpu(const uint8_t* src, int width, int height, int threshold,
                  bool write_magnitude, uint8_t* dst);

}  // namespace edge

#endif  // SOBEL_H_
