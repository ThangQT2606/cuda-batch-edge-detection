#ifndef IMAGE_IO_H_
#define IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace edge {

// Returns the sorted names (not paths) of all supported images in `dir`.
// Supported: .jpg .jpeg .png .bmp .pgm .ppm .tga. Returns false if `dir`
// cannot be opened.
bool ListImages(const std::string& dir, std::vector<std::string>* names);

// Reads only the header of an image. Returns false if it is not readable.
bool ReadImageSize(const std::string& path, int* width, int* height);

// Decodes an image as 8-bit RGB into `rgb`, which must hold at least
// width * height * 3 bytes of the largest expected image (`capacity`).
bool LoadRgb(const std::string& path, uint8_t* rgb, size_t capacity, int* width,
             int* height);

// Writes an 8-bit single-channel image (pitch == width) as PNG.
bool WriteGrayPng(const std::string& path, const uint8_t* pixels, int width,
                  int height);

// Creates `path` and all missing parent directories.
void MakeDirectories(const std::string& path);

// Strips the extension of a file name: "photo.jpg" -> "photo".
std::string StripExtension(const std::string& name);

}  // namespace edge

#endif  // IMAGE_IO_H_
