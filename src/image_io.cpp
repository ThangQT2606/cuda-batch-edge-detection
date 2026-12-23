#include "image_io.h"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace edge {
namespace {

bool HasImageExtension(const std::string& name) {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  static const char* const kExtensions[] = {".jpg", ".jpeg", ".png", ".bmp",
                                            ".pgm", ".ppm",  ".tga"};
  for (const char* ext : kExtensions) {
    const size_t len = std::strlen(ext);
    if (lower.size() >= len &&
        lower.compare(lower.size() - len, len, ext) == 0) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool ListImages(const std::string& dir, std::vector<std::string>* names) {
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) return false;
  names->clear();
  while (const dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    if (!name.empty() && name[0] != '.' && HasImageExtension(name)) {
      names->push_back(name);
    }
  }
  closedir(handle);
  std::sort(names->begin(), names->end());
  return true;
}

bool ReadImageSize(const std::string& path, int* width, int* height) {
  int channels = 0;
  return stbi_info(path.c_str(), width, height, &channels) != 0;
}

bool LoadRgb(const std::string& path, uint8_t* rgb, size_t capacity, int* width,
             int* height) {
  int channels = 0;
  stbi_uc* pixels = stbi_load(path.c_str(), width, height, &channels, 3);
  if (pixels == nullptr) return false;
  const size_t bytes = static_cast<size_t>(*width) * (*height) * 3;
  const bool fits = bytes <= capacity;
  if (fits) std::memcpy(rgb, pixels, bytes);
  stbi_image_free(pixels);
  return fits;
}

bool WriteGrayPng(const std::string& path, const uint8_t* pixels, int width,
                  int height) {
  return stbi_write_png(path.c_str(), width, height, 1, pixels, width) != 0;
}

void MakeDirectories(const std::string& path) {
  std::string current;
  for (size_t i = 0; i < path.size(); ++i) {
    current += path[i];
    if (path[i] == '/' || i + 1 == path.size()) {
      mkdir(current.c_str(), 0755);
    }
  }
}

std::string StripExtension(const std::string& name) {
  const size_t dot = name.rfind('.');
  return dot == std::string::npos ? name : name.substr(0, dot);
}

}  // namespace edge
