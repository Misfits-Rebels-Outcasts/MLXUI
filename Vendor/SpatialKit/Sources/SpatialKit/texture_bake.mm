#include "metal_probe.hpp"
#include "texture_bake.hpp"
#include "texture_bake_metal_source.h"  // MLXUI: added

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nb_shim.hpp"  // MLXUI: was <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mesh_common.hpp"
#include "parallel.hpp"
#include "triangle_bvh.hpp"

namespace nb = nanobind;

namespace mlx_spatialkit {
namespace {

constexpr int64_t kMaxTextureDimension = 8192;
constexpr uint64_t kMaxUvBinFaceReferences = 64ull * 1024ull * 1024ull;
constexpr int64_t kSourceProjectionFallbackNeighbors = 8;
constexpr double kSourceProjectionFallbackMaxDistanceVoxels = 12.0;
constexpr double kSourceProjectionFallbackWeightEpsilonVoxels = 0.1;

struct BakeConfig {
  uint32_t texture_size;
  uint32_t face_count;
  uint32_t voxel_count;
  uint32_t atlas_cols;
  uint32_t atlas_rows;
  uint32_t atlas_faces_per_tile;
  float tile_padding;
  float origin_x;
  float origin_y;
  float origin_z;
  float voxel_size;
  uint64_t stride_z;
  uint64_t stride_y;
  uint64_t stride_x;
  int32_t grid_z;
  int32_t grid_y;
  int32_t grid_x;
  uint32_t fallback_radius;
  uint32_t uv_bin_cols;
  uint32_t uv_bin_rows;
};

struct VoxelRecord {
  uint64_t key;
  std::array<float, 6> attributes;
};

struct UvBins {
  uint32_t cols = 0;
  uint32_t rows = 0;
  std::vector<uint32_t> offsets;
  std::vector<int32_t> faces;
  uint64_t reference_count = 0;
  uint32_t max_candidates = 0;
  uint32_t non_empty_bins = 0;
};


struct ReferenceSampleStats {
  bool enabled = false;
  int64_t source_vertices = 0;
  int64_t source_faces = 0;
  int64_t bvh_nodes = 0;
  int64_t uv_surface_texels = 0;
  int64_t projected_texels = 0;
  int64_t trilinear_sampled_texels = 0;
  int64_t trilinear_missing_corner_texels = 0;
  int64_t trilinear_out_of_grid_corner_texels = 0;
  int64_t trilinear_invalid_texels = 0;
  int64_t nearest_fallback_sampled_texels = 0;
  int64_t nearest_fallback_missing_texels = 0;
  double max_projection_distance = 0.0;
  int64_t cpu_workers = 1;
};

std::runtime_error metal_error(const std::string &message, NSError *error = nil);

NSString *texture_bake_resource_path(NSString *resource_name) {
  Dl_info info;
  if (dladdr(reinterpret_cast<const void *>(&metal_device_available), &info) == 0 || info.dli_fname == nullptr) {
    throw std::runtime_error("failed to locate mlx-spatial native module for Metal resource loading");
  }
  NSString *module_path = [NSString stringWithUTF8String:info.dli_fname];
  if (module_path == nil) {
    throw std::runtime_error("failed to convert mlx-spatial native module path for Metal resource loading");
  }
  return [[module_path stringByDeletingLastPathComponent] stringByAppendingPathComponent:resource_name];
}

id<MTLLibrary> load_texture_bake_library(id<MTLDevice> device) {
  NSError *error = nil;
  NSString *metallib_path = texture_bake_resource_path(@"texture_bake.metallib");
  if ([[NSFileManager defaultManager] fileExistsAtPath:metallib_path]) {
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:metallib_path] error:&error];
    if (library != nil) {
      return library;
    }
  }

  error = nil;
  // MLXUI: was read from texture_bake.metal beside the Python module; the same source is compiled in.
  NSString *source = [NSString stringWithUTF8String:mlxui_texture_bake_metal_source];
  if (source == nil) {
    throw metal_error("failed to load mlx-spatial texture_bake.metal source", error);
  }
  error = nil;
  id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
  if (library == nil) {
    throw metal_error("failed to compile mlx-spatial texture_bake.metal source", error);
  }
  return library;
}

std::runtime_error metal_error(const std::string &message, NSError *error) {
  if (error == nil) {
    return std::runtime_error(message);
  }
  NSString *detail = [error localizedDescription];
  if (detail == nil) {
    return std::runtime_error(message);
  }
  return std::runtime_error(message + ": " + std::string([detail UTF8String]));
}

uint64_t checked_mul(uint64_t left, uint64_t right, const char *name) {
  if (left != 0 && right > std::numeric_limits<uint64_t>::max() / left) {
    std::ostringstream message;
    message << name << " size overflows 64-bit arithmetic";
    throw nb::value_error(message.str().c_str());
  }
  return left * right;
}

uint32_t checked_u32(uint64_t value, const char *name) {
  if (value > std::numeric_limits<uint32_t>::max()) {
    std::ostringstream message;
    message << name << " exceeds Metal buffer 32-bit indexing limits";
    throw nb::value_error(message.str().c_str());
  }
  return static_cast<uint32_t>(value);
}

size_t checked_size(uint64_t value, const char *name) {
  if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    std::ostringstream message;
    message << name << " exceeds platform size limits";
    throw nb::value_error(message.str().c_str());
  }
  return static_cast<size_t>(value);
}

std::array<float, 3> parse_origin(nb::object origin_object) {
  nb::tuple origin = nb::cast<nb::tuple>(origin_object);
  if (origin.size() != 3) {
    throw nb::value_error("origin must contain exactly three values");
  }
  return {
      static_cast<float>(nb::cast<double>(origin[0])),
      static_cast<float>(nb::cast<double>(origin[1])),
      static_cast<float>(nb::cast<double>(origin[2])),
  };
}

std::vector<float> flatten_vertices(const mesh_common::MeshData &mesh) {
  std::vector<float> values;
  values.reserve(mesh.vertices.size() * 3);
  for (const auto &vertex : mesh.vertices) {
    values.push_back(vertex[0]);
    values.push_back(vertex[1]);
    values.push_back(vertex[2]);
  }
  return values;
}

std::vector<int32_t> flatten_faces_i32(const mesh_common::MeshData &mesh) {
  std::vector<int32_t> values;
  values.reserve(mesh.faces.size() * 3);
  for (const auto &face : mesh.faces) {
    for (int corner = 0; corner < 3; ++corner) {
      if (face[corner] > std::numeric_limits<int32_t>::max()) {
        throw nb::value_error("texture bake faces exceed int32 Metal index limits");
      }
      values.push_back(static_cast<int32_t>(face[corner]));
    }
  }
  return values;
}


std::vector<float> load_uvs_flat(nb::object uvs_object, int64_t vertex_count) {
  mesh_common::validate_matrix(uvs_object, "texture bake UVs", 2, "float32");
  if (mesh_common::dimension(uvs_object, "texture bake UVs", 0) != vertex_count) {
    std::ostringstream message;
    message << "texture bake UVs must have shape (" << vertex_count << ", 2)";
    throw nb::value_error(message.str().c_str());
  }
  mesh_common::BufferView uv_buffer(uvs_object.ptr(), "texture bake UVs");
  const Py_buffer &view = uv_buffer.get();
  std::vector<float> values;
  values.reserve(static_cast<size_t>(vertex_count * 2));
  for (int64_t row = 0; row < vertex_count; ++row) {
    const float u = mesh_common::read_matrix_value<float>(view, row, 0);
    const float v = mesh_common::read_matrix_value<float>(view, row, 1);
    if (!std::isfinite(u) || !std::isfinite(v)) {
      throw nb::value_error("texture bake UVs must contain only finite values");
    }
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
      throw nb::value_error("texture bake UVs must stay in [0, 1]");
    }
    values.push_back(u);
    values.push_back(v);
  }
  return values;
}


int64_t resolve_uv_bin_side(int64_t texture_size, int64_t face_count) {
  const double face_side = std::ceil(std::sqrt(static_cast<double>(std::max<int64_t>(1, face_count)) / 4.0));
  const int64_t resolved = std::max<int64_t>(4, static_cast<int64_t>(face_side));
  return std::min<int64_t>({resolved, std::max<int64_t>(4, texture_size), 256});
}

UvBins build_uv_bins(
    const mesh_common::MeshData &mesh,
    const std::vector<float> &uvs,
    int64_t texture_size,
    bool enabled) {
  UvBins bins;
  if (!enabled) {
    bins.offsets = {0, 0};
    bins.faces = {0};
    return bins;
  }
  const int64_t side = resolve_uv_bin_side(texture_size, static_cast<int64_t>(mesh.faces.size()));
  bins.cols = checked_u32(static_cast<uint64_t>(side), "UV bin columns");
  bins.rows = checked_u32(static_cast<uint64_t>(side), "UV bin rows");
  const uint64_t bin_count64 = checked_mul(static_cast<uint64_t>(bins.cols), static_cast<uint64_t>(bins.rows), "UV bin count");
  const size_t bin_count = checked_size(bin_count64, "UV bin count");
  std::vector<uint32_t> counts(bin_count, 0);

  auto bin_range = [](float min_value, float max_value, uint32_t bins_per_axis) {
    const float clamped_min = std::clamp(min_value, 0.0f, 1.0f);
    const float clamped_max = std::clamp(max_value, 0.0f, 1.0f);
    const float lo = std::min(clamped_min, clamped_max);
    const float hi = std::max(clamped_min, clamped_max);
    uint32_t first = std::min<uint32_t>(static_cast<uint32_t>(std::floor(lo * static_cast<float>(bins_per_axis))), bins_per_axis - 1);
    uint32_t last = std::min<uint32_t>(static_cast<uint32_t>(std::floor(hi * static_cast<float>(bins_per_axis))), bins_per_axis - 1);
    return std::array<uint32_t, 2>{first, last};
  };

  for (const auto &face : mesh.faces) {
    const float u0 = uvs[static_cast<size_t>(face[0]) * 2 + 0];
    const float v0 = uvs[static_cast<size_t>(face[0]) * 2 + 1];
    const float u1 = uvs[static_cast<size_t>(face[1]) * 2 + 0];
    const float v1 = uvs[static_cast<size_t>(face[1]) * 2 + 1];
    const float u2 = uvs[static_cast<size_t>(face[2]) * 2 + 0];
    const float v2 = uvs[static_cast<size_t>(face[2]) * 2 + 1];
    const auto x_range = bin_range(std::min({u0, u1, u2}), std::max({u0, u1, u2}), bins.cols);
    const auto y_range = bin_range(std::min({v0, v1, v2}), std::max({v0, v1, v2}), bins.rows);
    const uint64_t refs_for_face = checked_mul(
        static_cast<uint64_t>(x_range[1] - x_range[0] + 1),
        static_cast<uint64_t>(y_range[1] - y_range[0] + 1),
        "UV bin face reference");
    bins.reference_count += refs_for_face;
    if (bins.reference_count > kMaxUvBinFaceReferences) {
      std::ostringstream message;
      message << "UV bin face references exceed guard " << kMaxUvBinFaceReferences;
      throw nb::value_error(message.str().c_str());
    }
    for (uint32_t y = y_range[0]; y <= y_range[1]; ++y) {
      for (uint32_t x = x_range[0]; x <= x_range[1]; ++x) {
        const size_t bin = static_cast<size_t>(y) * bins.cols + x;
        counts[bin] += 1;
      }
    }
  }

  bins.offsets.resize(bin_count + 1, 0);
  for (size_t index = 0; index < bin_count; ++index) {
    bins.offsets[index + 1] = bins.offsets[index] + counts[index];
    bins.max_candidates = std::max(bins.max_candidates, counts[index]);
    if (counts[index] > 0) {
      bins.non_empty_bins += 1;
    }
  }
  bins.faces.assign(checked_size(bins.reference_count, "UV bin face references"), 0);
  std::vector<uint32_t> cursors = bins.offsets;
  for (size_t face_index = 0; face_index < mesh.faces.size(); ++face_index) {
    const auto &face = mesh.faces[face_index];
    const float u0 = uvs[static_cast<size_t>(face[0]) * 2 + 0];
    const float v0 = uvs[static_cast<size_t>(face[0]) * 2 + 1];
    const float u1 = uvs[static_cast<size_t>(face[1]) * 2 + 0];
    const float v1 = uvs[static_cast<size_t>(face[1]) * 2 + 1];
    const float u2 = uvs[static_cast<size_t>(face[2]) * 2 + 0];
    const float v2 = uvs[static_cast<size_t>(face[2]) * 2 + 1];
    const auto x_range = bin_range(std::min({u0, u1, u2}), std::max({u0, u1, u2}), bins.cols);
    const auto y_range = bin_range(std::min({v0, v1, v2}), std::max({v0, v1, v2}), bins.rows);
    for (uint32_t y = y_range[0]; y <= y_range[1]; ++y) {
      for (uint32_t x = x_range[0]; x <= x_range[1]; ++x) {
        const size_t bin = static_cast<size_t>(y) * bins.cols + x;
        bins.faces[static_cast<size_t>(cursors[bin]++)] = static_cast<int32_t>(face_index);
      }
    }
  }
  if (bins.faces.empty()) {
    bins.faces = {0};
  }
  return bins;
}

std::vector<VoxelRecord> load_voxels(
    nb::object coordinates_object,
    nb::object attributes_object,
    int64_t decode_resolution,
    float *resolved_voxel_size,
    int32_t *grid_z,
    int32_t *grid_y,
    int32_t *grid_x) {
  mesh_common::validate_matrix(coordinates_object, "texture coordinates", 4, "int32");
  mesh_common::validate_matrix(attributes_object, "texture attributes", 6, "float32");
  const int64_t rows = mesh_common::dimension(coordinates_object, "texture coordinates", 0);
  if (rows <= 0) {
    throw nb::value_error("texture coordinates must contain at least one voxel");
  }
  if (mesh_common::dimension(attributes_object, "texture attributes", 0) != rows) {
    throw nb::value_error("texture coordinate/attribute token mismatch");
  }
  if (decode_resolution == 0 || decode_resolution < -1) {
    throw nb::value_error("decode_resolution must be positive or None");
  }

  mesh_common::BufferView coord_buffer(coordinates_object.ptr(), "texture coordinates");
  mesh_common::BufferView attr_buffer(attributes_object.ptr(), "texture attributes");
  const Py_buffer &coord_view = coord_buffer.get();
  const Py_buffer &attr_view = attr_buffer.get();

  int32_t max_x = 0;
  int32_t max_y = 0;
  int32_t max_z = 0;
  std::vector<std::array<int32_t, 3>> spatial;
  spatial.reserve(static_cast<size_t>(rows));
  std::vector<std::array<float, 6>> attrs;
  attrs.reserve(static_cast<size_t>(rows));
  for (int64_t row = 0; row < rows; ++row) {
    const int32_t batch = mesh_common::read_matrix_value<int32_t>(coord_view, row, 0);
    const int32_t x = mesh_common::read_matrix_value<int32_t>(coord_view, row, 1);
    const int32_t y = mesh_common::read_matrix_value<int32_t>(coord_view, row, 2);
    const int32_t z = mesh_common::read_matrix_value<int32_t>(coord_view, row, 3);
    if (batch != 0) {
      throw nb::value_error("texture baking currently supports only batch index 0");
    }
    if (z < 0 || y < 0 || x < 0) {
      throw nb::value_error("texture spatial coordinates must be non-negative");
    }
    if (decode_resolution > 0 && (z >= decode_resolution || y >= decode_resolution || x >= decode_resolution)) {
      throw nb::value_error("texture spatial coordinates must be < decode_resolution");
    }
    max_x = std::max(max_x, x);
    max_y = std::max(max_y, y);
    max_z = std::max(max_z, z);
    spatial.push_back({x, y, z});
    std::array<float, 6> attr{};
    for (int channel = 0; channel < 6; ++channel) {
      attr[static_cast<size_t>(channel)] = mesh_common::read_matrix_value<float>(attr_view, row, channel);
      if (!std::isfinite(attr[static_cast<size_t>(channel)])) {
        throw nb::value_error("texture attributes must contain only finite values");
      }
    }
    attrs.push_back(attr);
  }

  *grid_z = decode_resolution > 0 ? static_cast<int32_t>(decode_resolution) : max_z + 1;
  *grid_y = decode_resolution > 0 ? static_cast<int32_t>(decode_resolution) : max_y + 1;
  *grid_x = decode_resolution > 0 ? static_cast<int32_t>(decode_resolution) : max_x + 1;
  if (*grid_z <= 0 || *grid_y <= 0 || *grid_x <= 0) {
    throw nb::value_error("texture grid shape must be positive");
  }
  if (!std::isfinite(*resolved_voxel_size)) {
    *resolved_voxel_size = 1.0f / static_cast<float>(decode_resolution > 0 ? decode_resolution : std::max({*grid_z, *grid_y, *grid_x}));
  }
  if (*resolved_voxel_size <= 0.0f) {
    throw nb::value_error("voxel_size must be positive");
  }

  const uint64_t stride_y = static_cast<uint64_t>(*grid_x);
  const uint64_t stride_z = checked_mul(static_cast<uint64_t>(*grid_y), stride_y, "texture grid stride");
  std::vector<VoxelRecord> records;
  records.reserve(static_cast<size_t>(rows));
  for (size_t row = 0; row < spatial.size(); ++row) {
    const auto coord = spatial[row];
    const uint64_t key = static_cast<uint64_t>(coord[2]) * stride_z
        + static_cast<uint64_t>(coord[1]) * stride_y
        + static_cast<uint64_t>(coord[0]);
    records.push_back(VoxelRecord{key, attrs[row]});
  }
  std::sort(records.begin(), records.end(), [](const VoxelRecord &left, const VoxelRecord &right) {
    return left.key < right.key;
  });
  for (size_t row = 1; row < records.size(); ++row) {
    if (records[row - 1].key == records[row].key) {
      throw nb::value_error("texture coordinates must be unique");
    }
  }
  return records;
}

bool has_source_projection_inputs(nb::object source_vertices, nb::object source_faces) {
  const bool vertices_none = source_vertices.ptr() == Py_None;
  const bool faces_none = source_faces.ptr() == Py_None;
  if (vertices_none != faces_none) {
    throw nb::value_error("source_vertices and source_faces must either both be provided or both be None");
  }
  return !vertices_none;
}

int64_t find_voxel_record(const std::vector<VoxelRecord> &records, uint64_t key) {
  size_t left = 0;
  size_t right = records.size();
  while (left < right) {
    const size_t mid = left + ((right - left) >> 1);
    if (records[mid].key < key) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  if (left < records.size() && records[left].key == key) {
    return static_cast<int64_t>(left);
  }
  return -1;
}

bool trilinear_sample_attributes(
    const std::vector<VoxelRecord> &records,
    const std::array<float, 3> &position,
    const std::array<float, 3> &origin,
    float voxel_size,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    std::array<float, 6> *sampled,
    bool *missing_corner,
    bool *out_of_grid_corner) {
  sampled->fill(0.0f);
  *missing_corner = false;
  *out_of_grid_corner = false;
  if (voxel_size <= 0.0f || records.empty()) {
    *missing_corner = true;
    return false;
  }

  const double gx = (static_cast<double>(position[0]) - static_cast<double>(origin[0])) / static_cast<double>(voxel_size);
  const double gy = (static_cast<double>(position[1]) - static_cast<double>(origin[1])) / static_cast<double>(voxel_size);
  const double gz = (static_cast<double>(position[2]) - static_cast<double>(origin[2])) / static_cast<double>(voxel_size);
  if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) {
    *out_of_grid_corner = true;
    return false;
  }
  const int64_t base_x = static_cast<int64_t>(std::floor(gx));
  const int64_t base_y = static_cast<int64_t>(std::floor(gy));
  const int64_t base_z = static_cast<int64_t>(std::floor(gz));
  const double fx = gx - static_cast<double>(base_x);
  const double fy = gy - static_cast<double>(base_y);
  const double fz = gz - static_cast<double>(base_z);
  const uint64_t stride_y = static_cast<uint64_t>(grid_x);
  const uint64_t stride_z = checked_mul(static_cast<uint64_t>(grid_y), stride_y, "texture grid stride");
  double present_weight = 0.0;
  constexpr double eps = 1e-6;
  for (int oz = 0; oz <= 1; ++oz) {
    const double wz = oz == 1 ? fz : 1.0 - fz;
    for (int oy = 0; oy <= 1; ++oy) {
      const double wy = oy == 1 ? fy : 1.0 - fy;
      for (int ox = 0; ox <= 1; ++ox) {
        const double wx = ox == 1 ? fx : 1.0 - fx;
        const double weight = wx * wy * wz;
        if (weight <= eps) {
          continue;
        }
        const int64_t x = base_x + ox;
        const int64_t y = base_y + oy;
        const int64_t z = base_z + oz;
        if (x < 0 || y < 0 || z < 0 || x >= grid_x || y >= grid_y || z >= grid_z) {
          *out_of_grid_corner = true;
          continue;
        }
        const uint64_t key = static_cast<uint64_t>(z) * stride_z
            + static_cast<uint64_t>(y) * stride_y
            + static_cast<uint64_t>(x);
        const int64_t record_index = find_voxel_record(records, key);
        if (record_index < 0) {
          *missing_corner = true;
          continue;
        }
        const VoxelRecord &record = records[static_cast<size_t>(record_index)];
        for (size_t channel = 0; channel < sampled->size(); ++channel) {
          (*sampled)[channel] += static_cast<float>(weight) * record.attributes[channel];
        }
        present_weight += weight;
      }
    }
  }
  if (present_weight <= eps) {
    return false;
  }
  const float normalizer = static_cast<float>(1.0 / present_weight);
  for (float &value : *sampled) {
    value *= normalizer;
  }
  return true;
}

struct SparseNeighbor {
  int64_t record_index = -1;
  double distance2 = std::numeric_limits<double>::infinity();
};

struct SparseVoxelPoint {
  int32_t z = 0;
  int32_t y = 0;
  int32_t x = 0;
  int64_t record_index = -1;
  uint64_t cell_key = 0;
};

struct SparseVoxelIndex {
  int32_t cell_size = 1;
  int32_t cell_z = 1;
  int32_t cell_y = 1;
  int32_t cell_x = 1;
  std::vector<SparseVoxelPoint> points;
  std::vector<uint64_t> cell_keys;
  std::vector<size_t> cell_offsets;
};

int32_t ceil_div_i32(int32_t value, int32_t divisor) {
  return (value + divisor - 1) / divisor;
}

uint64_t sparse_cell_key(int32_t cell_z, int32_t cell_y, int32_t cell_x, const SparseVoxelIndex &index) {
  return static_cast<uint64_t>(cell_z) * static_cast<uint64_t>(index.cell_y) * static_cast<uint64_t>(index.cell_x)
      + static_cast<uint64_t>(cell_y) * static_cast<uint64_t>(index.cell_x)
      + static_cast<uint64_t>(cell_x);
}

SparseVoxelIndex build_sparse_voxel_index(
    const std::vector<VoxelRecord> &records,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    int64_t fallback_radius) {
  SparseVoxelIndex index;
  index.cell_size = static_cast<int32_t>(std::clamp<int64_t>(fallback_radius, 8, 24));
  index.cell_z = std::max<int32_t>(1, ceil_div_i32(grid_z, index.cell_size));
  index.cell_y = std::max<int32_t>(1, ceil_div_i32(grid_y, index.cell_size));
  index.cell_x = std::max<int32_t>(1, ceil_div_i32(grid_x, index.cell_size));
  index.points.reserve(records.size());
  const uint64_t stride_y = static_cast<uint64_t>(grid_x);
  const uint64_t stride_z = checked_mul(static_cast<uint64_t>(grid_y), stride_y, "texture grid stride");
  for (size_t record_index = 0; record_index < records.size(); ++record_index) {
    const uint64_t key = records[record_index].key;
    const int32_t z = static_cast<int32_t>(key / stride_z);
    const uint64_t rem_z = key - static_cast<uint64_t>(z) * stride_z;
    const int32_t y = static_cast<int32_t>(rem_z / stride_y);
    const int32_t x = static_cast<int32_t>(rem_z - static_cast<uint64_t>(y) * stride_y);
    const int32_t cell_z = std::clamp<int32_t>(z / index.cell_size, 0, index.cell_z - 1);
    const int32_t cell_y = std::clamp<int32_t>(y / index.cell_size, 0, index.cell_y - 1);
    const int32_t cell_x = std::clamp<int32_t>(x / index.cell_size, 0, index.cell_x - 1);
    index.points.push_back(SparseVoxelPoint{
        z,
        y,
        x,
        static_cast<int64_t>(record_index),
        sparse_cell_key(cell_z, cell_y, cell_x, index),
    });
  }
  std::sort(index.points.begin(), index.points.end(), [](const SparseVoxelPoint &left, const SparseVoxelPoint &right) {
    if (left.cell_key == right.cell_key) {
      return left.record_index < right.record_index;
    }
    return left.cell_key < right.cell_key;
  });
  index.cell_offsets.push_back(0);
  for (size_t point_index = 0; point_index < index.points.size(); ++point_index) {
    if (point_index == 0 || index.points[point_index].cell_key != index.points[point_index - 1].cell_key) {
      index.cell_keys.push_back(index.points[point_index].cell_key);
      if (point_index != 0) {
        index.cell_offsets.push_back(point_index);
      }
    }
  }
  index.cell_offsets.push_back(index.points.size());
  return index;
}

void add_sparse_neighbor(
    std::vector<SparseNeighbor> &neighbors,
    int64_t record_index,
    double distance2,
    int64_t k_neighbors) {
  for (const SparseNeighbor &neighbor : neighbors) {
    if (neighbor.record_index == record_index) {
      return;
    }
  }
  if (static_cast<int64_t>(neighbors.size()) < k_neighbors) {
    neighbors.push_back(SparseNeighbor{record_index, distance2});
    return;
  }

  size_t worst_index = 0;
  for (size_t index = 1; index < neighbors.size(); ++index) {
    if (neighbors[index].distance2 > neighbors[worst_index].distance2 ||
        (neighbors[index].distance2 == neighbors[worst_index].distance2 &&
         neighbors[index].record_index > neighbors[worst_index].record_index)) {
      worst_index = index;
    }
  }
  const SparseNeighbor &worst = neighbors[worst_index];
  if (distance2 < worst.distance2 || (distance2 == worst.distance2 && record_index < worst.record_index)) {
    neighbors[worst_index] = SparseNeighbor{record_index, distance2};
  }
}

bool sparse_knn_sample_attributes(
    const std::vector<VoxelRecord> &records,
    const SparseVoxelIndex &index,
    const std::array<float, 3> &position,
    const std::array<float, 3> &origin,
    float voxel_size,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    int64_t fallback_radius,
    int64_t k_neighbors,
    double max_distance_voxels,
    double weight_epsilon_voxels,
    std::array<float, 6> *sampled) {
  sampled->fill(0.0f);
  if (voxel_size <= 0.0f || records.empty() || index.points.empty() || fallback_radius < 0 || k_neighbors <= 0 ||
      max_distance_voxels <= 0.0 || weight_epsilon_voxels <= 0.0) {
    return false;
  }

  // Sparse texture attributes are located at voxel centers. This fallback mirrors
  // the existing Mac-native spatial-hash sampler used when dense pairwise lookup
  // is too expensive.
  const double qx = (static_cast<double>(position[0]) - static_cast<double>(origin[0])) /
          static_cast<double>(voxel_size) -
      0.5;
  const double qy = (static_cast<double>(position[1]) - static_cast<double>(origin[1])) /
          static_cast<double>(voxel_size) -
      0.5;
  const double qz = (static_cast<double>(position[2]) - static_cast<double>(origin[2])) /
          static_cast<double>(voxel_size) -
      0.5;
  if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
    return false;
  }

  const int64_t center_x = static_cast<int64_t>(std::floor(qx + 0.5));
  const int64_t center_y = static_cast<int64_t>(std::floor(qy + 0.5));
  const int64_t center_z = static_cast<int64_t>(std::floor(qz + 0.5));
  const double fractional_x = qx - static_cast<double>(center_x);
  const double fractional_y = qy - static_cast<double>(center_y);
  const double fractional_z = qz - static_cast<double>(center_z);
  std::vector<SparseNeighbor> neighbors;
  neighbors.reserve(static_cast<size_t>(std::min<int64_t>(k_neighbors, 16)));

  const int64_t min_x = std::clamp<int64_t>(center_x - fallback_radius, 0, grid_x - 1);
  const int64_t max_x = std::clamp<int64_t>(center_x + fallback_radius, 0, grid_x - 1);
  const int64_t min_y = std::clamp<int64_t>(center_y - fallback_radius, 0, grid_y - 1);
  const int64_t max_y = std::clamp<int64_t>(center_y + fallback_radius, 0, grid_y - 1);
  const int64_t min_z = std::clamp<int64_t>(center_z - fallback_radius, 0, grid_z - 1);
  const int64_t max_z = std::clamp<int64_t>(center_z + fallback_radius, 0, grid_z - 1);
  const int64_t min_cell_x = min_x / index.cell_size;
  const int64_t max_cell_x = max_x / index.cell_size;
  const int64_t min_cell_y = min_y / index.cell_size;
  const int64_t max_cell_y = max_y / index.cell_size;
  const int64_t min_cell_z = min_z / index.cell_size;
  const int64_t max_cell_z = max_z / index.cell_size;

  for (int64_t cell_z = min_cell_z; cell_z <= max_cell_z; ++cell_z) {
    for (int64_t cell_y = min_cell_y; cell_y <= max_cell_y; ++cell_y) {
      for (int64_t cell_x = min_cell_x; cell_x <= max_cell_x; ++cell_x) {
        const uint64_t key = sparse_cell_key(
            static_cast<int32_t>(cell_z),
            static_cast<int32_t>(cell_y),
            static_cast<int32_t>(cell_x),
            index);
        const auto found = std::lower_bound(index.cell_keys.begin(), index.cell_keys.end(), key);
        if (found == index.cell_keys.end() || *found != key) {
          continue;
        }
        const size_t bucket = static_cast<size_t>(std::distance(index.cell_keys.begin(), found));
        const size_t begin = index.cell_offsets[bucket];
        const size_t end = index.cell_offsets[bucket + 1];
        for (size_t point_index = begin; point_index < end; ++point_index) {
          const SparseVoxelPoint &point = index.points[point_index];
          if (point.x < min_x || point.x > max_x || point.y < min_y || point.y > max_y || point.z < min_z ||
              point.z > max_z) {
            continue;
          }
          const double delta_x = qx - static_cast<double>(point.x);
          const double delta_y = qy - static_cast<double>(point.y);
          const double delta_z = qz - static_cast<double>(point.z);
          const double distance2 = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
          if (distance2 > max_distance_voxels * max_distance_voxels) {
            continue;
          }
          add_sparse_neighbor(neighbors, point.record_index, distance2, k_neighbors);
        }
      }
    }
  }

  if (neighbors.empty()) {
    return false;
  }
  std::sort(neighbors.begin(), neighbors.end(), [](const SparseNeighbor &left, const SparseNeighbor &right) {
    if (left.distance2 == right.distance2) {
      return left.record_index < right.record_index;
    }
    return left.distance2 < right.distance2;
  });
  if (static_cast<int64_t>(neighbors.size()) > k_neighbors) {
    neighbors.resize(static_cast<size_t>(k_neighbors));
  }

  double weight_sum = 0.0;
  for (const SparseNeighbor &neighbor : neighbors) {
    const double weight = 1.0 / (std::sqrt(neighbor.distance2) + weight_epsilon_voxels);
    const VoxelRecord &record = records[static_cast<size_t>(neighbor.record_index)];
    for (size_t channel = 0; channel < sampled->size(); ++channel) {
      (*sampled)[channel] += static_cast<float>(weight * static_cast<double>(record.attributes[channel]));
    }
    weight_sum += weight;
  }
  if (weight_sum <= 1e-12) {
    return false;
  }
  const float normalizer = static_cast<float>(1.0 / weight_sum);
  for (float &value : *sampled) {
    value *= normalizer;
  }
  return true;
}

void write_pbr_texel_cpu(
    const std::array<float, 6> &attributes,
    size_t texel,
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness) {
  auto to_u8 = [](float value) {
    return static_cast<uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
  };
  base_color[texel * 4 + 0] = to_u8(attributes[0]);
  base_color[texel * 4 + 1] = to_u8(attributes[1]);
  base_color[texel * 4 + 2] = to_u8(attributes[2]);
  base_color[texel * 4 + 3] = to_u8(attributes[5]);
  metallic_roughness[texel * 3 + 0] = 0;
  metallic_roughness[texel * 3 + 1] = to_u8(attributes[4]);
  metallic_roughness[texel * 3 + 2] = to_u8(attributes[3]);
}

void clear_pbr_texel_cpu(
    size_t texel,
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness) {
  std::fill(base_color.begin() + static_cast<std::ptrdiff_t>(texel * 4),
            base_color.begin() + static_cast<std::ptrdiff_t>(texel * 4 + 4),
            static_cast<uint8_t>(0));
  metallic_roughness[texel * 3 + 0] = 0;
  metallic_roughness[texel * 3 + 1] = 255;
  metallic_roughness[texel * 3 + 2] = 0;
}

ReferenceSampleStats apply_reference_projection_and_trilinear_sampling(
    const mesh_common::MeshData &source_mesh,
    const std::vector<float> &surface_positions,
    const std::vector<VoxelRecord> &records,
    const std::array<float, 3> &origin,
    float voxel_size,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    int64_t fallback_radius,
    bool fallback_enabled,
    int64_t fallback_neighbors,
    double fallback_max_distance_voxels,
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness,
    std::vector<uint8_t> &coverage) {
  ReferenceSampleStats stats;
  stats.enabled = true;
  stats.source_vertices = static_cast<int64_t>(source_mesh.vertices.size());
  stats.source_faces = static_cast<int64_t>(source_mesh.faces.size());
  TriangleBvh bvh(source_mesh);
  stats.bvh_nodes = bvh.node_count();
  const SparseVoxelIndex sparse_index = build_sparse_voxel_index(records, grid_z, grid_y, grid_x, fallback_radius);
  const size_t texel_count = coverage.size();
  constexpr size_t kProjectionChunkSize = 256;
  std::vector<ReferenceSampleStats> partials((texel_count + kProjectionChunkSize - 1) / kProjectionChunkSize);
  parallel_for(
      texel_count,
      [&](size_t begin, size_t end) {
        ReferenceSampleStats local;
        for (size_t texel = begin; texel < end; ++texel) {
          if (coverage[texel] == 0) {
            continue;
          }
          local.uv_surface_texels += 1;
          const std::array<float, 3> surface_position{
              surface_positions[texel * 3 + 0],
              surface_positions[texel * 3 + 1],
              surface_positions[texel * 3 + 2],
          };
          ClosestPointResult projected = bvh.closest_point(surface_position);
          if (projected.face_index < 0) {
            coverage[texel] = 2;
            clear_pbr_texel_cpu(texel, base_color, metallic_roughness);
            local.trilinear_invalid_texels += 1;
            continue;
          }
          local.projected_texels += 1;
          local.max_projection_distance =
              std::max(local.max_projection_distance, std::sqrt(projected.distance2));
          std::array<float, 6> sampled{};
          bool missing_corner = false;
          bool out_of_grid_corner = false;
          const bool valid = trilinear_sample_attributes(
              records,
              projected.point,
              origin,
              voxel_size,
              grid_z,
              grid_y,
              grid_x,
              &sampled,
              &missing_corner,
              &out_of_grid_corner);
          if (missing_corner) {
            local.trilinear_missing_corner_texels += 1;
          }
          if (out_of_grid_corner) {
            local.trilinear_out_of_grid_corner_texels += 1;
          }
          if (!valid) {
            const bool fallback_valid = fallback_enabled && !out_of_grid_corner &&
                sparse_knn_sample_attributes(
                    records,
                    sparse_index,
                    projected.point,
                    origin,
                    voxel_size,
                    grid_z,
                    grid_y,
                    grid_x,
                    fallback_radius,
                    fallback_neighbors,
                    fallback_max_distance_voxels,
                    kSourceProjectionFallbackWeightEpsilonVoxels,
                    &sampled);
            if (fallback_valid) {
              coverage[texel] = 4;
              write_pbr_texel_cpu(sampled, texel, base_color, metallic_roughness);
              local.nearest_fallback_sampled_texels += 1;
              continue;
            }
            local.nearest_fallback_missing_texels += 1;
            coverage[texel] = out_of_grid_corner ? 3 : 2;
            clear_pbr_texel_cpu(texel, base_color, metallic_roughness);
            local.trilinear_invalid_texels += 1;
            continue;
          }
          coverage[texel] = 1;
          write_pbr_texel_cpu(sampled, texel, base_color, metallic_roughness);
          local.trilinear_sampled_texels += 1;
        }
        partials[begin / kProjectionChunkSize] = local;
      },
      2048,
      kProjectionChunkSize);
  for (const auto &partial : partials) {
    stats.uv_surface_texels += partial.uv_surface_texels;
    stats.projected_texels += partial.projected_texels;
    stats.trilinear_sampled_texels += partial.trilinear_sampled_texels;
    stats.trilinear_missing_corner_texels += partial.trilinear_missing_corner_texels;
    stats.trilinear_out_of_grid_corner_texels += partial.trilinear_out_of_grid_corner_texels;
    stats.trilinear_invalid_texels += partial.trilinear_invalid_texels;
    stats.nearest_fallback_sampled_texels += partial.nearest_fallback_sampled_texels;
    stats.nearest_fallback_missing_texels += partial.nearest_fallback_missing_texels;
    stats.max_projection_distance = std::max(stats.max_projection_distance, partial.max_projection_distance);
  }
  stats.cpu_workers = static_cast<int64_t>(native_worker_count(texel_count));
  return stats;
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, const void *data, size_t bytes, NSString *label) {
  id<MTLBuffer> buffer = [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
  if (buffer == nil) {
    throw std::runtime_error("Metal buffer allocation failed for " + std::string([label UTF8String]));
  }
  [buffer setLabel:label];
  return buffer;
}

id<MTLBuffer> make_output_buffer(id<MTLDevice> device, size_t bytes, NSString *label) {
  id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (buffer == nil) {
    throw std::runtime_error("Metal output buffer allocation failed for " + std::string([label UTF8String]));
  }
  std::memset([buffer contents], 0, bytes);
  [buffer setLabel:label];
  return buffer;
}

int64_t dilate_missing_surface_texels(
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness,
    std::vector<uint8_t> &coverage,
    int64_t texture_size,
    int64_t max_passes,
    int64_t *passes_run) {
  const size_t side = checked_size(static_cast<uint64_t>(texture_size), "texture dilation side");
  int64_t total_filled = 0;
  *passes_run = 0;
  for (int64_t pass = 0; pass < max_passes; ++pass) {
    std::vector<uint8_t> next_base = base_color;
    std::vector<uint8_t> next_mr = metallic_roughness;
    std::vector<uint8_t> next_coverage = coverage;
    int64_t pass_filled = 0;
    for (size_t y = 0; y < side; ++y) {
      for (size_t x = 0; x < side; ++x) {
        const size_t texel = y * side + x;
        if (coverage[texel] != 2 && coverage[texel] != 3) {
          continue;
        }
        std::array<int64_t, 4> base_sum{0, 0, 0, 0};
        std::array<int64_t, 3> mr_sum{0, 0, 0};
        int64_t neighbor_count = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          const int64_t sy = static_cast<int64_t>(y) + dy;
          if (sy < 0 || sy >= texture_size) {
            continue;
          }
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const int64_t sx = static_cast<int64_t>(x) + dx;
            if (sx < 0 || sx >= texture_size) {
              continue;
            }
            const size_t neighbor = static_cast<size_t>(sy) * side + static_cast<size_t>(sx);
            if (coverage[neighbor] == 1 || coverage[neighbor] == 4) {
              const size_t src_base = neighbor * 4;
              base_sum[0] += base_color[src_base + 0];
              base_sum[1] += base_color[src_base + 1];
              base_sum[2] += base_color[src_base + 2];
              base_sum[3] += base_color[src_base + 3];
              const size_t src_mr = neighbor * 3;
              mr_sum[0] += metallic_roughness[src_mr + 0];
              mr_sum[1] += metallic_roughness[src_mr + 1];
              mr_sum[2] += metallic_roughness[src_mr + 2];
              neighbor_count += 1;
            }
          }
        }
        if (neighbor_count == 0) {
          continue;
        }
        const size_t dst_base = texel * 4;
        next_base[dst_base + 0] = static_cast<uint8_t>((base_sum[0] + neighbor_count / 2) / neighbor_count);
        next_base[dst_base + 1] = static_cast<uint8_t>((base_sum[1] + neighbor_count / 2) / neighbor_count);
        next_base[dst_base + 2] = static_cast<uint8_t>((base_sum[2] + neighbor_count / 2) / neighbor_count);
        next_base[dst_base + 3] = static_cast<uint8_t>((base_sum[3] + neighbor_count / 2) / neighbor_count);
        const size_t dst_mr = texel * 3;
        next_mr[dst_mr + 0] = static_cast<uint8_t>((mr_sum[0] + neighbor_count / 2) / neighbor_count);
        next_mr[dst_mr + 1] = static_cast<uint8_t>((mr_sum[1] + neighbor_count / 2) / neighbor_count);
        next_mr[dst_mr + 2] = static_cast<uint8_t>((mr_sum[2] + neighbor_count / 2) / neighbor_count);
        next_coverage[texel] = 4;
        pass_filled += 1;
      }
    }
    if (pass_filled == 0) {
      break;
    }
    base_color.swap(next_base);
    metallic_roughness.swap(next_mr);
    coverage.swap(next_coverage);
    total_filled += pass_filled;
    *passes_run = pass + 1;
  }
  return total_filled;
}

int64_t fill_remaining_surface_texels(
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness,
    std::vector<uint8_t> &coverage,
    int64_t texture_size,
    int64_t *seed_count,
    int64_t *cross_gap_prevented_count) {
  const size_t side = checked_size(static_cast<uint64_t>(texture_size), "texture surface-fill side");
  const size_t pixel_count = checked_size(
      checked_mul(static_cast<uint64_t>(texture_size), static_cast<uint64_t>(texture_size), "texture surface-fill pixels"),
      "texture surface-fill pixels");
  constexpr uint32_t unvisited = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> nearest_source(pixel_count, unvisited);
  std::vector<uint32_t> queue;
  queue.reserve(pixel_count);
  *seed_count = 0;
  *cross_gap_prevented_count = 0;

  for (size_t texel = 0; texel < pixel_count; ++texel) {
    if (coverage[texel] != 1 && coverage[texel] != 4) {
      continue;
    }
    if (base_color[texel * 4 + 3] == 0) {
      continue;
    }
    const uint32_t texel_index = checked_u32(static_cast<uint64_t>(texel), "texture surface-fill queue index");
    nearest_source[texel] = texel_index;
    queue.push_back(texel_index);
  }
  *seed_count = static_cast<int64_t>(queue.size());

  int64_t filled = 0;
  size_t head = 0;
  while (head < queue.size()) {
    const size_t source = static_cast<size_t>(queue[head++]);
    const size_t source_x = source % side;
    const size_t source_y = source / side;
    for (int dy = -1; dy <= 1; ++dy) {
      const int64_t y = static_cast<int64_t>(source_y) + dy;
      if (y < 0 || y >= texture_size) {
        continue;
      }
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) {
          continue;
        }
        const int64_t x = static_cast<int64_t>(source_x) + dx;
        if (x < 0 || x >= texture_size) {
          continue;
        }
        const size_t target = static_cast<size_t>(y) * side + static_cast<size_t>(x);
        if (nearest_source[target] != unvisited) {
          continue;
        }
        if (coverage[target] == 0) {
          *cross_gap_prevented_count += 1;
          continue;
        }
        const uint32_t fill_source = nearest_source[source];
        nearest_source[target] = fill_source;
        if (coverage[target] == 2 || coverage[target] == 3) {
          const size_t target_base = target * 4;
          const size_t source_base = static_cast<size_t>(fill_source) * 4;
          base_color[target_base + 0] = base_color[source_base + 0];
          base_color[target_base + 1] = base_color[source_base + 1];
          base_color[target_base + 2] = base_color[source_base + 2];
          base_color[target_base + 3] = base_color[source_base + 3];
          const size_t target_mr = target * 3;
          const size_t source_mr = static_cast<size_t>(fill_source) * 3;
          metallic_roughness[target_mr + 0] = metallic_roughness[source_mr + 0];
          metallic_roughness[target_mr + 1] = metallic_roughness[source_mr + 1];
          metallic_roughness[target_mr + 2] = metallic_roughness[source_mr + 2];
          coverage[target] = 5;
          filled += 1;
        }
        queue.push_back(checked_u32(static_cast<uint64_t>(target), "texture surface-fill queue index"));
      }
    }
  }
  return filled;
}

int64_t fill_no_face_gutter_texels(
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness,
    const std::vector<uint8_t> &coverage,
    int64_t texture_size,
    int64_t max_passes,
    int64_t *passes_run) {
  const size_t side = checked_size(static_cast<uint64_t>(texture_size), "texture gutter-fill side");
  int64_t total_filled = 0;
  *passes_run = 0;
  for (int64_t pass = 0; pass < max_passes; ++pass) {
    std::vector<uint8_t> next_base = base_color;
    std::vector<uint8_t> next_mr = metallic_roughness;
    int64_t pass_filled = 0;
    for (size_t y = 0; y < side; ++y) {
      for (size_t x = 0; x < side; ++x) {
        const size_t texel = y * side + x;
        if (coverage[texel] != 0) {
          continue;
        }
        const size_t dst_base = texel * 4;
        if (base_color[dst_base + 0] != 0 || base_color[dst_base + 1] != 0 || base_color[dst_base + 2] != 0) {
          continue;
        }
        bool found = false;
        size_t source = 0;
        for (int dy = -1; dy <= 1 && !found; ++dy) {
          const int64_t sy = static_cast<int64_t>(y) + dy;
          if (sy < 0 || sy >= texture_size) {
            continue;
          }
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const int64_t sx = static_cast<int64_t>(x) + dx;
            if (sx < 0 || sx >= texture_size) {
              continue;
            }
            const size_t neighbor = static_cast<size_t>(sy) * side + static_cast<size_t>(sx);
            const size_t src_base = neighbor * 4;
            if (base_color[src_base + 0] == 0 && base_color[src_base + 1] == 0 &&
                base_color[src_base + 2] == 0 && base_color[src_base + 3] == 0) {
              continue;
            }
            source = neighbor;
            found = true;
            break;
          }
        }
        if (!found) {
          continue;
        }
        const size_t src_base = source * 4;
        next_base[dst_base + 0] = base_color[src_base + 0];
        next_base[dst_base + 1] = base_color[src_base + 1];
        next_base[dst_base + 2] = base_color[src_base + 2];
        next_base[dst_base + 3] = base_color[src_base + 3];
        const size_t dst_mr = texel * 3;
        const size_t src_mr = source * 3;
        next_mr[dst_mr + 0] = metallic_roughness[src_mr + 0];
        next_mr[dst_mr + 1] = metallic_roughness[src_mr + 1];
        next_mr[dst_mr + 2] = metallic_roughness[src_mr + 2];
        pass_filled += 1;
      }
    }
    if (pass_filled == 0) {
      break;
    }
    base_color.swap(next_base);
    metallic_roughness.swap(next_mr);
    total_filled += pass_filled;
    *passes_run = pass + 1;
  }
  return total_filled;
}

int64_t fill_render_padding_texels(
    std::vector<uint8_t> &base_color,
    std::vector<uint8_t> &metallic_roughness,
    int64_t texture_size,
    int64_t *seed_count) {
  const size_t side = checked_size(static_cast<uint64_t>(texture_size), "texture render-padding side");
  const size_t pixel_count = checked_size(
      checked_mul(static_cast<uint64_t>(texture_size), static_cast<uint64_t>(texture_size), "texture render-padding pixels"),
      "texture render-padding pixels");
  constexpr uint32_t unvisited = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> nearest_source(pixel_count, unvisited);
  std::vector<uint32_t> queue;
  queue.reserve(pixel_count);
  *seed_count = 0;

  for (size_t texel = 0; texel < pixel_count; ++texel) {
    const size_t base = texel * 4;
    if (base_color[base + 3] == 0) {
      continue;
    }
    const uint32_t texel_index = checked_u32(static_cast<uint64_t>(texel), "texture render-padding queue index");
    nearest_source[texel] = texel_index;
    queue.push_back(texel_index);
  }
  *seed_count = static_cast<int64_t>(queue.size());
  if (queue.empty()) {
    return 0;
  }

  int64_t filled = 0;
  size_t head = 0;
  while (head < queue.size()) {
    const size_t source = static_cast<size_t>(queue[head++]);
    const size_t source_x = source % side;
    const size_t source_y = source / side;
    for (int dy = -1; dy <= 1; ++dy) {
      const int64_t y = static_cast<int64_t>(source_y) + dy;
      if (y < 0 || y >= texture_size) {
        continue;
      }
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) {
          continue;
        }
        const int64_t x = static_cast<int64_t>(source_x) + dx;
        if (x < 0 || x >= texture_size) {
          continue;
        }
        const size_t target = static_cast<size_t>(y) * side + static_cast<size_t>(x);
        if (nearest_source[target] != unvisited) {
          continue;
        }
        const uint32_t fill_source = nearest_source[source];
        nearest_source[target] = fill_source;
        const size_t target_base = target * 4;
        if (base_color[target_base + 3] == 0) {
          const size_t source_base = static_cast<size_t>(fill_source) * 4;
          base_color[target_base + 0] = base_color[source_base + 0];
          base_color[target_base + 1] = base_color[source_base + 1];
          base_color[target_base + 2] = base_color[source_base + 2];
          base_color[target_base + 3] = base_color[source_base + 3];
          const size_t target_mr = target * 3;
          const size_t source_mr = static_cast<size_t>(fill_source) * 3;
          metallic_roughness[target_mr + 0] = metallic_roughness[source_mr + 0];
          metallic_roughness[target_mr + 1] = metallic_roughness[source_mr + 1];
          metallic_roughness[target_mr + 2] = metallic_roughness[source_mr + 2];
          filled += 1;
        }
        queue.push_back(checked_u32(static_cast<uint64_t>(target), "texture render-padding queue index"));
      }
    }
  }
  return filled;
}

int64_t resolve_dilation_max_passes(int64_t texture_size, int64_t atlas_cols, int64_t atlas_rows) {
  if (atlas_cols <= 0 || atlas_rows <= 0) {
    return 8;
  }
  const int64_t atlas_side = std::max<int64_t>(atlas_cols, atlas_rows);
  const double tile_pixels = static_cast<double>(texture_size) / static_cast<double>(std::max<int64_t>(1, atlas_side));
  const int64_t high_res_floor = static_cast<int64_t>(std::ceil(static_cast<double>(texture_size) / 160.0));
  const int64_t passes = static_cast<int64_t>(std::ceil(tile_pixels * 2.0));
  return std::clamp<int64_t>(std::max<int64_t>(passes, high_res_floor), 8, 64);
}

int64_t resolve_fallback_radius(int64_t texture_size, int64_t atlas_cols, int64_t atlas_rows) {
  if (atlas_cols <= 0 || atlas_rows <= 0) {
    return 12;
  }
  const int64_t atlas_side = std::max<int64_t>(atlas_cols, atlas_rows);
  const double tile_pixels = static_cast<double>(texture_size) / static_cast<double>(std::max<int64_t>(1, atlas_side));
  const int64_t high_res_floor = static_cast<int64_t>(std::ceil(static_cast<double>(texture_size) / 171.0));
  const int64_t radius = static_cast<int64_t>(std::ceil(tile_pixels * 2.0));
  return std::clamp<int64_t>(std::max<int64_t>(radius, high_res_floor), 12, 24);
}

}  // namespace

bool metal_device_available() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device != nil;
  }
}

std::string metal_device_name() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      return "unavailable";
    }
    NSString *name = [device name];
    if (name == nil) {
      return "unknown";
    }
    return std::string([name UTF8String]);
  }
}

nb::dict bake_pbr_texture_metal(
    nb::object vertices_object,
    nb::object faces_object,
    nb::object uvs_object,
    nb::object texture_coordinates,
    nb::object texture_attributes,
    int64_t texture_size,
    nb::object origin_object,
    double voxel_size,
    int64_t decode_resolution,
    int64_t atlas_cols,
    int64_t atlas_rows,
    int64_t atlas_faces_per_tile,
    double tile_padding,
    int64_t max_texture_pixels,
    nb::object source_vertices,
    nb::object source_faces,
    std::string source_projection_fallback_mode,
    int64_t source_projection_fallback_neighbors,
    double source_projection_fallback_max_distance_voxels,
    bool render_padding,
    bool surface_fill,
    bool expose_raw_postprocess_inputs,
    bool apply_legacy_postprocess) {
  if (texture_size <= 0) {
    throw nb::value_error("texture_size must be positive");
  }
  if (texture_size > kMaxTextureDimension) {
    throw nb::value_error("texture_size exceeds mlx-spatial SpatialKit Metal texture dimension guard");
  }
  if (max_texture_pixels <= 0) {
    throw nb::value_error("max_texture_pixels must be positive");
  }
  const uint64_t pixel_count = checked_mul(static_cast<uint64_t>(texture_size), static_cast<uint64_t>(texture_size), "texture");
  const uint64_t pixel_guard = static_cast<uint64_t>(max_texture_pixels);
  if (pixel_count > pixel_guard) {
    std::ostringstream message;
    message << "texture bake would allocate " << pixel_count << " pixels, above guard " << pixel_guard;
    throw nb::value_error(message.str().c_str());
  }
  if (atlas_cols < 0 || atlas_rows < 0) {
    throw nb::value_error("atlas_cols and atlas_rows must be non-negative");
  }
  if (atlas_faces_per_tile < 0) {
    throw nb::value_error("atlas_faces_per_tile must be non-negative");
  }
  if ((atlas_cols > 0 || atlas_rows > 0) && atlas_faces_per_tile <= 0) {
    throw nb::value_error("atlas_faces_per_tile must be positive when atlas dimensions are provided");
  }
  if (tile_padding < 0.0 || tile_padding >= 0.45) {
    throw nb::value_error("tile_padding must be in [0, 0.45)");
  }
  if (source_projection_fallback_mode != "knn" && source_projection_fallback_mode != "disabled") {
    throw nb::value_error("source_projection_fallback_mode must be 'knn' or 'disabled'");
  }
  if (source_projection_fallback_neighbors <= 0) {
    throw nb::value_error("source_projection_fallback_neighbors must be positive");
  }
  if (!std::isfinite(source_projection_fallback_max_distance_voxels) ||
      source_projection_fallback_max_distance_voxels <= 0.0) {
    throw nb::value_error("source_projection_fallback_max_distance_voxels must be positive");
  }

  mesh_common::MeshData mesh = mesh_common::load_mesh(vertices_object, faces_object);
  if (mesh.faces.empty()) {
    throw nb::value_error("texture bake requires at least one face");
  }
  const bool source_projection_enabled = has_source_projection_inputs(source_vertices, source_faces);
  const bool source_projection_fallback_enabled =
      source_projection_enabled && source_projection_fallback_mode == "knn";
  mesh_common::MeshData source_mesh;
  if (source_projection_enabled) {
    source_mesh = mesh_common::load_mesh(source_vertices, source_faces);
    if (source_mesh.faces.empty()) {
      throw nb::value_error("source projection mesh requires at least one face");
    }
  }
  std::vector<float> vertices = flatten_vertices(mesh);
  std::vector<int32_t> faces = flatten_faces_i32(mesh);
  std::vector<float> uvs = load_uvs_flat(uvs_object, static_cast<int64_t>(mesh.vertices.size()));
  const bool use_uv_bins = atlas_cols == 0 && atlas_rows == 0;
  UvBins uv_bins = build_uv_bins(mesh, uvs, texture_size, use_uv_bins);
  std::array<float, 3> origin = parse_origin(origin_object);
  float resolved_voxel_size = std::isfinite(voxel_size) ? static_cast<float>(voxel_size) : std::numeric_limits<float>::quiet_NaN();
  int32_t grid_z = 0;
  int32_t grid_y = 0;
  int32_t grid_x = 0;
  std::vector<VoxelRecord> records = load_voxels(
      texture_coordinates,
      texture_attributes,
      decode_resolution,
      &resolved_voxel_size,
      &grid_z,
      &grid_y,
      &grid_x);
  nb::gil_scoped_release native_release;

  const uint64_t stride_x = 1;
  const uint64_t stride_y = static_cast<uint64_t>(grid_x);
  const uint64_t stride_z = checked_mul(static_cast<uint64_t>(grid_y), stride_y, "texture grid stride");
  std::vector<uint64_t> keys;
  std::vector<float> attributes;
  keys.reserve(records.size());
  attributes.reserve(records.size() * 6);
  for (const auto &record : records) {
    keys.push_back(record.key);
    for (float value : record.attributes) {
      attributes.push_back(value);
    }
  }

  checked_u32(vertices.size(), "vertex buffer");
  checked_u32(faces.size(), "face buffer");
  checked_u32(uvs.size(), "uv buffer");
  checked_u32(uv_bins.offsets.size(), "UV bin offset buffer");
  checked_u32(uv_bins.faces.size(), "UV bin face buffer");
  checked_u32(keys.size(), "voxel key buffer");
  checked_u32(attributes.size(), "voxel attribute buffer");
  checked_u32(pixel_count, "texture pixel count");
  const size_t base_bytes = checked_size(checked_mul(pixel_count, 4, "base color output"), "base color output");
  const size_t mr_bytes = checked_size(checked_mul(pixel_count, 3, "metallic roughness output"), "metallic roughness output");
  const size_t coverage_bytes = checked_size(pixel_count, "coverage output");
  const size_t surface_position_bytes = checked_size(
      checked_mul(pixel_count, 3 * sizeof(float), "surface position output"),
      "surface position output");

  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      throw std::runtime_error("Metal device unavailable for mlx-spatial SpatialKit texture bake");
    }

    NSError *error = nil;
    id<MTLLibrary> library = load_texture_bake_library(device);
    id<MTLFunction> function = [library newFunctionWithName:@"mlx_spatialkit_bake_pbr_texture"];
    if (function == nil) {
      throw std::runtime_error("failed to load mlx_spatialkit_bake_pbr_texture Metal function");
    }
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
      throw metal_error("failed to create mlx-spatial SpatialKit texture bake Metal pipeline", error);
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
      throw std::runtime_error("failed to create mlx-spatial SpatialKit Metal command queue");
    }

    const int64_t fallback_radius = resolve_fallback_radius(texture_size, atlas_cols, atlas_rows);
    BakeConfig config{
        checked_u32(static_cast<uint64_t>(texture_size), "texture_size"),
        checked_u32(mesh.faces.size(), "face count"),
        checked_u32(records.size(), "voxel count"),
        checked_u32(static_cast<uint64_t>(atlas_cols), "atlas_cols"),
        checked_u32(static_cast<uint64_t>(atlas_rows), "atlas_rows"),
        checked_u32(static_cast<uint64_t>(atlas_faces_per_tile), "atlas_faces_per_tile"),
        static_cast<float>(tile_padding),
        origin[0],
        origin[1],
        origin[2],
        resolved_voxel_size,
        stride_z,
        stride_y,
        stride_x,
        grid_z,
        grid_y,
        grid_x,
        checked_u32(static_cast<uint64_t>(fallback_radius), "fallback_radius"),
        uv_bins.cols,
        uv_bins.rows,
    };

    id<MTLBuffer> vertex_buffer = make_buffer(device, vertices.data(), vertices.size() * sizeof(float), @"mlx-spatial SpatialKit vertices");
    id<MTLBuffer> face_buffer = make_buffer(device, faces.data(), faces.size() * sizeof(int32_t), @"mlx-spatial SpatialKit faces");
    id<MTLBuffer> uv_buffer = make_buffer(device, uvs.data(), uvs.size() * sizeof(float), @"mlx-spatial SpatialKit uvs");
    id<MTLBuffer> key_buffer = make_buffer(device, keys.data(), keys.size() * sizeof(uint64_t), @"mlx-spatial SpatialKit voxel keys");
    id<MTLBuffer> attr_buffer = make_buffer(device, attributes.data(), attributes.size() * sizeof(float), @"mlx-spatial SpatialKit voxel attributes");
    id<MTLBuffer> config_buffer = make_buffer(device, &config, sizeof(BakeConfig), @"mlx-spatial SpatialKit bake config");
    id<MTLBuffer> base_buffer = make_output_buffer(device, base_bytes, @"mlx-spatial SpatialKit base color");
    id<MTLBuffer> mr_buffer = make_output_buffer(device, mr_bytes, @"mlx-spatial SpatialKit metallic roughness");
    id<MTLBuffer> coverage_buffer = make_output_buffer(device, coverage_bytes, @"mlx-spatial SpatialKit coverage");
    id<MTLBuffer> surface_position_buffer =
        make_output_buffer(device, surface_position_bytes, @"mlx-spatial SpatialKit UV surface positions");
    id<MTLBuffer> uv_bin_offsets_buffer = make_buffer(
        device,
        uv_bins.offsets.data(),
        uv_bins.offsets.size() * sizeof(uint32_t),
        @"mlx-spatial SpatialKit UV bin offsets");
    id<MTLBuffer> uv_bin_faces_buffer = make_buffer(
        device,
        uv_bins.faces.data(),
        uv_bins.faces.size() * sizeof(int32_t),
        @"mlx-spatial SpatialKit UV bin faces");

    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    if (command_buffer == nil) {
      throw std::runtime_error("failed to create mlx-spatial SpatialKit Metal command buffer");
    }
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (encoder == nil) {
      throw std::runtime_error("failed to create mlx-spatial SpatialKit Metal command encoder");
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:vertex_buffer offset:0 atIndex:0];
    [encoder setBuffer:face_buffer offset:0 atIndex:1];
    [encoder setBuffer:uv_buffer offset:0 atIndex:2];
    [encoder setBuffer:key_buffer offset:0 atIndex:3];
    [encoder setBuffer:attr_buffer offset:0 atIndex:4];
    [encoder setBuffer:config_buffer offset:0 atIndex:5];
    [encoder setBuffer:base_buffer offset:0 atIndex:6];
    [encoder setBuffer:mr_buffer offset:0 atIndex:7];
    [encoder setBuffer:coverage_buffer offset:0 atIndex:8];
    [encoder setBuffer:uv_bin_offsets_buffer offset:0 atIndex:9];
    [encoder setBuffer:uv_bin_faces_buffer offset:0 atIndex:10];
    [encoder setBuffer:surface_position_buffer offset:0 atIndex:11];
    const NSUInteger thread_width = std::min<NSUInteger>(16, [pipeline threadExecutionWidth]);
    const NSUInteger thread_height = std::max<NSUInteger>(1, std::min<NSUInteger>(16, [pipeline maxTotalThreadsPerThreadgroup] / thread_width));
    MTLSize threads_per_group = MTLSizeMake(thread_width, thread_height, 1);
    MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(texture_size), static_cast<NSUInteger>(texture_size), 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threads_per_group];
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if ([command_buffer error] != nil) {
      throw metal_error("mlx-spatial SpatialKit Metal texture bake command failed", [command_buffer error]);
    }

    const auto *base_ptr = static_cast<const uint8_t *>([base_buffer contents]);
    const auto *mr_ptr = static_cast<const uint8_t *>([mr_buffer contents]);
    const auto *coverage_ptr = static_cast<const uint8_t *>([coverage_buffer contents]);
    const auto *surface_position_ptr = static_cast<const float *>([surface_position_buffer contents]);
    std::vector<uint8_t> base_color(base_ptr, base_ptr + base_bytes);
    std::vector<uint8_t> metallic_roughness(mr_ptr, mr_ptr + mr_bytes);
    std::vector<uint8_t> coverage(coverage_ptr, coverage_ptr + coverage_bytes);
    const uint64_t surface_position_float_count = checked_mul(pixel_count, 3, "surface position float count");
    std::vector<float> surface_positions(
        surface_position_ptr,
        surface_position_ptr + checked_size(surface_position_float_count, "surface position floats"));

    ReferenceSampleStats reference_sample_stats;
    if (source_projection_enabled) {
      reference_sample_stats = apply_reference_projection_and_trilinear_sampling(
          source_mesh,
          surface_positions,
          records,
          origin,
          resolved_voxel_size,
          grid_z,
          grid_y,
          grid_x,
          fallback_radius,
          source_projection_fallback_enabled,
          source_projection_fallback_neighbors,
          source_projection_fallback_max_distance_voxels,
          base_color,
          metallic_roughness,
          coverage);
    }

    int64_t exact_missing_before_fill = 0;
    for (uint8_t value : coverage) {
      if (value == 2 || value == 4) {
        exact_missing_before_fill += 1;
      }
    }

    // Slice-2 raw contract freeze (Codex P0-1): snapshot the channels and
    // coverage status produced by sampling + reference trilinear + KNN fallback,
    // BEFORE any dilation / surface-fill / gutter / render-padding mutates them.
    // This is the exact pre-postprocess input the reference (cv2 INPAINT_TELEA)
    // and our native Telea must both inpaint against, so oracle parity is
    // anchored to the true contract rather than a post-mutation mask.
    std::vector<uint8_t> raw_base_color;
    std::vector<uint8_t> raw_metallic_roughness;
    std::vector<uint8_t> raw_coverage;
    if (expose_raw_postprocess_inputs) {
      raw_base_color = base_color;
      raw_metallic_roughness = metallic_roughness;
      raw_coverage = coverage;
    }

    // Legacy dilation/surface-fill/gutter/render-padding postprocess. Skipped
    // whole when apply_legacy_postprocess is false (the Slice-3 reference Telea
    // path runs its own postprocess over the raw channels in Python), leaving the
    // channels + coverage raw and all legacy fill counters honestly zero.
    int64_t dilation_passes = 0;
    const int64_t dilation_max_passes = resolve_dilation_max_passes(texture_size, atlas_cols, atlas_rows);
    int64_t dilation_filled = 0;
    int64_t surface_fill_seed_texels = 0;
    int64_t surface_fill_cross_gap_prevented = 0;
    int64_t surface_filled = 0;
    constexpr int64_t gutter_fill_max_passes = 4;
    int64_t gutter_fill_passes = 0;
    int64_t gutter_filled = 0;
    int64_t render_padding_seed_texels = 0;
    int64_t render_padding_filled = 0;
    if (apply_legacy_postprocess) {
      dilation_filled = dilate_missing_surface_texels(
          base_color,
          metallic_roughness,
          coverage,
          texture_size,
          dilation_max_passes,
          &dilation_passes);
      if (surface_fill) {
        surface_filled = fill_remaining_surface_texels(
            base_color,
            metallic_roughness,
            coverage,
            texture_size,
            &surface_fill_seed_texels,
            &surface_fill_cross_gap_prevented);
      }
      gutter_filled = fill_no_face_gutter_texels(
          base_color,
          metallic_roughness,
          coverage,
          texture_size,
          gutter_fill_max_passes,
          &gutter_fill_passes);
      if (render_padding) {
        render_padding_filled = fill_render_padding_texels(
            base_color,
            metallic_roughness,
            texture_size,
            &render_padding_seed_texels);
      }
    }

    int64_t no_face = 0;
    int64_t sampled = 0;
    int64_t fallback_filled = 0;
    int64_t surface_filled_count = 0;
    int64_t missing = 0;
    int64_t out_of_grid = 0;
    for (uint8_t value : coverage) {
      if (value == 0) {
        no_face += 1;
      } else if (value == 1) {
        sampled += 1;
      } else if (value == 2) {
        missing += 1;
      } else if (value == 3) {
        out_of_grid += 1;
      } else if (value == 4) {
        fallback_filled += 1;
      } else if (value == 5) {
        surface_filled_count += 1;
      }
    }
    int64_t visible_base_color = 0;
    int64_t render_visible_base_color = 0;
    int64_t nonzero_rgb = 0;
    for (uint64_t pixel = 0; pixel < pixel_count; ++pixel) {
      const size_t offset = static_cast<size_t>(pixel) * 4;
      if (base_color[offset + 3] != 0) {
        render_visible_base_color += 1;
        const uint8_t status = coverage[static_cast<size_t>(pixel)];
        if (status == 1 || status == 4 || status == 5) {
          visible_base_color += 1;
        }
      }
      if (base_color[offset + 0] != 0 || base_color[offset + 1] != 0 || base_color[offset + 2] != 0) {
        nonzero_rgb += 1;
      }
    }
    const int64_t surface = sampled + missing + out_of_grid + fallback_filled + surface_filled_count;
    const int64_t exact_missing = exact_missing_before_fill;
    const double pixel_denominator = static_cast<double>(pixel_count);
    const double surface_denominator = surface > 0 ? static_cast<double>(surface) : 1.0;

    nb::gil_scoped_acquire acquire;
    nb::dict stats;
    stats["backend"] = atlas_cols > 0 && atlas_rows > 0 ? "metal-face-atlas-nearest" : "metal-uv-binned-nearest";
    stats["framework"] = "metal";
    stats["execution_device"] = "apple-gpu";
    stats["gpu_submission_confirmed"] = true;
    stats["metal_device"] = metal_device_name();
    stats["texture_size"] = texture_size;
    stats["texture_pixel_count"] = static_cast<int64_t>(pixel_count);
    stats["voxel_count"] = static_cast<int64_t>(records.size());
    stats["texture_coordinate_order"] = "batch-x-y-z";
    stats["no_face_texel_count"] = no_face;
    stats["uv_surface_texel_count"] = surface;
    stats["exact_sampled_texel_count"] = sampled;
    stats["sampled_texel_count"] = sampled;
    stats["fallback_filled_texel_count"] = fallback_filled;
    stats["surface_fill_enabled"] = surface_fill;
    stats["surface_fill_traversal_policy"] =
        surface_fill ? "uv-surface-only-no-face-gap-blocked" : "disabled";
    stats["surface_fill_seed_texel_count"] = surface_fill_seed_texels;
    stats["surface_fill_cross_gap_prevented_count"] = surface_fill_cross_gap_prevented;
    stats["surface_filled_texel_count"] = surface_filled_count;
    stats["surface_fill_filled_texel_count"] = surface_filled;
    stats["surface_unfilled_texel_count"] = missing + out_of_grid;
    stats["dilation_filled_texel_count"] = dilation_filled;
    stats["dilation_pass_count"] = dilation_passes;
    stats["gutter_fill_enabled"] = true;
    stats["gutter_fill_max_passes"] = gutter_fill_max_passes;
    stats["gutter_fill_pass_count"] = gutter_fill_passes;
    stats["gutter_filled_texel_count"] = gutter_filled;
    stats["render_padding_enabled"] = render_padding;
    stats["render_padding_policy"] =
        render_padding ? "opaque-glb-nearest-inpaint-after-diagnostics" : "disabled";
    stats["render_padding_seed_texel_count"] = render_padding_seed_texels;
    stats["render_padding_filled_texel_count"] = render_padding_filled;
    stats["exact_missing_texel_count"] = exact_missing;
    stats["missing_texel_count"] = missing;
    stats["out_of_grid_texel_count"] = out_of_grid;
    stats["visible_base_color_texel_count"] = visible_base_color;
    stats["render_visible_base_color_texel_count"] = render_visible_base_color;
    stats["nonzero_rgb_texel_count"] = nonzero_rgb;
    stats["raw_coverage_ratio"] = static_cast<double>(sampled) / pixel_denominator;
    stats["final_visible_coverage_ratio"] = static_cast<double>(visible_base_color) / pixel_denominator;
    stats["render_alpha_coverage_ratio"] = static_cast<double>(render_visible_base_color) / pixel_denominator;
    stats["uv_surface_exact_coverage_ratio"] = static_cast<double>(sampled) / surface_denominator;
    stats["uv_surface_final_visible_coverage_ratio"] = static_cast<double>(visible_base_color) / surface_denominator;
    stats["coverage_ratio"] = static_cast<double>(visible_base_color) / pixel_denominator;
    stats["origin"] = nb::make_tuple(origin[0], origin[1], origin[2]);
    stats["voxel_size"] = resolved_voxel_size;
    stats["atlas_cols"] = atlas_cols;
    stats["atlas_rows"] = atlas_rows;
    stats["atlas_faces_per_tile"] = atlas_faces_per_tile;
    stats["uv_bin_cols"] = uv_bins.cols;
    stats["uv_bin_rows"] = uv_bins.rows;
    stats["uv_bin_count"] = static_cast<int64_t>(static_cast<uint64_t>(uv_bins.cols) * static_cast<uint64_t>(uv_bins.rows));
    stats["uv_bin_face_reference_count"] = static_cast<int64_t>(uv_bins.reference_count);
    stats["uv_bin_max_candidate_faces"] = static_cast<int64_t>(uv_bins.max_candidates);
    stats["uv_bin_non_empty_count"] = static_cast<int64_t>(uv_bins.non_empty_bins);
    stats["uv_bin_average_candidate_faces"] = uv_bins.cols > 0 && uv_bins.rows > 0
        ? static_cast<double>(uv_bins.reference_count) / static_cast<double>(static_cast<uint64_t>(uv_bins.cols) * static_cast<uint64_t>(uv_bins.rows))
        : 0.0;
    stats["uv_bin_face_reference_guard"] = static_cast<int64_t>(kMaxUvBinFaceReferences);
    stats["uv_bin_guard_passed"] = true;
    stats["fallback_radius"] = config.fallback_radius;
    stats["dilation_max_passes"] = dilation_max_passes;
    stats["uv_raster_interpolate_reference"] = source_projection_enabled;
    stats["source_projection_used"] = source_projection_enabled;
    stats["source_projection_detail"] = source_projection_enabled ? "native_bvh" : "none";
    stats["source_projection_source_vertices"] = reference_sample_stats.source_vertices;
    stats["source_projection_source_faces"] = reference_sample_stats.source_faces;
    stats["source_projection_bvh_nodes"] = reference_sample_stats.bvh_nodes;
    stats["source_projection_cpu_workers"] = reference_sample_stats.cpu_workers;
    stats["source_projection_input_texel_count"] = reference_sample_stats.uv_surface_texels;
    stats["source_projection_projected_texel_count"] = reference_sample_stats.projected_texels;
    stats["source_projection_returns_face_id"] = source_projection_enabled;
    stats["source_projection_returns_barycentric"] = source_projection_enabled;
    stats["source_projection_max_distance"] = reference_sample_stats.max_projection_distance;
    // Honest sampling_mode reports the PRIMARY measured algorithm; the sparse
    // KNN fallback (a documented sparse-vs-dense deviation) is a separate,
    // bounded policy stat. The reference-stage gate requires mode == "trilinear"
    // AND counter conservation AND a bounded fallback fraction, so the label
    // cannot game the gate (measured on real fixtures: fallback fraction ~2e-5).
    stats["sampling_mode"] = source_projection_enabled ? "trilinear" : "nearest";
    stats["sampling_fallback_policy"] = source_projection_enabled
        ? (source_projection_fallback_enabled ? "sparse-knn" : "none")
        : "kernel-nearest";
    stats["nearest_fallback_enabled"] = source_projection_enabled ? source_projection_fallback_enabled : true;
    stats["nearest_fallback_scope"] = source_projection_enabled
        ? (source_projection_fallback_enabled ? "source-projection-sparse-knn"
                                              : "disabled-source-projection-trilinear-only")
        : "metal-kernel-missing-voxel";
    stats["source_projection_nearest_fallback_enabled"] = source_projection_fallback_enabled;
    stats["source_projection_nearest_fallback_mode"] =
        source_projection_enabled ? source_projection_fallback_mode : "none";
    stats["source_projection_nearest_fallback_k_neighbors"] =
        source_projection_fallback_enabled ? source_projection_fallback_neighbors : 0;
    stats["source_projection_nearest_fallback_max_distance_voxels"] =
        source_projection_fallback_enabled ? source_projection_fallback_max_distance_voxels : 0.0;
    stats["source_projection_nearest_fallback_weight_epsilon_voxels"] =
        source_projection_fallback_enabled ? kSourceProjectionFallbackWeightEpsilonVoxels : 0.0;
    stats["source_projection_nearest_fallback_texel_count"] =
        reference_sample_stats.nearest_fallback_sampled_texels;
    stats["source_projection_nearest_fallback_missing_texel_count"] =
        reference_sample_stats.nearest_fallback_missing_texels;
    stats["trilinear_sampled_texel_count"] = reference_sample_stats.trilinear_sampled_texels;
    stats["trilinear_missing_corner_texel_count"] = reference_sample_stats.trilinear_missing_corner_texels;
    stats["trilinear_out_of_grid_corner_texel_count"] = reference_sample_stats.trilinear_out_of_grid_corner_texels;
    stats["trilinear_invalid_texel_count"] = reference_sample_stats.trilinear_invalid_texels;
    stats["postprocess_mode"] = !apply_legacy_postprocess
                                    ? "raw-passthrough"
                                    : (surface_fill ? "native-dilation-and-surface-fill" : "native-dilation-only");
    stats["legacy_postprocess_applied"] = apply_legacy_postprocess;

    nb::dict result;
    result["base_color_rgba"] = mesh_common::make_uint8_array(std::move(base_color), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size), 4);
    result["metallic_roughness"] = mesh_common::make_uint8_array(std::move(metallic_roughness), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size), 3);
    result["coverage_mask"] = mesh_common::make_uint8_array(std::move(coverage), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size));
    if (expose_raw_postprocess_inputs) {
      result["raw_base_color_rgba"] = mesh_common::make_uint8_array(std::move(raw_base_color), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size), 4);
      result["raw_metallic_roughness"] = mesh_common::make_uint8_array(std::move(raw_metallic_roughness), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size), 3);
      result["raw_coverage_status"] = mesh_common::make_uint8_array(std::move(raw_coverage), static_cast<size_t>(texture_size), static_cast<size_t>(texture_size));
    }
    result["stats"] = stats;
    return result;
  }
}

}  // namespace mlx_spatialkit
