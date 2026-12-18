// MLXUI: the C API over the vendored entry points (see include/spatialkit.h). Not part of upstream.
#include "include/spatialkit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <sstream>

#include "mesh_processing.hpp"
#include "mlx_qem_topology.hpp"
#include "uv_metrics.hpp"
#include "uv_unwrap.hpp"
#include "remesh.hpp"

namespace {

namespace nb = nanobind;
using Kind = nb::detail::Node::Kind;

nb::object borrowed(const void *data, int64_t rows, const char *dtype, std::size_t itemsize, long cols = 3) {
  nb::detail::Array array;
  array.dtype = dtype;
  array.shape = cols > 0 ? std::vector<long>{static_cast<long>(rows), cols} : std::vector<long>{static_cast<long>(rows)};
  array.data = const_cast<void *>(data);
  array.itemsize = itemsize;
  return nb::object::array(std::move(array));
}

char *copy_string(const std::string &text) {
  char *out = static_cast<char *>(std::malloc(text.size() + 1));
  if (out != nullptr) std::memcpy(out, text.c_str(), text.size() + 1);
  return out;
}

void write_json(std::ostringstream &json, const nb::object &value) {
  const auto &node = value.node();
  switch (node.kind) {
    case Kind::integer: json << node.integer; break;
    case Kind::real:
      if (std::isfinite(node.real)) { json.precision(17); json << node.real; } else { json << "null"; }
      break;
    case Kind::boolean: json << (node.boolean ? "true" : "false"); break;
    case Kind::string: {
      json << '"';
      for (char c : node.string) {
        if (c == '"' || c == '\\') json << '\\' << c;
        else if (static_cast<unsigned char>(c) < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); json << buf; }
        else json << c;
      }
      json << '"';
      break;
    }
    case Kind::tuple:
    case Kind::list: {
      json << '[';
      bool first = true;
      for (const auto &item : node.items) { if (!first) json << ','; first = false; write_json(json, item); }
      json << ']';
      break;
    }
    case Kind::dict: {
      json << '{';
      bool first = true;
      for (const auto &[key, item] : *node.entries) {
        if (item.node().kind == Kind::array) continue;
        if (!first) json << ',';
        first = false;
        write_json(json, nb::object(key));
        json << ':';
        write_json(json, item);
      }
      json << '}';
      break;
    }
    default: json << "null"; break;
  }
}

int run(sk_result *out, const std::function<nb::dict()> &body) {
  *out = sk_result{};
  try {
    nb::dict result = body();
    const auto &entries = result.entries();
    const auto &vertices = entries.at("vertices").node().array;
    const auto &faces = entries.at("faces").node().array;
    if (vertices.dtype != "float32" || faces.dtype != "int64") throw std::runtime_error("unexpected result dtype");
    out->vertex_count = vertices.shape.empty() ? 0 : vertices.shape[0];
    out->face_count = faces.shape.empty() ? 0 : faces.shape[0];
    const std::size_t vertex_bytes = static_cast<std::size_t>(out->vertex_count) * 3 * sizeof(float);
    const std::size_t face_bytes = static_cast<std::size_t>(out->face_count) * 3 * sizeof(int64_t);
    out->vertices = static_cast<float *>(std::malloc(vertex_bytes > 0 ? vertex_bytes : 1));
    out->faces = static_cast<int64_t *>(std::malloc(face_bytes > 0 ? face_bytes : 1));
    if (out->vertices == nullptr || out->faces == nullptr) throw std::bad_alloc();
    if (vertex_bytes > 0) std::memcpy(out->vertices, vertices.data, vertex_bytes);
    if (face_bytes > 0) std::memcpy(out->faces, faces.data, face_bytes);
    auto stats = entries.find("stats");
    std::ostringstream json;
    if (stats != entries.end()) write_json(json, stats->second); else json << "{}";
    out->stats_json = copy_string(json.str());
    return 0;
  } catch (const std::exception &error) {
    sk_result_free(out);
    out->error = copy_string(error.what());
    return 1;
  } catch (...) {
    sk_result_free(out);
    out->error = copy_string("SpatialKit: unknown error");
    return 1;
  }
}

int run_arrays(sk_arrays *out, const std::function<nb::dict()> &body) {
  *out = sk_arrays{};
  try {
    nb::dict result = body();
    std::vector<std::pair<std::string, const nb::detail::Array *>> arrays;
    for (const auto &[key, value] : result.entries()) {
      if (value.node().kind == Kind::array) arrays.emplace_back(key, &value.node().array);
    }
    out->items = static_cast<sk_array *>(std::calloc(arrays.size() > 0 ? arrays.size() : 1, sizeof(sk_array)));
    if (out->items == nullptr) throw std::bad_alloc();
    for (const auto &[name, array] : arrays) {
      sk_array &item = out->items[out->count++];
      item.name = copy_string(name);
      item.dtype = copy_string(array->dtype);
      item.ndim = static_cast<int32_t>(array->shape.size());
      std::size_t elements = 1;
      for (std::size_t axis = 0; axis < array->shape.size() && axis < 2; ++axis) {
        item.shape[axis] = array->shape[axis];
        elements *= static_cast<std::size_t>(array->shape[axis]);
      }
      const std::size_t bytes = elements * array->itemsize;
      item.data = std::malloc(bytes > 0 ? bytes : 1);
      if (item.data == nullptr || item.name == nullptr || item.dtype == nullptr) throw std::bad_alloc();
      if (bytes > 0) std::memcpy(item.data, array->data, bytes);
    }
    auto stats = result.entries().find("stats");
    std::ostringstream json;
    if (stats != result.entries().end()) write_json(json, stats->second); else json << "{}";
    out->stats_json = copy_string(json.str());
    return 0;
  } catch (const std::exception &error) {
    sk_arrays_free(out);
    out->error = copy_string(error.what());
    return 1;
  } catch (...) {
    sk_arrays_free(out);
    out->error = copy_string("SpatialKit: unknown error");
    return 1;
  }
}

}  // namespace

extern "C" {

int sk_build_mlx_qem_topology(int64_t vertex_count, const int32_t *faces, int64_t face_count, sk_arrays *out) {
  return run_arrays(out, [&] {
    return mlx_spatialkit::build_mlx_qem_topology(vertex_count, borrowed(faces, face_count, "int32", sizeof(int32_t)));
  });
}

int sk_apply_mlx_qem_collapse_batch(const float *vertices, int64_t vertex_count, const int32_t *faces,
                                    int64_t face_count, const int32_t *selected_edges, int64_t edge_count,
                                    const uint8_t *boundary_vertices, sk_arrays *out) {
  return run_arrays(out, [&] {
    return mlx_spatialkit::apply_mlx_qem_collapse_batch(
        borrowed(vertices, vertex_count, "float32", sizeof(float)),
        borrowed(faces, face_count, "int32", sizeof(int32_t)),
        borrowed(selected_edges, edge_count, "int32", sizeof(int32_t), 2),
        borrowed(boundary_vertices, vertex_count, "uint8", sizeof(uint8_t), 0));
  });
}

int sk_reference_uvs(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                     int64_t texture_resolution, double pack_padding_texels, sk_arrays *out) {
  return run_arrays(out, [&] {
    // uv.py make_reference_uvs: the four stages at the reference settings (bindings.cpp defaults where it passes none).
    nb::object v = borrowed(vertices, vertex_count, "float32", sizeof(float));
    nb::object f = borrowed(faces, face_count, "int64", sizeof(int64_t));
    nb::dict stage_a = mlx_spatialkit::compute_uv_charts(v, f, 90.0 * 3.14159265358979323846 / 180.0, 0, 1, 1.0, 0.1,
                                                         0.0001);
    nb::dict grown = mlx_spatialkit::grow_uv_charts(v, f, stage_a["chart_ids"], 2.0, 2.0, 0.01, 6.0, 4.0, 0.5, 1, 1.25,
                                                    0.0, 0.0);
    nb::dict parameterized = mlx_spatialkit::parameterize_uv_charts(v, f, grown["chart_ids"], 1.25, 3, 5);
    nb::dict packed = mlx_spatialkit::pack_uv_charts(f, parameterized["chart_ids"], parameterized["corner_uvs"],
                                                     texture_resolution, pack_padding_texels, true, true);
    nb::dict stats;
    const std::pair<const char *, nb::dict *> stages[] = {
        {"compute_charts.", &stage_a}, {"grow_charts.", &grown}, {"parameterize.", &parameterized}, {"pack.", &packed}};
    for (const auto &[prefix, stage] : stages) {
      for (const auto &[key, value] : stage->entries()) {
        if (value.node().kind != Kind::array) stats[(std::string(prefix) + key).c_str()] = value;
      }
    }
    nb::dict result;
    result["chart_ids"] = parameterized["chart_ids"];
    result["corner_uvs"] = packed["corner_uvs"];
    result["stats"] = stats;
    return result;
  });
}

int sk_uv_quality_metrics(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                          const float *uvs, const int64_t *chart_ids, sk_arrays *out) {
  return run_arrays(out, [&] {
    nb::dict result;
    result["stats"] = mlx_spatialkit::uv_quality_metrics(
        borrowed(vertices, vertex_count, "float32", sizeof(float)), borrowed(faces, face_count, "int64", sizeof(int64_t)),
        borrowed(uvs, vertex_count, "float32", sizeof(float), 2),
        chart_ids == nullptr ? nb::object::none() : borrowed(chart_ids, face_count, "int64", sizeof(int64_t), 0));
    return result;
  });
}

void sk_arrays_free(sk_arrays *out) {
  if (out == nullptr) return;
  for (int64_t index = 0; index < out->count; ++index) {
    std::free(out->items[index].name);
    std::free(out->items[index].dtype);
    std::free(out->items[index].data);
  }
  std::free(out->items);
  std::free(out->stats_json);
  std::free(out->error);
  *out = sk_arrays{};
}


int sk_remesh_narrow_band(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                          int64_t resolution, double band, double project_back, bool repair_nonmanifold,
                          sk_result *out) {
  return run(out, [&] {
    return mlx_spatialkit::remesh_narrow_band(borrowed(vertices, vertex_count, "float32", sizeof(float)),
                                              borrowed(faces, face_count, "int64", sizeof(int64_t)),
                                              resolution, band, project_back, repair_nonmanifold);
  });
}

int sk_repair_nonmanifold_mesh(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                               sk_result *out) {
  return run(out, [&] {
    return mlx_spatialkit::repair_nonmanifold_mesh(borrowed(vertices, vertex_count, "float32", sizeof(float)),
                                                   borrowed(faces, face_count, "int64", sizeof(int64_t)));
  });
}

int sk_fill_holes(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                  double max_hole_perimeter, sk_result *out) {
  return run(out, [&] {
    return mlx_spatialkit::fill_holes(borrowed(vertices, vertex_count, "float32", sizeof(float)),
                                      borrowed(faces, face_count, "int64", sizeof(int64_t)), max_hole_perimeter);
  });
}

int sk_unify_face_orientations(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                               sk_result *out) {
  return run(out, [&] {
    return mlx_spatialkit::unify_face_orientations(borrowed(vertices, vertex_count, "float32", sizeof(float)),
                                                   borrowed(faces, face_count, "int64", sizeof(int64_t)));
  });
}

void sk_result_free(sk_result *out) {
  if (out == nullptr) return;
  std::free(out->vertices);
  std::free(out->faces);
  std::free(out->stats_json);
  std::free(out->error);
  *out = sk_result{};
}

}  // extern "C"
