// MLXUI: the C API over the vendored SpatialKit mesh code (TRELLIS.2 export, TR-0 Q2). Not part of upstream.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// A mesh owned by SpatialKit: `vertices` is `vertex_count × 3` float32, `faces` is `face_count × 3` int64.
/// `stats_json` is the entry point's stats dictionary as JSON; `error` is set (and the rest empty) on failure.
typedef struct sk_result {
  float *vertices;
  int64_t vertex_count;
  int64_t *faces;
  int64_t face_count;
  char *stats_json;
  char *error;
} sk_result;

/// Each returns 0 on success, non-zero with `out->error` set otherwise. The inputs are borrowed, never kept.
int sk_remesh_narrow_band(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                          int64_t resolution, double band, double project_back, bool repair_nonmanifold,
                          sk_result *out);
int sk_repair_nonmanifold_mesh(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                               sk_result *out);
int sk_fill_holes(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                  double max_hole_perimeter, sk_result *out);
int sk_unify_face_orientations(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                               sk_result *out);

/// Frees what a call put in `out` and zeroes it.
void sk_result_free(sk_result *out);

/// A named array a call returns: `dtype` is "float32", "int32", "int64" or "uint8"; rank 1 or 2.
typedef struct sk_array {
  char *name;
  char *dtype;
  int32_t ndim;
  int64_t shape[2];
  void *data;
} sk_array;

/// Every array an entry point returns, by name, plus its stats JSON or an error.
typedef struct sk_arrays {
  sk_array *items;
  int64_t count;
  char *stats_json;
  char *error;
} sk_arrays;

/// The MLX QEM simplifier's CPU halves (`mlx_qem_topology.cpp`). `faces` int32 `face_count × 3`.
/// Topology returns faces, edges, edge_face_counts, boundary_vertices, vertex_face_offsets, vertex_faces,
/// vertex_edge_offsets, vertex_edges. The collapse returns vertices (float32) and faces (int32).
int sk_build_mlx_qem_topology(int64_t vertex_count, const int32_t *faces, int64_t face_count, sk_arrays *out);
int sk_apply_mlx_qem_collapse_batch(const float *vertices, int64_t vertex_count, const int32_t *faces,
                                    int64_t face_count, const int32_t *selected_edges, int64_t edge_count,
                                    const uint8_t *boundary_vertices, sk_arrays *out);

/// `uv.py`'s `make_reference_uvs` (`xatlas-equivalent-native`): cone clustering → chart growth → LSCM parameterization →
/// texel shelf packing. `faces` int64. Returns chart_ids (int64 `face_count`) and corner_uvs (float64 `face_count·3 × 2`),
/// stats prefixed by stage.
int sk_reference_uvs(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                     int64_t texture_resolution, double pack_padding_texels, sk_arrays *out);
/// `uv_quality_metrics` on a UV mesh (`uvs` float32 `vertex_count × 2`, `chart_ids` int64 or NULL); stats only.
int sk_uv_quality_metrics(const float *vertices, int64_t vertex_count, const int64_t *faces, int64_t face_count,
                          const float *uvs, const int64_t *chart_ids, sk_arrays *out);
void sk_arrays_free(sk_arrays *out);

#ifdef __cplusplus
}
#endif
