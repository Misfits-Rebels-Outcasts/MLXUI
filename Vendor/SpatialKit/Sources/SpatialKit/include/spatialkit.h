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

#ifdef __cplusplus
}
#endif
