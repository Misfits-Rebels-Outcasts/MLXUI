#pragma once

#include "nb_shim.hpp"  // MLXUI: was <nanobind/nanobind.h>
#include <string>

namespace mlx_spatialkit {

nanobind::dict mesh_metrics(nanobind::object vertices, nanobind::object faces);

nanobind::dict clean_mesh(
    nanobind::object vertices,
    nanobind::object faces,
    int64_t min_component_faces);

nanobind::dict fill_holes(
    nanobind::object vertices,
    nanobind::object faces,
    double max_hole_perimeter);

nanobind::dict unify_face_orientations(
    nanobind::object vertices,
    nanobind::object faces);

nanobind::dict simplify_mesh(
    nanobind::object vertices,
    nanobind::object faces,
    int64_t target_faces,
    int64_t min_component_faces,
    const std::string &backend,
    int64_t small_boundary_loop_fill_max_edges,
    double small_boundary_loop_fill_max_perimeter);

}  // namespace mlx_spatialkit
