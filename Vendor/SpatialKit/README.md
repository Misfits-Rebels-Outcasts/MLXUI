# SpatialKit (vendored)

C++ mesh-export code from [appautomaton/mlx-spatial](https://github.com/appautomaton/mlx-spatial),
`native/spatialkit/cpp/`, at commit `35b3768ee135768e9bbeffba2082ddcb00906c9b`, MIT licence (`LICENSE`).
MLXUI uses it to turn TRELLIS.2's decoded voxels into a GLB. Approved as TR-0 Q2 (owner, 2026-12-18).

## What is changed

- The upstream files are copied **unchanged except their `<Python.h>` / `<nanobind/…>` include lines**, each replaced
  by a line marked `// MLXUI:`. Check with `grep -n MLXUI Sources/SpatialKit/*`.
- `nb_shim.hpp` (new) stands in for the part of Python's buffer API and nanobind those files use: plain contiguous
  arrays in, a stats dictionary out, no Python.
- `spatialkit_c.cpp` and `include/spatialkit.h` (new) are the C API Swift calls.

## Files and what they provide

| File | Upstream | Used for |
|---|---|---|
| `mesh_common.hpp`, `parallel.hpp`, `triangle_bvh.hpp` | yes | shared mesh types, worker pool, BVH |
| `remesh.hpp`, `remesh.cpp` | yes | `remesh_narrow_band`, `repair_nonmanifold_mesh` |
| `mesh_processing.hpp`, `simplify.cpp` | yes | `fill_holes`, `unify_face_orientations` (and the native `simplify_mesh`, unused) |
| `mlx_qem_topology.hpp`, `mlx_qem_topology.cpp` | yes | the MLX QEM simplifier's CPU halves: adjacency per round, batched collapse |
| `uv_unwrap.hpp`, `uv_unwrap.cpp` | yes | the reference UV unwrap: cone clustering, xatlas-equivalent chart growth, LSCM, shelf packing |
| `uv_metrics.hpp`, `uv_metrics.cpp` | yes | UV quality metrics (overlaps, flips, stretch) |
| `nb_shim.hpp`, `spatialkit_c.cpp`, `include/spatialkit.h` | no | the Python-free bridge |

The simplifier's Metal kernels and loop are Swift (`MLXUI/Modules/Trellis2/Trellis2Simplify.swift`, from `mlx_qem.py`). `sk_reference_uvs` runs `uv.py`'s `make_reference_uvs` stages at its settings; the seam split is Swift (`Trellis2UV.swift`). Later TRELLIS.2 tasks add the Metal texture bake, inpaint and GLB writer the same way.

## Updating

Copy the files from a newer upstream commit, reapply the include-line replacement, record the commit here, and rerun
`Trellis2SpatialKitParityTests` against a reference dump from that commit.
