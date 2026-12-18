# SpatialKit (vendored)

C++ and Objective-C++ mesh-export code from [appautomaton/mlx-spatial](https://github.com/appautomaton/mlx-spatial),
`native/spatialkit/cpp/` and `native/spatialkit/metal/`, at commit `35b3768ee135768e9bbeffba2082ddcb00906c9b`, MIT licence (`LICENSE`).
MLXUI uses it to turn TRELLIS.2's decoded voxels into a GLB. Approved as TR-0 Q2 (owner, 2026-12-18).

## What is changed

- The upstream files are copied **unchanged except their `<Python.h>` / `<nanobind/…>` include lines**, each replaced
  by a line marked `// MLXUI:`. Check with `grep -n MLXUI Sources/SpatialKit/*`.
- **One code edit:** `texture_bake.mm`'s `load_texture_bake_library` compiles the kernel source from
  `texture_bake_metal_source.h` instead of reading `texture_bake.metal` beside the Python module (marked `// MLXUI:`).
  That header is generated: upstream `metal/kernels/texture_bake.metal`, verbatim, inside a raw string.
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
| `texture_bake.hpp`, `texture_bake.mm`, `metal_probe.hpp` | yes (one edit, above) | the Metal PBR texture bake |
| `texture_bake_metal_source.h` | generated | the bake's Metal kernels |
| `inpaint.hpp`, `inpaint.cpp` | yes | Telea inpaint |
| `glb_writer.hpp`, `glb_writer.cpp` | yes | the self-contained GLB writer with PNG textures |
| `nb_shim.hpp`, `spatialkit_c.cpp`, `include/spatialkit.h` | no | the Python-free bridge |

The simplifier's Metal kernels and loop are Swift (`MLXUI/Modules/Trellis2/Trellis2Simplify.swift`, from `mlx_qem.py`). `sk_reference_uvs` runs `uv.py`'s `make_reference_uvs` stages at its settings; the seam split is Swift (`Trellis2UV.swift`). The Telea postprocess, the y-up turn and the GLB naming are Swift (`Trellis2Texture.swift`, from `texture.py` and
`export.py`). The target links Foundation and Metal.

## Updating

Copy the files from a newer upstream commit, reapply the include-line replacement and the `texture_bake.mm` edit,
regenerate the kernel header:

```sh
{ echo '// MLXUI: generated — …'; echo '#pragma once';
  echo 'static const char *const mlxui_texture_bake_metal_source = R"MLXUI(';
  cat native/spatialkit/metal/kernels/texture_bake.metal; echo ')MLXUI";'; } > texture_bake_metal_source.h
```

record the commit here, and rerun the `Trellis2*ParityTests` against reference dumps from that commit.
