import Foundation
import SpatialKit

/// A mesh with one UV per vertex: vertices on chart seams are duplicated, one copy per chart.
nonisolated struct Trellis2UVMesh: Sendable {
    var vertices: [Float]
    var faces: [Int32]
    /// `vertexCount × 2`, in [0, 1].
    var uvs: [Float]
    /// The chart of each face.
    var chartIDs: [Int64]
    var stats: [String: Double]

    var vertexCount: Int { vertices.count / 3 }
    var faceCount: Int { faces.count / 3 }
}

/// TRELLIS.2's UV unwrap (AM4c3c): mlx-spatial `spatialkit/uv.py`'s `make_reference_uvs` — the
/// `xatlas-equivalent-native` backend `export.py` uses — through the vendored `uv_unwrap.cpp` (cone clustering, chart
/// growth, LSCM, shelf packing at the texture's resolution), then the same seam-split assembly.
nonisolated enum Trellis2UV {
    static func unwrap(_ mesh: Trellis2Mesh, textureResolution: Int = 1024, packPaddingTexels: Double = 0)
        throws -> Trellis2UVMesh {
        guard mesh.vertexCount > 0, mesh.faceCount > 0, textureResolution > 0 else {
            throw Trellis2SpatialKit.Failure(message: "UV unwrap needs a mesh and a texture size")
        }
        let faces = mesh.faces.map(Int64.init)
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = mesh.vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                sk_reference_uvs(v.baseAddress, Int64(mesh.vertexCount), f.baseAddress, Int64(mesh.faceCount),
                                 Int64(textureResolution), packPaddingTexels, &out)
            }
        }
        let arrays = try Trellis2Simplify.read(out, status: status)
        guard let charts = arrays["chart_ids"] as? [Int64], let corners = arrays["corner_uvs"] as? [Double],
              charts.count == mesh.faceCount, corners.count == mesh.faceCount * 6 else {
            throw Trellis2SpatialKit.Failure(message: "UV unwrap returned no charts")
        }
        var stats: [String: Double] = [:]
        for (key, value) in arrays["stats"] as? [String: Any] ?? [:] {
            if let number = value as? NSNumber { stats[key] = number.doubleValue }
        }
        return assemble(mesh, charts: charts, cornerUVs: corners, stats: stats)
    }

    /// One output vertex per (chart, source vertex), ordered by `chart · V + vertex` like `np.unique`, taking its UV from
    /// the first corner that names it.
    static func assemble(_ mesh: Trellis2Mesh, charts: [Int64], cornerUVs: [Double], stats: [String: Double])
        -> Trellis2UVMesh {
        let vertexCount = Int64(mesh.vertexCount)
        let keys = mesh.faces.indices.map { charts[$0 / 3] * vertexCount + Int64(mesh.faces[$0]) }
        let order = keys.indices.sorted { keys[$0] != keys[$1] ? keys[$0] < keys[$1] : $0 < $1 }
        var vertices: [Float] = [], uvs: [Float] = []
        var faces = [Int32](repeating: 0, count: keys.count)
        var last: Int64 = -1
        var next: Int32 = -1
        for corner in order {
            if keys[corner] != last {
                last = keys[corner]
                next += 1
                let source = Int(keys[corner] % vertexCount)
                vertices += mesh.vertices[(3 * source)..<(3 * source + 3)]
                uvs += [Float(cornerUVs[2 * corner]), Float(cornerUVs[2 * corner + 1])]
            }
            faces[corner] = next
        }
        return Trellis2UVMesh(vertices: vertices, faces: faces, uvs: uvs, chartIDs: charts, stats: stats)
    }

    /// `uv_quality_metrics`: overlaps, flips, degenerate triangles, stretch and coverage.
    static func metrics(_ mesh: Trellis2UVMesh) throws -> [String: Double] {
        let faces = mesh.faces.map(Int64.init)
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = mesh.vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                mesh.uvs.withUnsafeBufferPointer { uv in
                    mesh.chartIDs.withUnsafeBufferPointer { c in
                        sk_uv_quality_metrics(v.baseAddress, Int64(mesh.vertexCount), f.baseAddress, Int64(mesh.faceCount),
                                              uv.baseAddress, c.baseAddress, &out)
                    }
                }
            }
        }
        var metrics: [String: Double] = [:]
        for (key, value) in try Trellis2Simplify.read(out, status: status)["stats"] as? [String: Any] ?? [:] {
            if let number = value as? NSNumber { metrics[key] = number.doubleValue }
        }
        return metrics
    }
}
