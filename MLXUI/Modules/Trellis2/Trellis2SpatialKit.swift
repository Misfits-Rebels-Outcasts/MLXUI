import Foundation
import SpatialKit

/// The vendored SpatialKit mesh operations (AM4c3a; `Vendor/SpatialKit`, TR-0 Q2), each a call through its C API that
/// returns a new mesh and the native stats. Inputs are copied in, outputs copied out; nothing is kept on the C side.
nonisolated enum Trellis2SpatialKit {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { "TRELLIS.2 mesh export: \(message)" }
    }

    /// The narrow-band dual-contour remesh `export.py` runs before simplification (`remesh=True`,
    /// `remesh_resolution = grid_size`, band 1, no projection back, no manifold repair).
    static func remesh(_ mesh: Trellis2Mesh, resolution: Int, band: Double = 1, projectBack: Double = 0,
                       repairNonmanifold: Bool = false) throws -> (Trellis2Mesh, [String: Any]) {
        try call(mesh) { v, nv, f, nf, out in
            sk_remesh_narrow_band(v, nv, f, nf, Int64(resolution), band, projectBack, repairNonmanifold, out)
        }
    }

    /// Splits disconnected face fans at a shared vertex onto duplicate vertices.
    static func repairNonmanifold(_ mesh: Trellis2Mesh) throws -> (Trellis2Mesh, [String: Any]) {
        try call(mesh) { v, nv, f, nf, out in sk_repair_nonmanifold_mesh(v, nv, f, nf, out) }
    }

    /// Fills clean boundary loops up to `maxHolePerimeter` with a centroid fan.
    static func fillHoles(_ mesh: Trellis2Mesh, maxHolePerimeter: Double = 0.03) throws -> (Trellis2Mesh, [String: Any]) {
        try call(mesh) { v, nv, f, nf, out in sk_fill_holes(v, nv, f, nf, maxHolePerimeter, out) }
    }

    /// Makes face winding consistent across manifold adjacency.
    static func unifyOrientations(_ mesh: Trellis2Mesh) throws -> (Trellis2Mesh, [String: Any]) {
        try call(mesh) { v, nv, f, nf, out in sk_unify_face_orientations(v, nv, f, nf, out) }
    }

    private static func call(
        _ mesh: Trellis2Mesh,
        _ body: (UnsafePointer<Float>?, Int64, UnsafePointer<Int64>?, Int64, UnsafeMutablePointer<sk_result>) -> Int32
    ) throws -> (Trellis2Mesh, [String: Any]) {
        try Task.checkCancellation()
        let faces = mesh.faces.map(Int64.init)
        var out = sk_result()
        defer { sk_result_free(&out) }
        let status = mesh.vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                body(v.baseAddress, Int64(mesh.vertexCount), f.baseAddress, Int64(mesh.faceCount), &out)
            }
        }
        guard status == 0 else {
            throw Failure(message: out.error.map { String(cString: $0) } ?? "unknown SpatialKit error")
        }
        guard out.vertex_count < Int64(Int32.max) else { throw Failure(message: "\(out.vertex_count) vertices is too many") }
        let vertices = Array(UnsafeBufferPointer(start: out.vertices, count: Int(out.vertex_count) * 3))
        let outFaces = UnsafeBufferPointer(start: out.faces, count: Int(out.face_count) * 3).map { Int32(truncatingIfNeeded: $0) }
        var stats: [String: Any] = [:]
        if let json = out.stats_json, let data = String(cString: json).data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            stats = object
        }
        return (Trellis2Mesh(vertices: vertices, faces: outFaces), stats)
    }
}
