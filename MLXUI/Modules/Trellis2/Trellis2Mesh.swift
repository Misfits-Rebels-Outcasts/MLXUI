import Foundation
import MLX

/// A triangle mesh on the CPU (AM4c2): flat `[x0, y0, z0, …]` vertices and `[a0, b0, c0, …]` faces. Vertices keep the
/// decoder's axis order (z, y, x), as the reference does until its GLB writer converts.
nonisolated struct Trellis2Mesh: Sendable {
    var vertices: [Float]
    var faces: [Int32]
    var vertexCount: Int { vertices.count / 3 }
    var faceCount: Int { faces.count / 3 }

    nonisolated struct CleanStats: Equatable, Sendable {
        var degenerateFaces = 0
        var duplicateFaces = 0
        var unreferencedVertices = 0
        var components = 0
        var componentFaces = 0
    }

    private static let edgeNeighbours: [[(Int32, Int32, Int32)]] = [
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
    ]
    private static let split1 = [0, 1, 2, 0, 2, 3]
    private static let split2 = [0, 1, 3, 3, 1, 2]

    /// FlexiDualGrid fields `[N, 7]` at `voxels` → mesh in the [−0.5, 0.5]³ box, ported from SpatialKit's native
    /// `extract_flexi_dual_grid` (`native/spatialkit/cpp/flexi_dual_grid.cpp`): one dual vertex per voxel at
    /// `(c + 2σ(f₀₋₂) − 0.5) / grid − 0.5`; for each axis whose flag `f₃₋₅ > 0`, a quad over the four voxels sharing that
    /// edge when all exist, split along the diagonal with the larger product of `softplus(f₆)`. Quads in voxel then axis
    /// order. No quads → an empty mesh.
    static func extract(voxels: Trellis2Voxels, fields: MLXArray, gridSize: Int) throws -> Trellis2Mesh {
        let n = voxels.count
        guard gridSize > 0, fields.ndim == 2, fields.dim(0) == n, fields.dim(1) == 7, n > 0 else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 mesh: fields \(fields.shape) for \(n) voxels")
        }
        let f = try MLXErrorGuard.read(fields.asType(.float32).reshaped(-1), as: Float.self)
        let zyx = voxels.zyx
        let size = Float(1) / Float(gridSize)
        var vertices = [Float](repeating: 0, count: n * 3)
        var weight = [Float](repeating: 0, count: n)
        var index: [Int64: Int32] = [:]
        index.reserveCapacity(n)
        let stride = Int64(gridSize) + 2
        func key(_ z: Int32, _ y: Int32, _ x: Int32) -> Int64 { (Int64(z) * stride + Int64(y)) * stride + Int64(x) }
        for row in 0..<n {
            for axis in 0..<3 {
                let dual = 2 * (1 / (1 + expf(-f[row * 7 + axis]))) - 0.5
                vertices[row * 3 + axis] = (Float(zyx[row * 3 + axis]) + dual) * size + -0.5
            }
            let s = f[row * 7 + 6]
            weight[row] = log1pf(expf(-abs(s))) + max(s, 0)
            index[key(zyx[row * 3], zyx[row * 3 + 1], zyx[row * 3 + 2])] = Int32(row)
        }
        var faces: [Int32] = []
        faces.reserveCapacity(n * 6)
        for row in 0..<n {
            let (z, y, x) = (zyx[row * 3], zyx[row * 3 + 1], zyx[row * 3 + 2])
            for axis in 0..<3 where f[row * 7 + 3 + axis] > 0 {
                var quad = [Int32](repeating: 0, count: 4)
                var valid = true
                for (corner, o) in edgeNeighbours[axis].enumerated() {
                    guard let found = index[key(z + o.0, y + o.1, x + o.2)] else { valid = false; break }
                    quad[corner] = found
                }
                guard valid else { continue }
                let split = weight[Int(quad[0])] * weight[Int(quad[2])] > weight[Int(quad[1])] * weight[Int(quad[3])]
                    ? split1 : split2
                for i in split { faces.append(quad[i]) }
            }
        }
        if faces.isEmpty { return Trellis2Mesh(vertices: [], faces: []) }
        return Trellis2Mesh(vertices: vertices, faces: faces)
    }

    /// SpatialKit's native `clean_mesh` (`mesh_cleanup.cpp`): drop degenerate faces (repeated index, or cross-product
    /// length ≤ 1e-14 or not finite), then duplicates of the same vertex set (first kept), compact vertices in
    /// first-use order, drop connected components under `minComponentFaces` faces (the largest always stays), compact
    /// again.
    func cleaned(minComponentFaces: Int = 32) -> (Trellis2Mesh, CleanStats) {
        var stats = CleanStats()
        var kept: [Int32] = []
        kept.reserveCapacity(faces.count)
        var seen = Set<SIMD3<Int32>>()
        seen.reserveCapacity(faceCount)
        for face in 0..<faceCount {
            let (a, b, c) = (faces[3 * face], faces[3 * face + 1], faces[3 * face + 2])
            if a == b || b == c || a == c || area2(a, b, c).map({ !$0.isFinite || $0 <= 1e-14 }) ?? true {
                stats.degenerateFaces += 1
                continue
            }
            let sorted = [a, b, c].sorted()
            guard seen.insert(SIMD3(sorted[0], sorted[1], sorted[2])).inserted else {
                stats.duplicateFaces += 1
                continue
            }
            kept += [a, b, c]
        }
        var mesh = Trellis2Mesh(vertices: vertices, faces: kept).compacted(&stats)
        if mesh.faceCount > 0 {
            var parent = Array(0..<Int32(mesh.vertexCount))
            var rank = [UInt8](repeating: 0, count: mesh.vertexCount)
            func find(_ v: Int32) -> Int32 {
                var root = v
                while parent[Int(root)] != root { root = parent[Int(root)] }
                var v = v
                while parent[Int(v)] != v { let next = parent[Int(v)]; parent[Int(v)] = root; v = next }
                return root
            }
            func unite(_ a: Int32, _ b: Int32) {
                let (ra, rb) = (find(a), find(b))
                guard ra != rb else { return }
                if rank[Int(ra)] < rank[Int(rb)] { parent[Int(ra)] = rb }
                else if rank[Int(ra)] > rank[Int(rb)] { parent[Int(rb)] = ra }
                else { parent[Int(rb)] = ra; rank[Int(ra)] += 1 }
            }
            for face in 0..<mesh.faceCount {
                unite(mesh.faces[3 * face], mesh.faces[3 * face + 1])
                unite(mesh.faces[3 * face], mesh.faces[3 * face + 2])
            }
            let roots = (0..<mesh.faceCount).map { find(mesh.faces[3 * $0]) }
            var counts: [Int32: Int] = [:]
            for root in roots { counts[root, default: 0] += 1 }
            // The native code breaks a tie for largest by hash-map order; any tied root is kept either way once it
            // reaches the threshold, so only a tie below it could differ.
            let most = counts.values.max()
            let largest = roots.first { counts[$0] == most }
            let keep = Set(counts.filter { $0.value >= minComponentFaces }.keys).union(largest.map { [$0] } ?? [])
            stats.components = counts.count - keep.count
            var faces: [Int32] = []
            faces.reserveCapacity(mesh.faces.count)
            for face in 0..<mesh.faceCount {
                if keep.contains(roots[face]) { faces += mesh.faces[(3 * face)..<(3 * face + 3)] }
                else { stats.componentFaces += 1 }
            }
            mesh = Trellis2Mesh(vertices: mesh.vertices, faces: faces).compacted(&stats)
        }
        return (mesh, stats)
    }

    private func area2(_ a: Int32, _ b: Int32, _ c: Int32) -> Float? {
        let (a, b, c) = (Int(a) * 3, Int(b) * 3, Int(c) * 3)
        guard max(a, b, c) + 2 < vertices.count, min(a, b, c) >= 0 else { return nil }
        let ab = (vertices[b] - vertices[a], vertices[b + 1] - vertices[a + 1], vertices[b + 2] - vertices[a + 2])
        let ac = (vertices[c] - vertices[a], vertices[c + 1] - vertices[a + 1], vertices[c + 2] - vertices[a + 2])
        let cross = (ab.1 * ac.2 - ab.2 * ac.1, ab.2 * ac.0 - ab.0 * ac.2, ab.0 * ac.1 - ab.1 * ac.0)
        return (cross.0 * cross.0 + cross.1 * cross.1 + cross.2 * cross.2).squareRoot()
    }

    /// Vertices renumbered in first-use order; unused ones dropped.
    private func compacted(_ stats: inout CleanStats) -> Trellis2Mesh {
        var remap = [Int32](repeating: -1, count: vertexCount)
        var out: [Float] = []
        out.reserveCapacity(vertices.count)
        var faces = faces
        for i in faces.indices {
            let v = Int(faces[i])
            if remap[v] < 0 {
                remap[v] = Int32(out.count / 3)
                out += vertices[(3 * v)..<(3 * v + 3)]
            }
            faces[i] = remap[v]
        }
        stats.unreferencedVertices += vertexCount - out.count / 3
        return Trellis2Mesh(vertices: out, faces: faces)
    }
}
