import Foundation
import MLX
import SpatialKit

/// TRELLIS.2's mesh simplifier (AM4c3b), ported from mlx-spatial `spatialkit/mlx_qem.py`
/// (`simplify_mesh_mlx_parallel_qem`, the `mlx-qem` branch `export.py` takes): each round builds edge/face adjacency on
/// the CPU (vendored `mlx_qem_topology.cpp`), scores every edge with five Metal kernels (vertex quadrics, manifold guard,
/// QEM + edge-length + skinny-triangle cost, per-face local minimum, conflict-free selection), caps the batch to the
/// face budget, and collapses it on the CPU. The threshold grows ×10 whenever a round stalls.
nonisolated enum Trellis2Simplify {
    nonisolated struct Stats: Sendable, Equatable {
        var rounds = 0
        var collapses = 0
        var threshold: Float = 0
        var targetReached = false
    }

    struct Topology {
        var faces: [Int32] = []
        var edges: [Int32] = []
        var edgeFaceCounts: [Int32] = []
        var boundary: [UInt8] = []
        var vertexFaceOffsets: [Int32] = []
        var vertexFaces: [Int32] = []
        var vertexEdgeOffsets: [Int32] = []
        var vertexEdges: [Int32] = []
        var edgeCount: Int { edges.count / 2 }
    }

    static let threadGroup = 256

    /// `export.py`'s settings: 200k faces, 128 rounds, `manifold-preserving`.
    static func simplify(_ mesh: Trellis2Mesh, targetFaces: Int = 200_000, threshold: Float = 1e-8,
                         lambdaEdgeLength: Float = 1e-2, lambdaSkinny: Float = 1e-3, maxRounds: Int = 128,
                         preserveManifold: Bool = true) throws -> (Trellis2Mesh, Stats) {
        guard targetFaces > 0, mesh.vertexCount > 0, mesh.vertexCount < Int(Int32.max) else {
            throw Trellis2SpatialKit.Failure(message: "simplify needs vertices and a positive face target")
        }
        var vertices = mesh.vertices
        var faces = mesh.faces
        var stats = Stats(threshold: threshold)
        if mesh.faceCount <= targetFaces {
            stats.targetReached = true
            return (mesh, stats)
        }
        let kernels = Kernels()
        for round in 0..<maxRounds {
            try Task.checkCancellation()
            let faceCount = faces.count / 3
            if faceCount <= targetFaces { break }
            stats.rounds = round + 1
            let topology = try Self.topology(vertexCount: vertices.count / 3, faces: faces)
            let (selected, costs) = try kernels.select(vertices: vertices, topology: topology,
                                                       threshold: stats.threshold, lambdaEdgeLength: lambdaEdgeLength,
                                                       lambdaSkinny: lambdaSkinny, preserveManifold: preserveManifold)
            MLX.GPU.clearCache()
            var ids = selected.indices.filter { selected[$0] != 0 }
            if ids.isEmpty { stats.threshold *= 10; continue }
            ids = cap(ids, costs: costs, edgeFaceCounts: topology.edgeFaceCounts, faceBudget: faceCount - targetFaces)
            if ids.isEmpty { stats.threshold *= 10; continue }
            var edges: [Int32] = []
            edges.reserveCapacity(ids.count * 2)
            for id in ids { edges += [topology.edges[2 * id], topology.edges[2 * id + 1]] }
            (vertices, faces) = try collapse(vertices: vertices, faces: topology.faces, selectedEdges: edges,
                                             boundary: topology.boundary)
            stats.collapses += ids.count
            let removed = faceCount - faces.count / 3
            if removed <= 0 || Double(removed) / Double(max(1, faceCount)) < 1e-2 { stats.threshold *= 10 }
        }
        stats.targetReached = faces.count / 3 <= targetFaces
        return (Trellis2Mesh(vertices: vertices, faces: faces), stats)
    }

    /// The rest of `export.py`'s mlx-qem branch: clean → repair → clean → fill holes (0.03) → unify winding.
    static func finish(_ mesh: Trellis2Mesh, minComponentFaces: Int = 32) throws -> Trellis2Mesh {
        let (cleaned, _) = mesh.cleaned(minComponentFaces: minComponentFaces)
        let (repaired, _) = try Trellis2SpatialKit.repairNonmanifold(cleaned)
        let (again, _) = repaired.cleaned(minComponentFaces: minComponentFaces)
        let (filled, _) = try Trellis2SpatialKit.fillHoles(again, maxHolePerimeter: 0.03)
        return try Trellis2SpatialKit.unifyOrientations(filled).0
    }

    /// `_cap_collapse_batch`: cheapest first (ties by edge id), as many as fit the face budget, at least one.
    static func cap(_ ids: [Int], costs: [Float], edgeFaceCounts: [Int32], faceBudget: Int) -> [Int] {
        guard !ids.isEmpty, faceBudget > 0 else { return [] }
        let ordered = ids.sorted { costs[$0] != costs[$1] ? costs[$0] < costs[$1] : $0 < $1 }
        var total = 0
        var within = 0
        for id in ordered {
            total += Int(edgeFaceCounts[id])
            if total > faceBudget { break }
            within += 1
        }
        return within == 0 ? [ordered[0]] : Array(ordered.prefix(within))
    }

    static func topology(vertexCount: Int, faces: [Int32]) throws -> Topology {
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = faces.withUnsafeBufferPointer { f in
            sk_build_mlx_qem_topology(Int64(vertexCount), f.baseAddress, Int64(faces.count / 3), &out)
        }
        let arrays = try read(out, status: status)
        func ints(_ name: String) throws -> [Int32] {
            guard let a = arrays[name] as? [Int32] else { throw Trellis2SpatialKit.Failure(message: "topology lacks \(name)") }
            return a
        }
        guard let boundary = arrays["boundary_vertices"] as? [UInt8] else {
            throw Trellis2SpatialKit.Failure(message: "topology lacks boundary_vertices")
        }
        return try Topology(faces: ints("faces"), edges: ints("edges"), edgeFaceCounts: ints("edge_face_counts"),
                            boundary: boundary, vertexFaceOffsets: ints("vertex_face_offsets"),
                            vertexFaces: ints("vertex_faces"), vertexEdgeOffsets: ints("vertex_edge_offsets"),
                            vertexEdges: ints("vertex_edges"))
    }

    static func collapse(vertices: [Float], faces: [Int32], selectedEdges: [Int32], boundary: [UInt8]) throws
        -> ([Float], [Int32]) {
        var out = sk_arrays()
        defer { sk_arrays_free(&out) }
        let status = vertices.withUnsafeBufferPointer { v in
            faces.withUnsafeBufferPointer { f in
                selectedEdges.withUnsafeBufferPointer { e in
                    boundary.withUnsafeBufferPointer { b in
                        sk_apply_mlx_qem_collapse_batch(v.baseAddress, Int64(vertices.count / 3), f.baseAddress,
                                                        Int64(faces.count / 3), e.baseAddress,
                                                        Int64(selectedEdges.count / 2), b.baseAddress, &out)
                    }
                }
            }
        }
        let arrays = try read(out, status: status)
        guard let v = arrays["vertices"] as? [Float], let f = arrays["faces"] as? [Int32] else {
            throw Trellis2SpatialKit.Failure(message: "collapse returned no mesh")
        }
        return (v, f)
    }

    /// The named arrays of an `sk_arrays` result, copied into Swift arrays by dtype (`stats` is under `"stats"`).
    static func read(_ out: sk_arrays, status: Int32) throws -> [String: Any] {
        guard status == 0 else {
            throw Trellis2SpatialKit.Failure(message: out.error.map { String(cString: $0) } ?? "unknown SpatialKit error")
        }
        var arrays: [String: Any] = [:]
        for index in 0..<Int(out.count) {
            let item = out.items[index]
            guard let name = item.name.map({ String(cString: $0) }), let dtype = item.dtype.map({ String(cString: $0) }),
                  let data = item.data else { continue }
            let count = (0..<Int(item.ndim)).reduce(1) { total, axis in
                total * Int(axis == 0 ? item.shape.0 : axis == 1 ? item.shape.1 : item.shape.2)
            }
            switch dtype {
            case "float32": arrays[name] = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Float.self), count: count))
            case "int32": arrays[name] = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Int32.self), count: count))
            case "uint8": arrays[name] = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: UInt8.self), count: count))
            case "int64": arrays[name] = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Int64.self), count: count))
            case "float64": arrays[name] = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Double.self), count: count))
            default: continue
            }
        }
        if let json = out.stats_json, let data = String(cString: json).data(using: .utf8),
           let stats = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            arrays["stats"] = stats
        }
        return arrays
    }

    /// The five kernels, verbatim from `mlx_qem.py`.
    struct Kernels {
        let vertexQem = MLXFast.metalKernel(
            name: "mlx_spatial_vertex_qem",
            inputNames: ["vertices", "faces", "vertex_face_offsets", "vertex_faces", "vertex_count"],
            outputNames: ["qems"], source: Source.vertexQemSource)
        let topologyGuard = MLXFast.metalKernel(
            name: "mlx_spatial_edge_topology_guard",
            inputNames: ["faces", "edges", "edge_face_counts", "boundary_vertices", "vertex_face_offsets", "vertex_faces",
                         "vertex_edge_offsets", "vertex_edges", "edge_count", "preserve_manifold"],
            outputNames: ["topology_valid"], source: Source.edgeTopologySource, header: Source.edgeTopologyHeader)
        let edgeCost = MLXFast.metalKernel(
            name: "mlx_spatial_edge_qem_cost",
            inputNames: ["vertices", "faces", "edges", "boundary_vertices", "topology_valid", "qems",
                         "vertex_face_offsets", "vertex_faces", "edge_count", "lambda_edge_length", "lambda_skinny"],
            outputNames: ["costs"], source: Source.edgeCostSource, header: Source.edgeCostHeader)
        let faceMin = MLXFast.metalKernel(
            name: "mlx_spatial_face_local_min_edge",
            inputNames: ["faces", "vertex_edge_offsets", "vertex_edges", "costs", "face_count"],
            outputNames: ["face_best_edges"], source: Source.faceMinSource)
        let edgeSelect = MLXFast.metalKernel(
            name: "mlx_spatial_select_conflict_free_edges",
            inputNames: ["edge_count", "edges", "costs", "vertex_face_offsets", "vertex_faces", "face_best_edges", "threshold"],
            outputNames: ["selected"], source: Source.edgeSelectSource)

        /// One round's GPU half: the selection mask and edge costs, read back to the CPU.
        func select(vertices: [Float], topology t: Topology, threshold: Float, lambdaEdgeLength: Float,
                    lambdaSkinny: Float, preserveManifold: Bool) throws -> ([UInt8], [Float]) {
            let vertexCount = vertices.count / 3, edgeCount = t.edgeCount, faceCount = t.faces.count / 3
            let v = MLXArray(vertices, [vertexCount, 3])
            let f = MLXArray(t.faces, [faceCount, 3])
            let e = MLXArray(t.edges, [edgeCount, 2])
            let efc = MLXArray(t.edgeFaceCounts)
            let b = MLXArray(t.boundary)
            let vfo = MLXArray(t.vertexFaceOffsets), vf = MLXArray(t.vertexFaces)
            let veo = MLXArray(t.vertexEdgeOffsets), ve = MLXArray(t.vertexEdges)
            let group = (Trellis2Simplify.threadGroup, 1, 1)
            let qems = vertexQem([v, f, vfo, vf, MLXArray(Int32(vertexCount))], grid: (vertexCount, 1, 1),
                                 threadGroup: group, outputShapes: [[vertexCount, 10]], outputDTypes: [.float32])[0]
            let valid = topologyGuard([f, e, efc, b, vfo, vf, veo, ve, MLXArray(Int32(edgeCount)),
                                       MLXArray(Int32(preserveManifold ? 1 : 0))],
                                      grid: (edgeCount, 1, 1), threadGroup: group,
                                      outputShapes: [[edgeCount]], outputDTypes: [.uint8])[0]
            let costs = edgeCost([v, f, e, b, valid, qems, vfo, vf, MLXArray(Int32(edgeCount)),
                                  MLXArray(lambdaEdgeLength), MLXArray(lambdaSkinny)],
                                 grid: (edgeCount, 1, 1), threadGroup: group,
                                 outputShapes: [[edgeCount]], outputDTypes: [.float32])[0]
            let best = faceMin([f, veo, ve, costs, MLXArray(Int32(faceCount))], grid: (faceCount, 1, 1),
                               threadGroup: group, outputShapes: [[faceCount]], outputDTypes: [.int32])[0]
            let selected = edgeSelect([MLXArray(Int32(edgeCount)), e, costs, vfo, vf, best, MLXArray(threshold)],
                                      grid: (edgeCount, 1, 1), threadGroup: group,
                                      outputShapes: [[edgeCount]], outputDTypes: [.uint8])[0]
            try MLXErrorGuard.evaluate(selected, costs)
            return (try MLXErrorGuard.read(selected, as: UInt8.self), try MLXErrorGuard.read(costs, as: Float.self))
        }
    }

    enum Source {
        static let vertexQemSource = #"""
        uint vertex_id = thread_position_in_grid.x;
        if (vertex_id >= uint(vertex_count)) return;
        float q[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int item = vertex_face_offsets[vertex_id]; item < vertex_face_offsets[vertex_id + 1]; ++item) {
            int face_id = vertex_faces[item];
            int i0 = faces[face_id * 3];
            int i1 = faces[face_id * 3 + 1];
            int i2 = faces[face_id * 3 + 2];
            float3 a = float3(vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]);
            float3 b = float3(vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]);
            float3 c = float3(vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]);
            float3 normal = metal::cross(b - a, c - a);
            float length = metal::length(normal);
            if (!metal::isfinite(length) || length <= 1.0e-18f) continue;
            normal /= length;
            float d = -metal::dot(normal, a);
            float p[4] = {normal.x, normal.y, normal.z, d};
            q[0] += p[0] * p[0]; q[1] += p[0] * p[1]; q[2] += p[0] * p[2]; q[3] += p[0] * p[3];
            q[4] += p[1] * p[1]; q[5] += p[1] * p[2]; q[6] += p[1] * p[3];
            q[7] += p[2] * p[2]; q[8] += p[2] * p[3]; q[9] += p[3] * p[3];
        }
        for (uint index = 0; index < 10; ++index) qems[vertex_id * 10 + index] = q[index];
        """#

        static let edgeTopologyHeader = #"""
        inline int mlx_spatial_other_endpoint(device const int* edges, int edge_id, int vertex_id) {
            int a = edges[edge_id * 2];
            int b = edges[edge_id * 2 + 1];
            return a == vertex_id ? b : a;
        }

        inline bool mlx_spatial_face_contains(device const int* faces, int face_id, int vertex_id) {
            return faces[face_id * 3] == vertex_id ||
                faces[face_id * 3 + 1] == vertex_id ||
                faces[face_id * 3 + 2] == vertex_id;
        }

        inline int2 mlx_spatial_other_face_vertices(
            device const int* faces,
            int face_id,
            int excluded_vertex) {
            int2 other = int2(-1, -1);
            int write = 0;
            for (uint corner = 0; corner < 3; ++corner) {
                int vertex_id = faces[face_id * 3 + corner];
                if (vertex_id == excluded_vertex) continue;
                if (write == 0) other.x = vertex_id;
                else other.y = vertex_id;
                write += 1;
            }
            return other;
        }
        """#

        static let edgeTopologySource = #"""
        uint edge_id = thread_position_in_grid.x;
        if (edge_id >= uint(edge_count)) return;
        if (preserve_manifold == 0) {
            topology_valid[edge_id] = 1;
            return;
        }
        int e0 = edges[edge_id * 2];
        int e1 = edges[edge_id * 2 + 1];

        // Match the topology-preserving native QEM contract: only collapse an
        // interior two-manifold edge whose endpoints are not on a boundary.
        if (edge_face_counts[edge_id] != 2 ||
            boundary_vertices[e0] != 0 || boundary_vertices[e1] != 0) {
            topology_valid[edge_id] = 0;
            return;
        }

        int opposite0 = -1;
        int opposite1 = -1;
        int incident_count = 0;
        for (int item = vertex_face_offsets[e0]; item < vertex_face_offsets[e0 + 1]; ++item) {
            int face_id = vertex_faces[item];
            if (!mlx_spatial_face_contains(faces, face_id, e1)) continue;
            int2 other = mlx_spatial_other_face_vertices(faces, face_id, e0);
            int opposite = other.x == e1 ? other.y : other.x;
            if (incident_count == 0) opposite0 = opposite;
            else if (incident_count == 1) opposite1 = opposite;
            incident_count += 1;
        }
        if (incident_count != 2 || opposite0 < 0 || opposite1 < 0 || opposite0 == opposite1) {
            topology_valid[edge_id] = 0;
            return;
        }

        // Link condition: the endpoints must share exactly the two opposite vertices
        // of the incident triangles. Extra common neighbours create a pinch.
        int common_count = 0;
        bool found_opposite0 = false;
        bool found_opposite1 = false;
        for (int item0 = vertex_edge_offsets[e0]; item0 < vertex_edge_offsets[e0 + 1]; ++item0) {
            int neighbour = mlx_spatial_other_endpoint(edges, vertex_edges[item0], e0);
            if (neighbour == e1) continue;
            bool shared = false;
            for (int item1 = vertex_edge_offsets[e1]; item1 < vertex_edge_offsets[e1 + 1]; ++item1) {
                if (mlx_spatial_other_endpoint(edges, vertex_edges[item1], e1) == neighbour) {
                    shared = true;
                    break;
                }
            }
            if (!shared) continue;
            common_count += 1;
            found_opposite0 = found_opposite0 || neighbour == opposite0;
            found_opposite1 = found_opposite1 || neighbour == opposite1;
        }
        if (common_count != 2 || !found_opposite0 || !found_opposite1) {
            topology_valid[edge_id] = 0;
            return;
        }

        // Retargeting e1 -> e0 must not create duplicate canonical faces.
        for (int item1 = vertex_face_offsets[e1]; item1 < vertex_face_offsets[e1 + 1]; ++item1) {
            int face1 = vertex_faces[item1];
            if (mlx_spatial_face_contains(faces, face1, e0)) continue;
            int2 pair1 = mlx_spatial_other_face_vertices(faces, face1, e1);
            for (int item0 = vertex_face_offsets[e0]; item0 < vertex_face_offsets[e0 + 1]; ++item0) {
                int face0 = vertex_faces[item0];
                if (mlx_spatial_face_contains(faces, face0, e1)) continue;
                int2 pair0 = mlx_spatial_other_face_vertices(faces, face0, e0);
                if ((pair0.x == pair1.x && pair0.y == pair1.y) ||
                    (pair0.x == pair1.y && pair0.y == pair1.x)) {
                    topology_valid[edge_id] = 0;
                    return;
                }
            }
        }
        topology_valid[edge_id] = 1;
        """#

        static let edgeCostHeader = #"""
        inline bool mlx_spatial_process_incident(
            int face_id,
            int keep_vertex,
            int other_vertex,
            device const float* vertices,
            device const int* faces,
            float3 new_position,
            thread float& skinny_cost,
            thread int& triangle_count) {
            int3 ids = int3(faces[face_id * 3], faces[face_id * 3 + 1], faces[face_id * 3 + 2]);
            if (ids.x == other_vertex || ids.y == other_vertex || ids.z == other_vertex) return true;
            float3 a = float3(vertices[ids.x * 3], vertices[ids.x * 3 + 1], vertices[ids.x * 3 + 2]);
            float3 b = float3(vertices[ids.y * 3], vertices[ids.y * 3 + 1], vertices[ids.y * 3 + 2]);
            float3 c = float3(vertices[ids.z * 3], vertices[ids.z * 3 + 1], vertices[ids.z * 3 + 2]);
            float3 na = ids.x == keep_vertex ? new_position : a;
            float3 nb = ids.y == keep_vertex ? new_position : b;
            float3 nc = ids.z == keep_vertex ? new_position : c;
            float3 old_normal = metal::cross(b - a, c - a);
            float3 new_normal = metal::cross(nb - na, nc - na);
            float old_area2 = metal::length(old_normal);
            float new_area2 = metal::length(new_normal);
            if (!metal::isfinite(old_area2) || !metal::isfinite(new_area2) ||
                old_area2 <= 1.0e-12f || new_area2 <= 1.0e-12f) return false;
            float alignment = metal::dot(old_normal, new_normal) / (old_area2 * new_area2);
            if (!metal::isfinite(alignment) || alignment <= 0.2f) return false;
            float new_area = 0.5f * new_area2;
            float denominator = metal::length_squared(nc - nb) + metal::length_squared(nb - na) + metal::length_squared(nc - na);
            denominator = metal::max(denominator, 1.0e-12f);
            float shape = 4.0f * metal::sqrt(3.0f) * new_area / denominator;
            if (!metal::isfinite(shape) || shape < 1.0e-4f) return false;
            skinny_cost += 1.0f - metal::clamp(shape, 0.0f, 1.0f);
            triangle_count += 1;
            return true;
        }

        inline float mlx_spatial_eval_qem(device const float* qems, int a, int b, float3 p) {
            float q[10];
            for (uint i = 0; i < 10; ++i) q[i] = qems[a * 10 + i] + qems[b * 10 + i];
            return q[0] * p.x * p.x + 2.0f * q[1] * p.x * p.y + 2.0f * q[2] * p.x * p.z
                + 2.0f * q[3] * p.x + q[4] * p.y * p.y + 2.0f * q[5] * p.y * p.z
                + 2.0f * q[6] * p.y + q[7] * p.z * p.z + 2.0f * q[8] * p.z + q[9];
        }
        """#

        static let edgeCostSource = #"""
        uint edge_id = thread_position_in_grid.x;
        if (edge_id >= uint(edge_count)) return;
        int e0 = edges[edge_id * 2];
        int e1 = edges[edge_id * 2 + 1];
        if (topology_valid[edge_id] == 0) {
            costs[edge_id] = INFINITY;
            return;
        }
        float3 v0 = float3(vertices[e0 * 3], vertices[e0 * 3 + 1], vertices[e0 * 3 + 2]);
        float3 v1 = float3(vertices[e1 * 3], vertices[e1 * 3 + 1], vertices[e1 * 3 + 2]);
        bool b0 = boundary_vertices[e0] != 0;
        bool b1 = boundary_vertices[e1] != 0;
        float weight0 = b0 && !b1 ? 1.0f : (!b0 && b1 ? 0.0f : 0.5f);
        float3 target = v0 * weight0 + v1 * (1.0f - weight0);
        float length_squared = metal::length_squared(v1 - v0);
        float cost = mlx_spatial_eval_qem(qems, e0, e1, target) + lambda_edge_length * length_squared;
        float skinny_cost = 0.0f;
        int triangle_count = 0;
        for (int item = vertex_face_offsets[e0]; item < vertex_face_offsets[e0 + 1]; ++item) {
            if (!mlx_spatial_process_incident(vertex_faces[item], e0, e1, vertices, faces, target, skinny_cost, triangle_count)) {
                costs[edge_id] = INFINITY;
                return;
            }
        }
        for (int item = vertex_face_offsets[e1]; item < vertex_face_offsets[e1 + 1]; ++item) {
            if (!mlx_spatial_process_incident(vertex_faces[item], e1, e0, vertices, faces, target, skinny_cost, triangle_count)) {
                costs[edge_id] = INFINITY;
                return;
            }
        }
        if (triangle_count > 0) skinny_cost /= float(triangle_count);
        cost += lambda_skinny * skinny_cost * length_squared;
        costs[edge_id] = metal::isfinite(cost) ? cost : INFINITY;
        """#

        static let faceMinSource = #"""
        uint face_id = thread_position_in_grid.x;
        if (face_id >= uint(face_count)) return;
        int3 ids = int3(faces[face_id * 3], faces[face_id * 3 + 1], faces[face_id * 3 + 2]);
        float best_cost = INFINITY;
        int best_edge = 2147483647;
        for (uint corner = 0; corner < 3; ++corner) {
            int vertex_id = corner == 0 ? ids.x : (corner == 1 ? ids.y : ids.z);
            for (int item = vertex_edge_offsets[vertex_id]; item < vertex_edge_offsets[vertex_id + 1]; ++item) {
                int edge_id = vertex_edges[item];
                float cost = costs[edge_id];
                if (cost < best_cost || (cost == best_cost && edge_id < best_edge)) {
                    best_cost = cost;
                    best_edge = edge_id;
                }
            }
        }
        face_best_edges[face_id] = best_edge;
        """#

        static let edgeSelectSource = #"""
        uint edge_id = thread_position_in_grid.x;
        if (edge_id >= uint(edge_count)) return;
        float cost = costs[edge_id];
        if (!metal::isfinite(cost) || cost > threshold) {
            selected[edge_id] = 0;
            return;
        }
        int e0 = edges[edge_id * 2];
        int e1 = edges[edge_id * 2 + 1];
        for (int item = vertex_face_offsets[e0]; item < vertex_face_offsets[e0 + 1]; ++item) {
            if (face_best_edges[vertex_faces[item]] != int(edge_id)) {
                selected[edge_id] = 0;
                return;
            }
        }
        for (int item = vertex_face_offsets[e1]; item < vertex_face_offsets[e1 + 1]; ++item) {
            if (face_best_edges[vertex_faces[item]] != int(edge_id)) {
                selected[edge_id] = 0;
                return;
            }
        }
        selected[edge_id] = 1;
        """#
    }
}
