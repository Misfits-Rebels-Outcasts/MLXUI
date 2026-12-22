import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c2: FlexiDualGrid extraction and mesh cleanup.
struct Trellis2MeshTests {
    /// Four voxels around the x-edge at (0, 0..1, 0..1): voxel 0 flags axis 0 and yields one quad, two triangles.
    @Test func oneFlaggedEdgeMakesOneQuad() throws {
        let voxels = Trellis2Voxels(zyx: [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0])
        var fields = [Float](repeating: 0, count: 4 * 7)
        fields[3] = 1                                  // voxel 0, axis 0 intersected
        fields[6] = 5; fields[2 * 7 + 6] = 5           // weights at quad corners 0 and 2 win → split 1
        let mesh = try Trellis2Mesh.extract(voxels: voxels, fields: MLXArray(fields).reshaped(4, 7), gridSize: 4)
        #expect(mesh.faces == [0, 1, 2, 0, 2, 3])
        // σ(0) = 0.5 → dual offset 0.5: voxel (0,0,1) sits at ((0,0,1) + 0.5) / 4 − 0.5.
        #expect(Array(mesh.vertices[3..<6]) == [-0.375, -0.375, -0.125])
        fields[6] = 0; fields[2 * 7 + 6] = 0; fields[7 + 6] = 5; fields[3 * 7 + 6] = 5
        let other = try Trellis2Mesh.extract(voxels: voxels, fields: MLXArray(fields).reshaped(4, 7), gridSize: 4)
        #expect(other.faces == [0, 1, 3, 3, 1, 2])
    }

    @Test func aMissingNeighbourMakesNoQuad() throws {
        var fields = [Float](repeating: 0, count: 3 * 7)
        fields[3] = 1
        let mesh = try Trellis2Mesh.extract(voxels: Trellis2Voxels(zyx: [0, 0, 0, 0, 0, 1, 0, 1, 1]),
                                            fields: MLXArray(fields).reshaped(3, 7), gridSize: 4)
        #expect(mesh.vertexCount == 0 && mesh.faceCount == 0)
    }

    @Test func cleanDropsDegenerateDuplicateAndSmallPieces() {
        // 0..2 a triangle; 2,1,0 its duplicate; 0,0,1 repeated index; 3,4,5 collinear; 6..8 a separate triangle.
        let vertices: [Float] = [0, 0, 0, 1, 0, 0, 0, 1, 0,  0, 0, 0, 1, 0, 0, 2, 0, 0,  5, 5, 5, 6, 5, 5, 5, 6, 5]
        let mesh = Trellis2Mesh(vertices: vertices, faces: [0, 1, 2, 2, 1, 0, 0, 0, 1, 3, 4, 5, 6, 7, 8, 6, 8, 7])
        let (kept, stats) = mesh.cleaned(minComponentFaces: 2)
        // 6,8,7 is a duplicate of 6,7,8, so two one-face components remain; under 2 faces only the first largest stays.
        #expect(stats == .init(degenerateFaces: 2, duplicateFaces: 2, unreferencedVertices: 6, components: 1, componentFaces: 1))
        #expect(kept.faceCount == 1 && kept.vertexCount == 3)
        // The largest component always stays even under the threshold.
        let (all, _) = mesh.cleaned(minComponentFaces: 1)
        #expect(all.faces == [0, 1, 2, 3, 4, 5] && Array(all.vertices[9..<12]) == [5, 5, 5])
    }
}

/// Parity with SpatialKit's native extraction and cleanup on the AM4c1 car fields (`RSI/trellis2-reference/mesh/`,
/// `dump_mesh.py`, journal 2026-870). Set `TEST_RUNNER_TRELLIS2_DECODER_REFERENCE` and `TEST_RUNNER_TRELLIS2_MESH_REFERENCE`.
struct Trellis2MeshParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var decoders: URL? { env["TRELLIS2_DECODER_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_MESH_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { decoders != nil && reference != nil }

    static func load(_ folder: URL?, _ name: String) throws -> MLXArray {
        try MLX.loadArray(url: #require(folder).appendingPathComponent(name))
    }

    static func check(_ mesh: Trellis2Mesh, _ prefix: String) throws {
        let faces = try MLXErrorGuard.read(Self.load(reference, "\(prefix)-faces.npy").asType(.int32).reshaped(-1), as: Int32.self)
        let vertices = try MLXErrorGuard.read(Self.load(reference, "\(prefix)-vertices.npy").reshaped(-1), as: Float.self)
        #expect(mesh.faces == faces, "\(prefix) faces")
        #expect(mesh.vertices.count == vertices.count, "\(prefix) vertex count")
        let worst = zip(mesh.vertices, vertices).map { abs($0 - $1) }.max() ?? .infinity
        print("TRELLIS2-MESH", prefix, mesh.vertexCount, "vertices", mesh.faceCount, "faces, max |Δv|", worst)
        #expect(worst < 1e-6)
    }

    @Test(.enabled(if: ready))
    func extractionAndCleanupMatchSpatialKit() throws {
        let voxels = try Trellis2Voxels(Self.load(Self.decoders, "shape-coords.npy"))
        var start = Date()
        let mesh = try Trellis2Mesh.extract(voxels: voxels, fields: Self.load(Self.decoders, "shape-fields.npy"), gridSize: 512)
        print("TRELLIS2-MESH extract", String(format: "%.2fs", Date().timeIntervalSince(start)))
        try Self.check(mesh, "extract")
        start = Date()
        let (clean, stats) = mesh.cleaned()
        print("TRELLIS2-MESH clean", String(format: "%.2fs", Date().timeIntervalSince(start)), stats)
        try Self.check(clean, "clean")
        #expect(stats == .init(unreferencedVertices: 60))
    }
}
