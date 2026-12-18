import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c3a: the vendored SpatialKit mesh operations through their C API.
struct Trellis2SpatialKitTests {
    /// A unit cube, 12 outward triangles.
    static let cube: Trellis2Mesh = {
        let v: [Float] = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
        let f: [Int32] = [0, 2, 1, 0, 3, 2,  4, 5, 6, 4, 6, 7,  0, 1, 5, 0, 5, 4,
                          1, 2, 6, 1, 6, 5,  2, 3, 7, 2, 7, 6,  3, 0, 4, 3, 4, 7]
        return Trellis2Mesh(vertices: v.map { $0 * 0.005 }, faces: f)
    }()

    @Test func fillHolesClosesAMissingSide() throws {
        var open = Self.cube
        open.faces.removeLast(6)                       // drop the x = 0 side: a 4-edge loop, perimeter 0.02
        let (filled, stats) = try Trellis2SpatialKit.fillHoles(open)
        #expect(stats["filled_loops"] as? Int == 1)
        #expect(filled.faceCount == 10 + 4 && filled.vertexCount == 9)
        let (tooSmall, small) = try Trellis2SpatialKit.fillHoles(open, maxHolePerimeter: 0.01)
        #expect(small["filled_loops"] as? Int == 0 && tooSmall.faceCount == 10)
    }

    @Test func unifyFlipsAReversedFace() throws {
        var flipped = Self.cube
        flipped.faces.swapAt(0, 1)
        let (fixed, stats) = try Trellis2SpatialKit.unifyOrientations(flipped)
        // Each component follows its first face, here the reversed one, so the other eleven turn.
        #expect(stats["faces_flipped"] as? Int == 11)
        #expect(stats["orientation_consistent"] as? Bool == true)
        #expect(fixed.faceCount == 12)
    }

    @Test func remeshMakesAClosedShellAndRefusesBadInput() throws {
        let (shell, stats) = try Trellis2SpatialKit.remesh(Self.cube, resolution: 16)
        #expect(shell.faceCount > 0)
        #expect(stats["resolution"] as? Int == 16)
        #expect(throws: Trellis2SpatialKit.Failure.self) { try Trellis2SpatialKit.remesh(Self.cube, resolution: 0) }
    }
}

/// Parity with the native mlx-spatial build on the car (`RSI/trellis2-reference/repair/`, `dump_repair.py`,
/// journal 2026-871): remesh → clean → repair → fill → unify, as `export.py` runs them. Set
/// `TEST_RUNNER_TRELLIS2_MESH_REFERENCE` (the AM4c2 dump) and `TEST_RUNNER_TRELLIS2_REPAIR_REFERENCE`.
struct Trellis2SpatialKitParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var mesh: URL? { env["TRELLIS2_MESH_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_REPAIR_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { mesh != nil && reference != nil }

    static func load(_ folder: URL?, _ prefix: String) throws -> Trellis2Mesh {
        let base = try #require(folder)
        let v = try MLXErrorGuard.read(MLX.loadArray(url: base.appendingPathComponent("\(prefix)-vertices.npy")).reshaped(-1), as: Float.self)
        let f = try MLXErrorGuard.read(MLX.loadArray(url: base.appendingPathComponent("\(prefix)-faces.npy")).asType(.int32).reshaped(-1), as: Int32.self)
        return Trellis2Mesh(vertices: v, faces: f)
    }

    static func check(_ mesh: Trellis2Mesh, _ prefix: String, _ seconds: Double) throws {
        let expected = try load(reference, prefix)
        let worst = zip(mesh.vertices, expected.vertices).map { abs($0 - $1) }.max() ?? 0
        print("TRELLIS2-SK", prefix, mesh.vertexCount, "vertices", mesh.faceCount, "faces, max |Δv|", worst,
              String(format: "%.2fs", seconds))
        #expect(mesh.faces == expected.faces, "\(prefix) faces")
        #expect(mesh.vertices.count == expected.vertices.count, "\(prefix) vertex count")
        #expect(worst < 1e-6, "\(prefix) vertices")
    }

    static func timed<T>(_ body: () throws -> T) rethrows -> (T, Double) {
        let start = Date()
        let value = try body()
        return (value, Date().timeIntervalSince(start))
    }

    @Test(.enabled(if: ready))
    func repairChainMatchesNative() throws {
        let source = try Self.load(Self.mesh, "clean")
        let ((remeshed, _), t1) = try Self.timed { try Trellis2SpatialKit.remesh(source, resolution: 512) }
        try Self.check(remeshed, "remesh", t1)
        let (cleaned, _) = remeshed.cleaned()
        try Self.check(cleaned, "remesh-clean", 0)
        let ((repaired, repairStats), t2) = try Self.timed { try Trellis2SpatialKit.repairNonmanifold(cleaned) }
        try Self.check(repaired, "repair", t2)
        #expect(repairStats["vertices_added"] as? Int == 28)
        let ((filled, _), t3) = try Self.timed { try Trellis2SpatialKit.fillHoles(repaired) }
        try Self.check(filled, "fill", t3)
        let ((unified, unifyStats), t4) = try Self.timed { try Trellis2SpatialKit.unifyOrientations(filled) }
        try Self.check(unified, "unify", t4)
        #expect(unifyStats["orientation_consistent"] as? Bool == true)
    }
}
