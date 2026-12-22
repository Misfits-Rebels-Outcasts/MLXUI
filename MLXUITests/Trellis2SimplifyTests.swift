import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c3b: the MLX QEM simplifier.
struct Trellis2SimplifyTests {
    /// `_cap_collapse_batch`: cheapest first, ties by id, stop before the budget is exceeded, never empty.
    @Test func capKeepsTheCheapestWithinTheBudget() {
        let costs: [Float] = [3, 1, 1, 2, 5]
        let counts: [Int32] = [2, 2, 2, 2, 2]
        #expect(Trellis2Simplify.cap([0, 1, 2, 3, 4], costs: costs, edgeFaceCounts: counts, faceBudget: 5) == [1, 2])
        #expect(Trellis2Simplify.cap([0, 4], costs: costs, edgeFaceCounts: counts, faceBudget: 1) == [0])
        #expect(Trellis2Simplify.cap([0], costs: costs, edgeFaceCounts: counts, faceBudget: 0).isEmpty)
    }

    /// A remeshed cube (a closed manifold shell) halves without opening it.
    @Test func simplifiesAClosedShellToTheTarget() throws {
        let (shell, _) = try Trellis2SpatialKit.remesh(Trellis2SpatialKitTests.cube, resolution: 24)
        let target = shell.faceCount / 2
        let (simple, stats) = try Trellis2Simplify.simplify(shell, targetFaces: target)
        #expect(stats.targetReached && simple.faceCount <= target && simple.faceCount > target / 2)
        let (_, fill) = try Trellis2SpatialKit.fillHoles(simple)
        #expect(fill["boundary_edges_before"] as? Int == 0)
    }

    @Test func aMeshAlreadyUnderTheTargetIsReturnedAsIs() throws {
        let (same, stats) = try Trellis2Simplify.simplify(Trellis2SpatialKitTests.cube, targetFaces: 100)
        #expect(same.faces == Trellis2SpatialKitTests.cube.faces && stats.rounds == 0 && stats.targetReached)
    }
}

/// Parity with mlx-spatial's `simplify_mesh_mlx_parallel_qem` and the rest of the export's mlx-qem branch on the car
/// (`RSI/trellis2-reference/simplify/`, `dump_simplify.py`, journal 2026-872). Set `TEST_RUNNER_TRELLIS2_REPAIR_REFERENCE`
/// (the AM4c3a dump, input) and `TEST_RUNNER_TRELLIS2_SIMPLIFY_REFERENCE`.
struct Trellis2SimplifyParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var repair: URL? { env["TRELLIS2_REPAIR_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_SIMPLIFY_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { repair != nil && reference != nil }

    static func check(_ mesh: Trellis2Mesh, _ prefix: String) throws -> Bool {
        let expected = try Trellis2SpatialKitParityTests.load(reference, prefix)
        let sameFaces = mesh.faces == expected.faces
        let worst = mesh.vertices.count == expected.vertices.count
            ? zip(mesh.vertices, expected.vertices).map { abs($0 - $1) }.max() ?? 0 : .infinity
        print("TRELLIS2-QEM", prefix, mesh.vertexCount, "vertices", mesh.faceCount, "faces (reference",
              expected.faceCount, ") identical faces:", sameFaces, "max |Δv|", worst)
        return sameFaces && worst < 1e-6
    }

    @Test(.enabled(if: ready))
    func simplifyChainMatchesTheReference() throws {
        let source = try Trellis2SpatialKitParityTests.load(Self.repair, "remesh-clean")
        GPU.resetPeakMemory()
        let start = Date()
        let (simple, stats) = try Trellis2Simplify.simplify(source)
        print("TRELLIS2-QEM", stats, String(format: "%.1fs", Date().timeIntervalSince(start)),
              String(format: "peak %.2f GB", Double(GPU.peakMemory) / 1e9))
        #expect(stats.rounds == 42 && stats.collapses == 960_246 && stats.targetReached)
        #expect(try Self.check(simple, "qem"))
        let finished = try Trellis2Simplify.finish(simple)
        #expect(try Self.check(finished, "qem-unify"))
    }
}
