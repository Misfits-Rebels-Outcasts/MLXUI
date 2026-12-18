import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c3c: the reference UV unwrap.
struct Trellis2UVTests {
    /// A remeshed cube unwraps into flip-free, overlap-free charts inside [0, 1], every corner keeping its position.
    @Test func unwrapsAClosedShellIntoValidCharts() throws {
        let (shell, _) = try Trellis2SpatialKit.remesh(Trellis2SpatialKitTests.cube, resolution: 24)
        let uv = try Trellis2UV.unwrap(shell, textureResolution: 256)
        #expect(uv.faceCount == shell.faceCount && uv.vertexCount >= shell.vertexCount)
        #expect(uv.uvs.allSatisfy { $0 >= 0 && $0 <= 1 })
        for corner in 0..<uv.faces.count {
            let out = Int(uv.faces[corner]), source = Int(shell.faces[corner])
            #expect(Array(uv.vertices[(3 * out)..<(3 * out + 3)]) == Array(shell.vertices[(3 * source)..<(3 * source + 3)]))
        }
        let metrics = try Trellis2UV.metrics(uv)
        #expect(metrics["uv_flipped_count"] == 0 && metrics["uv_overlap_count"] == 0)
        #expect((uv.stats["parameterize.chart_count"] ?? 0) >= 1)
    }

    /// Seam assembly orders output vertices by `chart · V + vertex` and takes the first corner's UV, as `np.unique`.
    @Test func assemblySplitsSharedVerticesByChart() {
        let quad = Trellis2Mesh(vertices: [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], faces: [0, 1, 2, 0, 2, 3])
        let corners: [Double] = [0, 0, 0.4, 0, 0.4, 0.4,  0.6, 0, 1, 0.4, 0.6, 0.4]
        let uv = Trellis2UV.assemble(quad, charts: [1, 0], cornerUVs: corners, stats: [:])
        #expect(uv.vertexCount == 6)
        #expect(uv.faces == [3, 4, 5, 0, 1, 2])
        #expect(uv.uvs == [0.6, 0, 1, 0.4, 0.6, 0.4, 0, 0, 0.4, 0, 0.4, 0.4])
    }
}

/// Parity with mlx-spatial's `make_reference_uvs` on the car's simplified mesh (`RSI/trellis2-reference/uv/`,
/// `dump_uv.py`, journal 2026-873; the reference is deterministic run to run). Set
/// `TEST_RUNNER_TRELLIS2_SIMPLIFY_REFERENCE` (the AM4c3b dump, input) and `TEST_RUNNER_TRELLIS2_UV_REFERENCE`.
struct Trellis2UVParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var simplify: URL? { env["TRELLIS2_SIMPLIFY_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_UV_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { simplify != nil && reference != nil }

    @Test(.enabled(if: ready))
    func unwrapMatchesTheReference() throws {
        let source = try Trellis2SpatialKitParityTests.load(Self.simplify, "qem-unify")
        let start = Date()
        let uv = try Trellis2UV.unwrap(source, textureResolution: 1024)
        let seconds = Date().timeIntervalSince(start)
        let expected = try Trellis2SpatialKitParityTests.load(Self.reference, "uv")
        let base = try #require(Self.reference)
        let expectedUVs = try MLXErrorGuard.read(
            MLX.loadArray(url: base.appendingPathComponent("uv-uvs.npy")).reshaped(-1), as: Float.self)
        let worstUV = uv.uvs.count == expectedUVs.count ? zip(uv.uvs, expectedUVs).map { abs($0 - $1) }.max() ?? 0 : .infinity
        let metrics = try Trellis2UV.metrics(uv)
        print("TRELLIS2-UV", uv.vertexCount, "vertices", uv.faceCount, "faces,",
              Int(uv.stats["parameterize.chart_count"] ?? -1), "charts, max |Δuv|", worstUV,
              String(format: "%.1fs", seconds), metrics.filter { $0.key.hasPrefix("uv_") })
        #expect(uv.faces == expected.faces)
        #expect(uv.vertices == expected.vertices)
        #expect(worstUV == 0)
        #expect(uv.stats["parameterize.chart_count"] == 433 && uv.stats["compute_charts.chart_count"] == 228)
        #expect(metrics["uv_flipped_count"] == 0 && metrics["uv_overlap_count"] == 0)
    }
}
