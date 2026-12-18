import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4c3d: the Metal texture bake, Telea postprocess and GLB writer.
struct Trellis2TextureTests {
    /// glTF is y-up; TRELLIS is z-up: (x, y, z) → (x, z, −y).
    @Test func yUpSwapsTheAxes() {
        #expect(Trellis2Texture.yUp([1, 2, 3, -4, 5, 6]) == [1, 3, -2, -4, 6, -5])
    }

    /// A one-colour voxel block baked onto a cube inside it: every sampled texel takes the colour, Telea fills the rest,
    /// and the GLB is a valid 2.0 container naming the TRELLIS.2 mesh.
    @Test func bakesAndWritesAGLB() throws {
        var voxels: [Int32] = [], attributes: [Float] = []
        for x in 240..<272 { for y in 240..<272 { for z in 240..<272 {
            voxels += [0, Int32(x), Int32(y), Int32(z)]
            attributes += [1, 0.5, 0, 1, 0.25, 1]
        } } }
        // A cube spanning those voxels in the [-0.5, 0.5] grid: voxel i covers [i/512 − 0.5, (i+1)/512 − 0.5].
        let cube = Trellis2Mesh(vertices: Trellis2SpatialKitTests.cube.vertices.map { ($0 * 30 + 241) / 512 - 0.5 },
                                faces: Trellis2SpatialKitTests.cube.faces)
        let uv = try Trellis2UV.unwrap(cube, textureResolution: 64)
        let baked = try Trellis2Texture.bake(uv, voxels: voxels, attributes: attributes, source: cube, textureSize: 64)
        let sampled = baked.coverage.indices.filter { baked.coverage[$0] == 1 }
        #expect(!sampled.isEmpty)
        // 0.5 lands on 127 or 128 depending on the interpolation's rounding.
        func orange(_ texel: ArraySlice<UInt8>) -> Bool {
            let c = Array(texel)
            return c[0] == 255 && (127...128).contains(c[1]) && c[2] == 0 && c[3] == 255
        }
        for texel in sampled { #expect(orange(baked.baseColor[(4 * texel)..<(4 * texel + 4)])) }
        let painted = try Trellis2Texture.inpaint(baked)
        for texel in sampled { #expect(painted.baseColor[(4 * texel)..<(4 * texel + 4)] == baked.baseColor[(4 * texel)..<(4 * texel + 4)]) }
        let glb = try Trellis2Texture.glb(uv, texture: painted)
        #expect(glb.prefix(4) == Data("glTF".utf8))
        #expect(glb.count == Int(glb[8]) | Int(glb[9]) << 8 | Int(glb[10]) << 16 | Int(glb[11]) << 24)
        #expect(String(decoding: glb, as: UTF8.self).contains("TRELLIS2_TexturedMesh"))
    }
}

/// Parity with mlx-spatial's production export on the car (`RSI/trellis2-reference/export/`, `dump_export.py`, journal
/// 2026-874): the reference's full `export_ovoxel_glb` and its hand-run bake → Telea → GLB give the same bytes, so this
/// runs the Swift stages on the AM4c3c UV mesh and compares the textures and the GLB. Set
/// `TEST_RUNNER_TRELLIS2_DECODER_REFERENCE`, `TEST_RUNNER_TRELLIS2_MESH_REFERENCE`, `TEST_RUNNER_TRELLIS2_UV_REFERENCE`
/// and `TEST_RUNNER_TRELLIS2_EXPORT_REFERENCE`.
struct Trellis2TextureParityTests {
    static let env = ProcessInfo.processInfo.environment
    static func folder(_ key: String) -> URL? { env[key].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool {
        ["TRELLIS2_DECODER_REFERENCE", "TRELLIS2_MESH_REFERENCE", "TRELLIS2_UV_REFERENCE", "TRELLIS2_EXPORT_REFERENCE"]
            .allSatisfy { env[$0] != nil }
    }

    static func bytes(_ name: String) throws -> [UInt8] {
        let base = try #require(folder("TRELLIS2_EXPORT_REFERENCE"))
        return try MLXErrorGuard.read(MLX.loadArray(url: base.appendingPathComponent(name)).reshaped(-1), as: UInt8.self)
    }

    static func maxResidentGB() -> Double {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        return Double(usage.ru_maxrss) / 1e9  // bytes on macOS
    }

    @Test(.enabled(if: ready))
    func bakeTeleaAndGLBMatchTheReference() throws {
        let decoders = try #require(Self.folder("TRELLIS2_DECODER_REFERENCE"))
        let voxels = try MLXErrorGuard.read(
            MLX.loadArray(url: decoders.appendingPathComponent("tex-coords.npy")).reshaped(-1), as: Int32.self)
        let attributes = try MLXErrorGuard.read(
            MLX.loadArray(url: decoders.appendingPathComponent("tex-attributes.npy")).reshaped(-1), as: Float.self)
        let source = try Trellis2SpatialKitParityTests.load(Self.folder("TRELLIS2_MESH_REFERENCE"), "clean")
        let reference = try Trellis2SpatialKitParityTests.load(Self.folder("TRELLIS2_UV_REFERENCE"), "uv")
        let uvBase = try #require(Self.folder("TRELLIS2_UV_REFERENCE"))
        let uvs = try MLXErrorGuard.read(MLX.loadArray(url: uvBase.appendingPathComponent("uv-uvs.npy")).reshaped(-1),
                                         as: Float.self)
        let mesh = Trellis2UVMesh(vertices: reference.vertices, faces: reference.faces, uvs: uvs, chartIDs: [], stats: [:])

        var start = Date()
        let baked = try Trellis2Texture.bake(mesh, voxels: voxels, attributes: attributes, source: source)
        let bakeSeconds = Date().timeIntervalSince(start)
        #expect(baked.baseColor == (try Self.bytes("stage-raw_base_color_rgba.npy")), "raw base colour")
        #expect(baked.metallicRoughness == (try Self.bytes("stage-raw_metallic_roughness.npy")), "raw metallic/roughness")
        #expect(baked.coverage == (try Self.bytes("stage-raw_coverage_status.npy")), "coverage")

        start = Date()
        let painted = try Trellis2Texture.inpaint(baked)
        let teleaSeconds = Date().timeIntervalSince(start)
        #expect(painted.baseColor == (try Self.bytes("stage-base_color_rgba.npy")), "inpainted base colour")
        #expect(painted.metallicRoughness == (try Self.bytes("stage-metallic_roughness.npy")), "inpainted metallic/roughness")

        let glb = try Trellis2Texture.glb(mesh, texture: painted)
        let expected = try Data(contentsOf: try #require(Self.folder("TRELLIS2_EXPORT_REFERENCE")).appendingPathComponent("car.glb"))
        print("TRELLIS2-TEX bake", String(format: "%.1fs", bakeSeconds), "telea", String(format: "%.1fs", teleaSeconds),
              "GLB", glb.count, "bytes (reference", expected.count, ") identical:", glb == expected,
              "sampled", Int(baked.stats["exact_sampled_texel_count"] ?? -1), "process max RSS",
              String(format: "%.2f GB", Self.maxResidentGB()))
        #expect(glb == expected)
    }
}
