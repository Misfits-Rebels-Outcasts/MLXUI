import Testing
import Foundation
import CoreGraphics
import ImageIO
import SceneKit
@testable import MLXUIKit

/// AM-HC2 — `GLBReader` and `GLBScene`, the in-chat 3D preview: a GLB from the app's own TRELLIS.2 writer reads back with
/// its vertices, faces and both textures; a hand-built GLB covers the parts our writer doesn't use (16-bit indices, no
/// normals, no material); broken files are refused with a sentence.
struct GLBReaderTests {

    /// The real writer on a small textured mesh: what the chat preview gets from `make_3d_model`.
    @Test func aTrellis2GLBReadsBackWithItsMeshAndTextures() throws {
        let mesh = Trellis2UVMesh(vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], faces: [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3],
                                  uvs: [0, 0, 1, 0, 0, 1, 1, 1], chartIDs: [0, 0, 0, 0], stats: [:])
        let size = 4
        let baked = Trellis2Texture.Baked(size: size, baseColor: [UInt8](repeating: 200, count: size * size * 4),
                                          metallicRoughness: [UInt8](repeating: 90, count: size * size * 3),
                                          coverage: [UInt8](repeating: 1, count: size * size), stats: [:])
        let model = try GLBReader.read(try Trellis2Texture.glb(mesh, texture: baked))
        #expect(model.primitives.count == 1)
        #expect(model.vertexCount == 4)
        #expect(model.faceCount == 4)
        let p = try #require(model.primitives.first)
        #expect(p.positions == Trellis2Texture.yUp(mesh.vertices))   // the writer's y-up turn
        #expect(p.indices == [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3])
        #expect(p.uvs?.count == 8)
        #expect(p.baseColor?.width == size && p.baseColor?.height == size)
        #expect(p.metallicRoughness?.width == size)
        let scene = GLBScene.scene(model)
        #expect(scene.rootNode.childNodes.flatMap(\.childNodes).compactMap(\.geometry).count == 1)
        #expect(scene.rootNode.childNodes.contains { $0.camera != nil })
    }

    @Test func aPlainGLBWithShortIndicesAndNoNormalsGetsComputedNormals() throws {
        let model = try GLBReader.read(Self.glb(indices16: [0, 1, 2]))
        let p = try #require(model.primitives.first)
        #expect(p.indices == [0, 1, 2])
        #expect(p.normals == nil && p.uvs == nil && p.baseColor == nil)
        #expect(GLBScene.normals(p.positions, indices: p.indices) == [0, 0, 1, 0, 0, 1, 0, 0, 1])
        let bounds = try #require(model.bounds)
        #expect(bounds.min == SIMD3(0, 0, 0) && bounds.max == SIMD3(1, 1, 0))
    }

    @Test func brokenFilesAreRefusedWithASentence() throws {
        func refusal(_ data: Data) -> String? {
            do { _ = try GLBReader.read(data); return nil } catch let f as GLBReader.Failure { return f.description } catch { return "\(error)" }
        }
        #expect(refusal(Data("hello world, not a model".utf8)) == "This isn't a GLB file.")
        let good = Self.glb(indices16: [0, 1, 2])
        #expect(refusal(good.prefix(good.count - 8)) == "The GLB file is cut short.")
        #expect(refusal(Self.glb(indices16: [0, 1, 7])) == "The GLB file has a face that points past its vertices.")
        #expect(GLBReader.Failure(description: "x").description == "x")
    }

    @Test func aMissingFileSaysSo() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("missing-\(UUID().uuidString).glb")
        #expect(throws: GLBReader.Failure(description: "The 3D file is no longer on disk.")) { try GLBReader.read(contentsOf: url) }
    }

    /// One triangle in z = 0, positions as floats, `uint16` indices, no material.
    static func glb(indices16: [UInt16]) -> Data {
        var bin = Data()
        for v: Float in [0, 0, 0, 1, 0, 0, 0, 1, 0] { withUnsafeBytes(of: v) { bin.append(contentsOf: $0) } }
        let indexOffset = bin.count
        for i in indices16 { withUnsafeBytes(of: i) { bin.append(contentsOf: $0) } }
        while bin.count % 4 != 0 { bin.append(0) }
        let json = """
        {"asset":{"version":"2.0"},"buffers":[{"byteLength":\(bin.count)}],
         "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":\(indexOffset),"byteLength":\(indices16.count * 2)}],
         "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                      {"bufferView":1,"componentType":5123,"count":\(indices16.count),"type":"SCALAR"}],
         "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]}
        """
        var jsonData = Data(json.utf8)
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        func word(_ v: Int) -> Data { withUnsafeBytes(of: UInt32(v).littleEndian) { Data($0) } }
        var out = Data("glTF".utf8) + word(2) + word(12 + 8 + jsonData.count + 8 + bin.count)
        out += word(jsonData.count) + Data("JSON".utf8) + jsonData
        out += word(bin.count) + Data([0x42, 0x49, 0x4E, 0x00]) + bin
        return out
    }
}
