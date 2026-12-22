import Foundation
import ImageIO
import SceneKit
import simd

/// AM-HC2 — a reader for binary glTF (GLB), enough to preview a textured mesh: every triangle primitive's positions,
/// normals, first UV set and indices, plus its material's base-colour and metallic-roughness images. SceneKit has no GLB
/// reader. Anything outside that subset (sparse accessors, external buffers, Draco) is refused with a sentence, never
/// half-drawn. Node transforms are not applied: TRELLIS.2 writes one mesh at the origin (`Trellis2Texture.glb`).
nonisolated enum GLBReader {

    struct Failure: Error, Equatable, CustomStringConvertible {
        let description: String
    }

    struct Primitive: @unchecked Sendable {
        /// x, y, z per vertex (glTF is y-up).
        var positions: [Float]
        var normals: [Float]?
        var uvs: [Float]?
        var indices: [UInt32]
        var baseColor: CGImage?
        /// glTF packing: G roughness, B metallic.
        var metallicRoughness: CGImage?
        var metallicFactor: Double = 1
        var roughnessFactor: Double = 1
    }

    struct Model: @unchecked Sendable {
        var primitives: [Primitive]
        var vertexCount: Int { primitives.reduce(0) { $0 + $1.positions.count / 3 } }
        var faceCount: Int { primitives.reduce(0) { $0 + $1.indices.count / 3 } }
        /// Axis-aligned bounds over every primitive; `nil` for an empty model.
        var bounds: (min: SIMD3<Float>, max: SIMD3<Float>)? {
            var low = SIMD3<Float>(repeating: .infinity), high = SIMD3<Float>(repeating: -.infinity)
            for p in primitives {
                for v in stride(from: 0, to: p.positions.count - 2, by: 3) {
                    let point = SIMD3(p.positions[v], p.positions[v + 1], p.positions[v + 2])
                    low = simd_min(low, point); high = simd_max(high, point)
                }
            }
            return low.x.isFinite ? (low, high) : nil
        }
    }

    /// A preview never needs more than this; a larger file is refused before it is read.
    static let maxBytes = 512 * 1_048_576

    static func read(contentsOf url: URL) throws -> Model {
        let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        guard size <= maxBytes else { throw Failure(description: "The 3D file is too large to preview.") }
        let data: Data
        do { data = try Data(contentsOf: url) } catch { throw Failure(description: "The 3D file is no longer on disk.") }
        return try read(data)
    }

    static func read(_ data: Data) throws -> Model {
        let bytes = [UInt8](data)
        func word(_ at: Int) -> Int {
            Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24
        }
        guard bytes.count >= 20, word(0) == 0x4654_6C67 else { throw Failure(description: "This isn't a GLB file.") }
        guard word(4) == 2 else { throw Failure(description: "Only glTF 2.0 files can be previewed.") }
        let jsonLength = word(12)
        guard word(16) == 0x4E4F_534A, 20 + jsonLength <= bytes.count,
              let json = try? JSONSerialization.jsonObject(with: Data(bytes[20..<(20 + jsonLength)])) as? [String: Any]
        else { throw Failure(description: "The GLB file's description can't be read.") }
        var bin: ArraySlice<UInt8> = []
        let binHeader = 20 + jsonLength
        if binHeader + 8 <= bytes.count, word(binHeader + 4) == 0x004E_4942 {
            let start = binHeader + 8, length = word(binHeader)
            guard start + length <= bytes.count else { throw Failure(description: "The GLB file is cut short.") }
            bin = bytes[start..<(start + length)]
        }
        return try Document(json: json, bin: bin).model()
    }

    // MARK: - The JSON half

    private struct Document {
        let json: [String: Any]
        let bin: ArraySlice<UInt8>

        func list(_ key: String) -> [[String: Any]] { json[key] as? [[String: Any]] ?? [] }

        func model() throws -> Model {
            var primitives: [Primitive] = []
            var images: [Int: CGImage?] = [:]
            for mesh in list("meshes") {
                for primitive in mesh["primitives"] as? [[String: Any]] ?? [] {
                    if let mode = primitive["mode"] as? Int, mode != 4 { continue }   // triangles only
                    guard primitive["extensions"] == nil else {
                        throw Failure(description: "This GLB uses compression the preview can't read.")
                    }
                    let attributes = primitive["attributes"] as? [String: Int] ?? [:]
                    guard let position = attributes["POSITION"] else { continue }
                    let positions = try floats(position, components: 3)
                    let vertexCount = positions.count / 3
                    let normals = try attributes["NORMAL"].map { try floats($0, components: 3) }
                    let uvs = try attributes["TEXCOORD_0"].map { try floats($0, components: 2) }
                    let indices = try primitive["indices"].flatMap { $0 as? Int }.map(self.indices)
                        ?? (0..<UInt32(vertexCount)).map { $0 }
                    guard indices.allSatisfy({ Int($0) < vertexCount }) else {
                        throw Failure(description: "The GLB file has a face that points past its vertices.")
                    }
                    var out = Primitive(positions: positions,
                                        normals: normals?.count == positions.count ? normals : nil,
                                        uvs: uvs?.count == vertexCount * 2 ? uvs : nil,
                                        indices: indices)
                    if let m = primitive["material"] as? Int, m < list("materials").count,
                       let pbr = list("materials")[m]["pbrMetallicRoughness"] as? [String: Any] {
                        func image(_ key: String) -> CGImage? {
                            guard let t = (pbr[key] as? [String: Any])?["index"] as? Int else { return nil }
                            if let cached = images[t] { return cached }
                            let decoded = texture(t)
                            images[t] = decoded
                            return decoded
                        }
                        out.baseColor = image("baseColorTexture")
                        out.metallicRoughness = image("metallicRoughnessTexture")
                        out.metallicFactor = pbr["metallicFactor"] as? Double ?? 1
                        out.roughnessFactor = pbr["roughnessFactor"] as? Double ?? 1
                    }
                    primitives.append(out)
                }
            }
            guard !primitives.isEmpty else { throw Failure(description: "The GLB file has no triangles to show.") }
            return Model(primitives: primitives)
        }

        /// The bytes of a buffer view (only buffer 0, the GLB's own BIN chunk).
        func view(_ index: Int) throws -> (bytes: ArraySlice<UInt8>, stride: Int?) {
            let views = list("bufferViews")
            guard index < views.count else { throw Failure(description: "The GLB file names a missing buffer view.") }
            let v = views[index]
            guard (v["buffer"] as? Int ?? 0) == 0, list("buffers").first?["uri"] == nil else {
                throw Failure(description: "This glTF keeps its data in another file; only a self-contained GLB can be previewed.")
            }
            let offset = v["byteOffset"] as? Int ?? 0, length = v["byteLength"] as? Int ?? 0
            guard offset >= 0, length >= 0, offset + length <= bin.count else {
                throw Failure(description: "The GLB file is cut short.")
            }
            let start = bin.startIndex + offset
            return (bin[start..<(start + length)], v["byteStride"] as? Int)
        }

        func accessor(_ index: Int) throws -> [String: Any] {
            let accessors = list("accessors")
            guard index < accessors.count else { throw Failure(description: "The GLB file names a missing accessor.") }
            let a = accessors[index]
            guard a["sparse"] == nil else { throw Failure(description: "This GLB uses sparse data the preview can't read.") }
            return a
        }

        func floats(_ index: Int, components: Int) throws -> [Float] {
            let a = try accessor(index)
            guard a["componentType"] as? Int == 5126, let count = a["count"] as? Int, let v = a["bufferView"] as? Int else {
                throw Failure(description: "The GLB file stores its vertices in a form the preview can't read.")
            }
            let (bytes, stride) = try view(v)
            let offset = a["byteOffset"] as? Int ?? 0, step = stride ?? components * 4
            guard count == 0 || offset + (count - 1) * step + components * 4 <= bytes.count else {
                throw Failure(description: "The GLB file is cut short.")
            }
            var out = [Float](repeating: 0, count: count * components)
            bytes.withUnsafeBytes { raw in
                for i in 0..<count {
                    for c in 0..<components {
                        out[i * components + c] = raw.loadUnaligned(fromByteOffset: offset + i * step + c * 4, as: Float.self)
                    }
                }
            }
            return out
        }

        func indices(_ index: Int) throws -> [UInt32] {
            let a = try accessor(index)
            guard let count = a["count"] as? Int, let v = a["bufferView"] as? Int,
                  let width = [5121: 1, 5123: 2, 5125: 4][a["componentType"] as? Int ?? 0] else {
                throw Failure(description: "The GLB file stores its faces in a form the preview can't read.")
            }
            let (bytes, _) = try view(v)
            let offset = a["byteOffset"] as? Int ?? 0
            guard offset + count * width <= bytes.count else { throw Failure(description: "The GLB file is cut short.") }
            var out = [UInt32](repeating: 0, count: count)
            bytes.withUnsafeBytes { raw in
                for i in 0..<count {
                    let at = offset + i * width
                    switch width {
                    case 1: out[i] = UInt32(raw[at])
                    case 2: out[i] = UInt32(raw.loadUnaligned(fromByteOffset: at, as: UInt16.self))
                    default: out[i] = raw.loadUnaligned(fromByteOffset: at, as: UInt32.self)
                    }
                }
            }
            return out
        }

        /// A texture's image, decoded from its embedded PNG/JPEG; `nil` when it can't be (the model still shows, untextured).
        func texture(_ index: Int) -> CGImage? {
            let textures = list("textures"), images = list("images")
            guard index < textures.count, let source = textures[index]["source"] as? Int, source < images.count,
                  let v = images[source]["bufferView"] as? Int, let (bytes, _) = try? view(v),
                  let decoder = CGImageSourceCreateWithData(Data(bytes) as CFData, nil) else { return nil }
            return CGImageSourceCreateImageAtIndex(decoder, 0, nil)
        }
    }
}

/// AM-HC2 — a SceneKit scene for a `GLBReader.Model`, framed so the whole model is in view.
nonisolated enum GLBScene {

    static func scene(_ model: GLBReader.Model) -> SCNScene {
        let scene = SCNScene()
        let root = SCNNode()
        for primitive in model.primitives { root.addChildNode(SCNNode(geometry: geometry(primitive))) }
        scene.rootNode.addChildNode(root)
        guard let bounds = model.bounds else { return scene }
        let center = (bounds.min + bounds.max) / 2
        let radius = max(simd_length(bounds.max - bounds.min) / 2, 0.001)
        root.position = SCNVector3(-center.x, -center.y, -center.z)
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.zNear = Double(radius) * 0.01
        camera.camera?.zFar = Double(radius) * 20
        let direction = simd_normalize(SIMD3<Float>(0.9, 0.6, 1.4))
        let at = direction * radius * 2.2
        camera.position = SCNVector3(at.x, at.y, at.z)
        camera.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(camera)
        return scene
    }

    static func geometry(_ p: GLBReader.Primitive) -> SCNGeometry {
        let vertexCount = p.positions.count / 3
        var sources = [source(p.positions, .vertex, components: 3)]
        sources.append(source(p.normals ?? normals(p.positions, indices: p.indices), .normal, components: 3))
        if let uvs = p.uvs { sources.append(source(uvs, .texcoord, components: 2)) }
        let element = SCNGeometryElement(data: p.indices.withUnsafeBytes { Data($0) }, primitiveType: .triangles,
                                         primitiveCount: p.indices.count / 3, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: sources, elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .physicallyBased
        material.isDoubleSided = true
        if vertexCount > 0, p.uvs != nil, let base = p.baseColor { material.diffuse.contents = base }
        else { material.diffuse.contents = CGColor(gray: 0.75, alpha: 1) }
        if p.uvs != nil, let packed = p.metallicRoughness {
            material.roughness.contents = channel(packed, 1)
            material.metalness.contents = channel(packed, 2)
        } else {
            material.roughness.contents = NSNumber(value: p.roughnessFactor)
            material.metalness.contents = NSNumber(value: p.metallicFactor)
        }
        geometry.materials = [material]
        return geometry
    }

    private static func source(_ values: [Float], _ semantic: SCNGeometrySource.Semantic, components: Int) -> SCNGeometrySource {
        SCNGeometrySource(data: values.withUnsafeBytes { Data($0) }, semantic: semantic,
                          vectorCount: values.count / components, usesFloatComponents: true,
                          componentsPerVector: components, bytesPerComponent: 4, dataOffset: 0,
                          dataStride: components * 4)
    }

    /// Vertex normals from the triangles, for a file that has none.
    static func normals(_ positions: [Float], indices: [UInt32]) -> [Float] {
        var sums = [SIMD3<Float>](repeating: .zero, count: positions.count / 3)
        func point(_ i: UInt32) -> SIMD3<Float> {
            let k = Int(i) * 3
            return SIMD3(positions[k], positions[k + 1], positions[k + 2])
        }
        for f in stride(from: 0, to: indices.count - 2, by: 3) {
            let (a, b, c) = (indices[f], indices[f + 1], indices[f + 2])
            let n = simd_cross(point(b) - point(a), point(c) - point(a))
            sums[Int(a)] += n; sums[Int(b)] += n; sums[Int(c)] += n
        }
        return sums.flatMap { v -> [Float] in
            let u = simd_length(v) > 0 ? simd_normalize(v) : SIMD3<Float>(0, 1, 0)
            return [u.x, u.y, u.z]
        }
    }

    /// One channel of an image as a grey image (SceneKit reads roughness and metalness from a grey map).
    static func channel(_ image: CGImage, _ index: Int) -> CGImage? {
        let w = image.width, h = image.height
        guard let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              let grey = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                   space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue),
              let src = context.data?.assumingMemoryBound(to: UInt8.self),
              let dst = grey.data?.assumingMemoryBound(to: UInt8.self) else { return nil }
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        for i in 0..<(w * h) { dst[i] = src[i * 4 + index] }
        return grey.makeImage()
    }
}
