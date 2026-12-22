import CoreGraphics
import Foundation
import MLX

/// TRELLIS.2 end to end (AM4e): photo → DINOv3 conditioning → sparse-structure, shape and texture flows → decoders →
/// mesh, remesh, simplify, UV unwrap, texture bake → GLB, as mlx-spatial's 512 pipeline and `export_ovoxel_glb` run them.
/// Each model is loaded, run and released before the next, so one 1.3B DiT is resident at a time. Nothing is written to
/// disk: the GLB comes back as bytes, so a cancelled run leaves no file behind.
nonisolated enum Trellis2Engine {
    nonisolated struct Settings: Sendable, Equatable, Hashable {
        var seed: UInt64 = 42
        /// Base colour and metallic/roughness texture side, in pixels.
        var textureSize: Int = 1024
        /// The simplifier's face target.
        var faceTarget: Int = 200_000

        static let textureSizes: ClosedRange<Int> = 256...2048
        static let faceTargets: ClosedRange<Int> = 10_000...500_000

        /// Throws `StageError.unsupportedSetting` naming the first setting out of range.
        func validated() throws -> Settings {
            guard Self.textureSizes.contains(textureSize), textureSize.nonzeroBitCount == 1 else {
                throw StageError.unsupportedSetting(setting: "texture size \(textureSize)")
            }
            guard Self.faceTargets.contains(faceTarget) else {
                throw StageError.unsupportedSetting(setting: "face target \(faceTarget)")
            }
            return self
        }
    }

    /// The run's steps in order, with the share of a typical run each takes (for a progress bar).
    nonisolated enum Step: Int, CaseIterable, Sendable {
        case prepare, condition, structure, shape, texture, decode, mesh, simplify, unwrap, bake

        var label: String {
            switch self {
            case .prepare: "Preparing the image"
            case .condition: "Reading the image"
            case .structure: "Finding the shape's outline"
            case .shape: "Generating the shape"
            case .texture: "Generating the surface"
            case .decode: "Decoding the voxels"
            case .mesh: "Building the mesh"
            case .simplify: "Simplifying the mesh"
            case .unwrap: "Unwrapping the textures"
            case .bake: "Baking the textures"
            }
        }

        var weight: Double {
            switch self {
            case .prepare: 0.02
            case .condition: 0.02
            case .structure: 0.08
            case .shape: 0.18
            case .texture: 0.18
            case .decode: 0.04
            case .mesh: 0.06
            case .simplify: 0.06
            case .unwrap: 0.26
            case .bake: 0.10
            }
        }

        /// Overall progress when this step is `fraction` done.
        func overall(_ fraction: Double) -> Double {
            Self.allCases.prefix(rawValue).reduce(0) { $0 + $1.weight } + weight * min(1, max(0, fraction))
        }
    }

    typealias Progress = (Step, Double) -> Void

    /// The GLB, plus the mesh and inpainted textures it was written from, for a preview without reading the GLB back.
    nonisolated struct Output: Sendable {
        var glb: Data
        var mesh: Trellis2UVMesh
        var texture: Trellis2Texture.Baked
    }

    static let decodeResolution = 512

    static func generate(image: CGImage, directory: URL, settings: Settings = Settings(),
                         progress: Progress = { _, _ in }) throws -> Output {
        let settings = try settings.validated()
        func check(_ step: Step) throws {
            try Task.checkCancellation()
            progress(step, 0)
        }

        try check(.prepare)
        let prepared = try Trellis2Image.prepare(image, matteDirectory: directory)

        try check(.condition)
        let cond = try Trellis2DINOEncoder(directory: directory).encode(rgb: prepared.rgb)
        try MLXErrorGuard.evaluate(cond)
        Memory.clearCache()

        // The reference seeds once and draws sparse, shape, then texture noise, each cast to the DiT's BF16.
        let random = MLXRandom.RandomState(seed: settings.seed)
        let flows = try Trellis2Flows(directory: directory)
        try check(.structure)
        let sparseSteps = flows.pipeline.sparse.steps
        let sparseNoise = MLXRandom.normal([1, 8, 16, 16, 16], key: random).asType(.bfloat16)
        let latent = try flows.sparseStructure(noise: sparseNoise, cond: cond) {
            progress(.structure, 0.8 * Double($0) / Double(max(1, sparseSteps)))
        }
        let voxels = try Trellis2Decoders.sparseStructure(directory: directory, latent: latent)
        guard voxels.count > 0 else { throw Trellis2Image.NoObject() }
        let coordinates = Self.coordinates(voxels)

        try check(.shape)
        let shapeSteps = flows.pipeline.shape.steps
        let shapeNoise = MLXRandom.normal([voxels.count, 32], key: random).asType(.bfloat16)
        let shapeLatent = try flows.shape(coordinates: coordinates, noise: shapeNoise, cond: cond) {
            progress(.shape, Double($0) / Double(max(1, shapeSteps)))
        }
        try MLXErrorGuard.evaluate(shapeLatent)

        try check(.texture)
        let textureSteps = flows.pipeline.texture.steps
        let textureNoise = MLXRandom.normal([voxels.count, 32], key: random).asType(.bfloat16)
        let textureLatent = try flows.texture(coordinates: coordinates, shape: shapeLatent, noise: textureNoise,
                                              cond: cond) {
            progress(.texture, Double($0) / Double(max(1, textureSteps)))
        }
        try MLXErrorGuard.evaluate(textureLatent)

        try check(.decode)
        let shape = try Trellis2Decoders.shape(directory: directory, voxels: voxels, features: shapeLatent)
        progress(.decode, 0.5)
        let (textureVoxels, attributes) = try Trellis2Decoders.texture(directory: directory, voxels: voxels,
                                                                       features: textureLatent, guide: shape.subdivisions)
        var batched: [Int32] = []
        batched.reserveCapacity(textureVoxels.count * 4)
        for index in 0..<textureVoxels.count {
            batched += [0, textureVoxels.zyx[3 * index], textureVoxels.zyx[3 * index + 1], textureVoxels.zyx[3 * index + 2]]
        }
        let flatAttributes = try MLXErrorGuard.read(attributes.asType(.float32).reshaped(-1), as: Float.self)
        Memory.clearCache()

        try check(.mesh)
        let (source, _) = try Trellis2Mesh.extract(voxels: shape.voxels, fields: shape.fields,
                                                   gridSize: decodeResolution).cleaned()
        guard source.faceCount > 0 else { throw Trellis2Image.NoObject() }
        Memory.clearCache()
        progress(.mesh, 0.3)
        let (remeshed, _) = try Trellis2SpatialKit.remesh(source, resolution: decodeResolution).0.cleaned()

        try check(.simplify)
        let simplified = try Trellis2Simplify.finish(Trellis2Simplify.simplify(remeshed, targetFaces: settings.faceTarget).0)
        Memory.clearCache()

        try check(.unwrap)
        let mesh = try Trellis2UV.unwrap(simplified, textureResolution: settings.textureSize)

        try check(.bake)
        let baked = try Trellis2Texture.bake(mesh, voxels: batched, attributes: flatAttributes, source: source,
                                             textureSize: settings.textureSize, decodeResolution: decodeResolution)
        progress(.bake, 0.6)
        let painted = try Trellis2Texture.inpaint(baked)
        let glb = try Trellis2Texture.glb(mesh, texture: painted)
        try Task.checkCancellation()
        progress(.bake, 1)
        return Output(glb: glb, mesh: mesh, texture: painted)
    }

    /// `[N, 4]` (batch 0, z, y, x) for the flows.
    static func coordinates(_ voxels: Trellis2Voxels) -> MLXArray {
        let zyx = MLXArray(voxels.zyx).reshaped(voxels.count, 3)
        return concatenated([MLXArray.zeros([voxels.count, 1], type: Int32.self), zyx], axis: 1)
    }
}
