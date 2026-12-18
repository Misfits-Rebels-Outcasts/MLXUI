import Foundation
import MLX

/// The three TRELLIS.2 flow stages of the 512 pipeline (AM4b), each loading its DiT, sampling, and releasing it before
/// returning so only one 1.3B model is resident at a time (the reference keeps inference near 4.3 GB this way).
///
/// Noise is drawn by the caller, so tests can pass the reference's tensors. The engine (AM4e) draws it from one seed as
/// the reference does: `normal(shape)` cast to BF16, sparse structure first, then shape, then texture.
nonisolated struct Trellis2Flows {
    /// `pipeline.json`'s samplers and SLat normalisation, read once.
    nonisolated struct Pipeline: Sendable {
        let sparse: Trellis2Sampler
        let shape: Trellis2Sampler
        let texture: Trellis2Sampler
        let shapeMean: [Float], shapeStd: [Float]
        let textureMean: [Float], textureStd: [Float]

        init(directory: URL) throws {
            let url = directory.appendingPathComponent("pipeline.json")
            guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
                  json["name"] as? String == "Trellis2ImageTo3DPipeline",
                  let args = json["args"] as? [String: Any] else {
                throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 pipeline.json is not a Trellis2ImageTo3DPipeline")
            }
            sparse = try Trellis2Sampler(pipeline: json, key: "sparse_structure_sampler")
            shape = try Trellis2Sampler(pipeline: json, key: "shape_slat_sampler")
            texture = try Trellis2Sampler(pipeline: json, key: "tex_slat_sampler")
            func stats(_ key: String) throws -> ([Float], [Float]) {
                guard let section = args[key] as? [String: Any],
                      let mean = section["mean"] as? [NSNumber], let std = section["std"] as? [NSNumber],
                      mean.count == 32, std.count == 32 else {
                    throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 pipeline.json: unsupported \(key)")
                }
                return (mean.map(\.floatValue), std.map(\.floatValue))
            }
            (shapeMean, shapeStd) = try stats("shape_slat_normalization")
            (textureMean, textureStd) = try stats("tex_slat_normalization")
        }
    }

    static let sparseCheckpoint = "ss_flow_img_dit_1_3B_64_bf16"
    static let shapeCheckpoint = "slat_flow_img2shape_dit_1_3B_512_bf16"
    static let textureCheckpoint = "slat_flow_imgshape2tex_dit_1_3B_512_bf16"

    let directory: URL
    let pipeline: Pipeline

    init(directory: URL) throws {
        self.directory = directory
        pipeline = try Pipeline(directory: directory)
    }

    /// `noise` `[1, 8, 16, 16, 16]` → the sparse-structure latent of the same shape.
    func sparseStructure(noise: MLXArray, cond: MLXArray, progress: (Int) -> Void = { _ in }) throws -> MLXArray {
        let latent: MLXArray = try autoreleasepool {
            let model = try Trellis2FlowDiT(directory: directory, checkpoint: Self.sparseCheckpoint)
            let r = model.config.resolution, c = model.config.inChannels
            guard noise.shape == [1, c, r, r, r] else {
                throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 sparse noise must be [1, \(c), \(r), \(r), \(r)]")
            }
            let positions = Trellis2FlowDiT.gridPositions(resolution: r)
            return try pipeline.sparse.sample(noise, cond: cond, stdAxes: [1, 2, 3, 4], progress: progress) { x, t, cond in
                let tokens = x.reshaped(c, r * r * r).transposed(1, 0)
                let velocity = try model(tokens, positions: positions, t: t, cond: cond)
                return velocity.transposed(1, 0).reshaped(1, model.config.outChannels, r, r, r)
            }
        }
        MLX.GPU.clearCache()
        return latent
    }

    /// Shape SLat at the decoded voxels. `coordinates` `[N, 4]` (batch, z, y, x), `noise` `[N, 32]`. Returns the
    /// de-normalised features (`x·std + mean`, `_apply_slat_normalization`).
    func shape(coordinates: MLXArray, noise: MLXArray, cond: MLXArray, progress: (Int) -> Void = { _ in }) throws -> MLXArray {
        let sampled: MLXArray = try autoreleasepool {
            let model = try Trellis2FlowDiT(directory: directory, checkpoint: Self.shapeCheckpoint)
            let positions = coordinates[0..., 1...]
            return try pipeline.shape.sample(noise, cond: cond, stdAxes: [0], progress: progress) { x, t, cond in
                try model(x, positions: positions, t: t, cond: cond)
            }
        }
        MLX.GPU.clearCache()
        return Self.denormalize(sampled, mean: pipeline.shapeMean, std: pipeline.shapeStd)
    }

    /// Texture SLat on the shape's voxels. `shape` are the de-normalised shape features; the model sees them
    /// re-normalised and rounded to BF16 (`probe_texture_slat_forward_boundary` casts them to the input weight's dtype),
    /// concatenated after the `[N, 32]` noise. Returns de-normalised texture features.
    func texture(coordinates: MLXArray, shape: MLXArray, noise: MLXArray, cond: MLXArray,
                 progress: (Int) -> Void = { _ in }) throws -> MLXArray {
        let normalizedShape = Self.normalize(shape, mean: pipeline.shapeMean, std: pipeline.shapeStd).asType(.bfloat16)
        let sampled: MLXArray = try autoreleasepool {
            let model = try Trellis2FlowDiT(directory: directory, checkpoint: Self.textureCheckpoint)
            let positions = coordinates[0..., 1...]
            return try pipeline.texture.sample(noise, cond: cond, stdAxes: [0], progress: progress) { x, t, cond in
                try model(concatenated([x, normalizedShape.asType(x.dtype)], axis: 1), positions: positions, t: t, cond: cond)
            }
        }
        MLX.GPU.clearCache()
        return Self.denormalize(sampled, mean: pipeline.textureMean, std: pipeline.textureStd)
    }

    static func denormalize(_ x: MLXArray, mean: [Float], std: [Float]) -> MLXArray {
        x.asType(.float32) * MLXArray(std).reshaped(1, -1) + MLXArray(mean).reshaped(1, -1)
    }

    static func normalize(_ x: MLXArray, mean: [Float], std: [Float]) -> MLXArray {
        (x.asType(.float32) - MLXArray(mean).reshaped(1, -1)) / MLXArray(std).reshaped(1, -1)
    }
}
