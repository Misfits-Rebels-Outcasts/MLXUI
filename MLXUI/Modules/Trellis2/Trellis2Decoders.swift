import Foundation
import MLX
import MLXNN

/// TRELLIS.2's decoders for the 512 pipeline (AM4c1), ported from the reference `trellis2_sparse_structure.py`
/// (`_decode_sparse_structure_latent`, `extract_sparse_structure_coordinates`) and `trellis2_decode.py`
/// (`_run_sparse_unet_decoder_reference`). Each decoder is loaded, run and released in turn.
nonisolated enum Trellis2Decoders {
    static let sparseCheckpoint = "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
    static let shapeCheckpoint = "ckpts/shape_dec_next_dc_f16c32_fp16"
    static let textureCheckpoint = "ckpts/tex_dec_next_dc_f16c32_fp16"

    static func json(_ url: URL) throws -> [String: Any] {
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              let args = json["args"] as? [String: Any] else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 \(url.lastPathComponent) is unreadable")
        }
        return args.merging(["__name": json["name"] ?? ""]) { a, _ in a }
    }

    // MARK: - Sparse structure (dense conv3d)

    /// The 16³ latent `[1, 8, 16, 16, 16]` → occupied voxels at `resolution` (32 for the 512 pipeline): logits > 0 on
    /// the decoded 64³ grid, max-pooled 2×2×2, scan-line order.
    static func sparseStructure(directory: URL, latent: MLXArray, resolution: Int = 32) throws -> Trellis2Voxels {
        let logits: MLXArray = try autoreleasepool {
            let base = directory.appendingPathComponent(sparseCheckpoint)
            let args = try json(base.appendingPathExtension("json"))
            guard args["__name"] as? String == "SparseStructureDecoder", args["latent_channels"] as? Int == 8,
                  args["out_channels"] as? Int == 1, let channels = args["channels"] as? [Int], !channels.isEmpty,
                  let blocks = args["num_res_blocks"] as? Int else {
                throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 sparse structure decoder: unsupported config")
            }
            let middle = args["num_res_blocks_middle"] as? Int ?? 2
            let torso: DType = (args["use_fp16"] as? Bool ?? false) ? .float16 : .float32
            let w = try Trellis2Weights(url: base.appendingPathExtension("safetensors"))
            return try SparseStructureDecoder(weights: w, channels: channels, blocks: blocks, middle: middle, torso: torso)
                .decode(latent)
        }
        MLX.GPU.clearCache()
        return try occupied(logits: logits, resolution: resolution)
    }

    /// `[1, D, D, D, 1]` logits → voxels at `resolution`.
    static func occupied(logits: MLXArray, resolution: Int) throws -> Trellis2Voxels {
        let d = logits.dim(1)
        guard d.isMultiple(of: resolution) else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 decoded grid \(d) is not a multiple of \(resolution)")
        }
        let r = d / resolution
        let pooled = (logits.reshaped(resolution, r, resolution, r, resolution, r) .> 0)
            .asType(.int32).max(axes: [1, 3, 5])
        let mask = try MLXErrorGuard.read(pooled.reshaped(-1), as: Int32.self)
        var zyx: [Int32] = []
        for index in mask.indices where mask[index] != 0 {
            zyx += [Int32(index / (resolution * resolution)), Int32(index / resolution % resolution), Int32(index % resolution)]
        }
        return Trellis2Voxels(zyx: zyx)
    }

    /// NDHWC throughout; the reference's NCDHW transposes cancel out.
    struct SparseStructureDecoder {
        let weights: Trellis2Weights
        let channels: [Int]
        let blocks: Int
        let middle: Int
        let torso: DType

        /// `[O, I, kd, kh, kw]` → `[O, kd, kh, kw, I]`, in the input's dtype (`_conv3d_ncdhw`).
        func conv(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            let w = try weights.dense(prefix + ".weight", as: x.dtype).transposed(0, 2, 3, 4, 1)
            return try conv3d(x, w, padding: 1) + weights.dense(prefix + ".bias", as: x.dtype)
        }

        /// Channel LayerNorm in float32, returned in the input's dtype.
        func norm(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            let f = x.asType(.float32)
            let mean = f.mean(axis: -1, keepDims: true)
            let y = (f - mean) * rsqrt(f.variance(axis: -1, keepDims: true) + 1e-5)
            return try (y * weights.dense(prefix + ".weight") + weights.dense(prefix + ".bias")).asType(x.dtype)
        }

        func resblock(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            var h = try conv(silu(norm(x, prefix + ".norm1")), prefix + ".conv1")
            h = try conv(silu(norm(h, prefix + ".norm2")), prefix + ".conv2")
            return h.asType(x.dtype) + x
        }

        /// conv then 3D pixel shuffle ×2: channels `(c, f1, f2, f3)` → `(D·2+f1, H·2+f2, W·2+f3)`.
        func upsample(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            let h = try conv(x, prefix + ".conv")
            let (b, d, hh, w, c) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3), h.dim(4))
            return h.reshaped(b, d, hh, w, c / 8, 2, 2, 2).transposed(0, 1, 5, 2, 6, 3, 7, 4)
                .reshaped(b, d * 2, hh * 2, w * 2, c / 8)
        }

        /// `[1, 8, 16, 16, 16]` → logits `[1, 64, 64, 64, 1]`.
        func decode(_ latent: MLXArray) throws -> MLXArray {
            var h = try conv(latent.asType(.float32).transposed(0, 2, 3, 4, 1), "input_layer").asType(torso)
            for index in 0..<middle { h = try resblock(h, "middle_block.\(index)") }
            var block = 0
            for (level, _) in channels.enumerated() {
                for _ in 0..<blocks { h = try resblock(h, "blocks.\(block)"); block += 1 }
                if level < channels.count - 1 { h = try upsample(h, "blocks.\(block)"); block += 1 }
                try MLXErrorGuard.evaluate(h)
            }
            h = try silu(norm(h.asType(.float32), "out_layer.0"))
            let out = try conv(h, "out_layer.2")
            try MLXErrorGuard.evaluate(out)
            return out
        }
    }

    // MARK: - Shape and texture (sparse UNet)

    nonisolated struct Shape {
        let voxels: Trellis2Voxels
        /// `[M, 7]` FlexiDualGrid fields at the decoder's output voxels.
        let fields: MLXArray
        /// One `[Nᵢ, 8]` subdivision mask per up-block, for the texture decoder.
        let subdivisions: [[Bool]]
    }

    /// Shape SLat `[N, 32]` at `voxels` → FlexiDualGrid fields at 16× finer voxels (`FlexiDualGridVaeDecoder`).
    static func shape(directory: URL, voxels: Trellis2Voxels, features: MLXArray) throws -> Shape {
        let result: Shape = try autoreleasepool {
            let decoder = try SparseUNet(directory: directory, checkpoint: shapeCheckpoint,
                                         name: "FlexiDualGridVaeDecoder", outChannels: 7)
            let (out, fields, masks) = try decoder.run(voxels: voxels, features: features, guide: nil)
            return Shape(voxels: out, fields: fields, subdivisions: masks)
        }
        MLX.GPU.clearCache()
        return result
    }

    /// Texture SLat `[N, 32]` → `[M, 6]` PBR attributes in [0, 1] (`·0.5 + 0.5`) at the shape decoder's output voxels,
    /// following the shape decoder's subdivisions.
    static func texture(directory: URL, voxels: Trellis2Voxels, features: MLXArray, guide: [[Bool]]) throws
        -> (Trellis2Voxels, MLXArray) {
        let result: (Trellis2Voxels, MLXArray) = try autoreleasepool {
            let decoder = try SparseUNet(directory: directory, checkpoint: textureCheckpoint,
                                         name: "SparseUnetVaeDecoder", outChannels: 6)
            let (out, attributes, _) = try decoder.run(voxels: voxels, features: features, guide: guide)
            return (out, attributes * 0.5 + 0.5)
        }
        MLX.GPU.clearCache()
        return result
    }

    struct SparseUNet {
        let weights: Trellis2Weights
        let channels: [Int]
        let blocks: [Int]
        let predictsSubdivision: Bool

        init(directory: URL, checkpoint: String, name: String, outChannels: Int) throws {
            let base = directory.appendingPathComponent(checkpoint)
            let args = try json(base.appendingPathExtension("json"))
            func fail(_ what: String) -> Trellis2Weights.InvalidCheckpoint {
                Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 \(base.lastPathComponent): unsupported \(what)")
            }
            guard args["__name"] as? String == name else { throw fail("decoder type") }
            guard let channels = args["model_channels"] as? [Int], let blocks = args["num_blocks"] as? [Int],
                  channels.count == blocks.count, !channels.isEmpty else { throw fail("model_channels") }
            guard (args["block_type"] as? [String])?.allSatisfy({ $0 == "SparseConvNeXtBlock3d" }) == true else {
                throw fail("block_type")
            }
            guard (args["up_block_type"] as? [String])?.allSatisfy({ $0 == "SparseResBlockC2S3d" }) == true,
                  (args["up_block_type"] as? [String])?.count == channels.count - 1 else { throw fail("up_block_type") }
            guard args["latent_channels"] as? Int == 32, (args["out_channels"] as? Int ?? 7) == outChannels else {
                throw fail("channels")
            }
            self.channels = channels
            self.blocks = blocks
            predictsSubdivision = args["pred_subdiv"] as? Bool ?? (name == "FlexiDualGridVaeDecoder")
            weights = try Trellis2Weights(url: base.appendingPathExtension("safetensors"))
        }

        static func layerNorm(_ x: MLXArray, eps: Float) -> MLXArray {
            let mean = x.mean(axis: -1, keepDims: true)
            return (x - mean) / sqrt(square(x - mean).mean(axis: -1, keepDims: true) + eps)
        }

        func affineNorm(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            try Self.layerNorm(x, eps: 1e-6) * weights.dense(prefix + ".weight") + weights.dense(prefix + ".bias")
        }

        /// `_linear_chunked`: 16,384-row blocks.
        func linear(_ x: MLXArray, _ prefix: String) throws -> MLXArray {
            guard x.dim(0) > 16_384 else { return try weights.linear(x, prefix) }
            var parts: [MLXArray] = []
            for start in stride(from: 0, to: x.dim(0), by: 16_384) {
                let part = try weights.linear(x[start..<min(start + 16_384, x.dim(0))], prefix)
                try MLXErrorGuard.evaluate(part)
                parts.append(part)
            }
            return concatenated(parts, axis: 0)
        }

        func conv(_ x: MLXArray, _ prefix: String, neighbours: [Int32]) throws -> MLXArray {
            try Trellis2SparseConv.apply(x, neighbours: neighbours, weight: weights.dense(prefix + ".weight"),
                                         bias: weights.dense(prefix + ".bias"))
        }

        func convNeXt(_ x: MLXArray, _ prefix: String, neighbours: [Int32]) throws -> MLXArray {
            let c = try conv(x, prefix + ".conv", neighbours: neighbours)
            let hidden = try silu(linear(affineNorm(c, prefix + ".norm"), prefix + ".mlp.0"))
            return try linear(hidden, prefix + ".mlp.2") + x.asType(.float32)
        }

        func upBlock(_ x: MLXArray, _ prefix: String, voxels: Trellis2Voxels, neighbours: [Int32],
                     guide: [Bool]?, outChannels: Int) throws -> (Trellis2Voxels, MLXArray, [Bool]) {
            let mask: [Bool]
            if let guide {
                mask = guide
            } else {
                let logits = try linear(x.asType(.float32), prefix + ".to_subdiv")
                mask = try MLXErrorGuard.read((logits .> 0).asType(.int32).reshaped(-1), as: Int32.self).map { $0 != 0 }
            }
            var h = try silu(affineNorm(x.asType(.float32), prefix + ".norm1"))
            h = try conv(h, prefix + ".conv1", neighbours: neighbours)
            let (children, rows) = try voxels.subdivided(by: mask)
            let gather = MLXArray(rows)
            h = h.reshaped(voxels.count * 8, h.dim(1) / 8).take(gather, axis: 0)
            var skip = x.asType(.float32).reshaped(voxels.count * 8, x.dim(1) / 8).take(gather, axis: 0)
            h = silu(Self.layerNorm(h, eps: 1e-6))
            h = try conv(h, prefix + ".conv2", neighbours: children.neighbours())
            let width = skip.dim(1)
            guard width > 0, outChannels.isMultiple(of: width) else {
                throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 \(prefix): skip width \(width) → \(outChannels)")
            }
            skip = repeated(skip, count: outChannels / width, axis: 1)
            return (children, h + skip, mask)
        }

        /// Returns the output voxels, the output-layer features and the subdivision masks used.
        func run(voxels start: Trellis2Voxels, features: MLXArray, guide: [[Bool]]?) throws
            -> (Trellis2Voxels, MLXArray, [[Bool]]) {
            // As the reference: the input projection runs in the stored weight's dtype (FP16), then float32.
            var stored = DType.float32
            if case .dense(let w) = try weights.weight("from_latent.weight") { stored = w.dtype }
            var x = try weights.linear(features.asType(stored), "from_latent")
            var voxels = start
            var masks: [[Bool]] = []
            for level in 0..<blocks.count {
                try Task.checkCancellation()
                let neighbours = voxels.neighbours()
                for block in 0..<blocks[level] {
                    x = try convNeXt(x, "blocks.\(level).\(block)", neighbours: neighbours)
                    try MLXErrorGuard.evaluate(x)
                }
                guard level < blocks.count - 1 else { break }
                let levelGuide: [Bool]?
                if predictsSubdivision {
                    levelGuide = nil
                } else {
                    guard let guide, level < guide.count, guide[level].count == voxels.count * 8 else {
                        throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 texture decoder: missing shape subdivision \(level)")
                    }
                    levelGuide = guide[level]
                }
                let (next, features, mask) = try upBlock(x, "blocks.\(level).\(blocks[level])", voxels: voxels,
                    neighbours: neighbours, guide: levelGuide, outChannels: channels[level + 1])
                try MLXErrorGuard.evaluate(features)
                masks.append(mask)
                voxels = next
                x = features
            }
            let out = try linear(Self.layerNorm(x.asType(.float32), eps: 1e-5), "output_layer")
            try MLXErrorGuard.evaluate(out)
            return (voxels, out, masks)
        }
    }
}
