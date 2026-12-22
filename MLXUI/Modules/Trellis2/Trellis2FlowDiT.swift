import Foundation
import MLX
import MLXNN

/// One of TRELLIS.2's three 1.3B flow transformers (AM4b): the sparse-structure DiT (dense 16³ grid of 8-channel
/// latents) and the shape and texture SLat DiTs (one token per occupied voxel). All three are the same
/// `ModulatedTransformerCrossBlock` stack, so one implementation serves them; only the token source differs. Ported from
/// the reference `trellis2_sparse_structure.py` / `trellis2_slat.py` (mlx-spatial 35b3768): float32 activations,
/// shared adaLN modulation plus a per-block offset, multi-head RMS-normalised q/k, 3D RoPE on interleaved pairs, full
/// self-attention (query-blocked past 4,096 tokens), cross-attention to the DINOv3 tokens, tanh-GELU MLP.
nonisolated struct Trellis2FlowDiT {
    nonisolated struct Config: Sendable, Equatable {
        let name: String
        let resolution: Int
        let inChannels: Int
        let outChannels: Int
        let modelChannels: Int
        let condChannels: Int
        let blocks: Int
        let heads: Int
        var headDim: Int { modelChannels / heads }

        /// Reads the checkpoint's `<name>.json` and refuses, by field, any architecture this port does not implement.
        init(url: URL) throws {
            func fail(_ field: String) -> Trellis2Weights.InvalidCheckpoint {
                Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 \(url.lastPathComponent): unsupported \(field)")
            }
            guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
                  let args = json["args"] as? [String: Any] else { throw fail("layout") }
            func int(_ key: String) throws -> Int {
                guard let value = args[key] as? Int, value > 0 else { throw fail(key) }
                return value
            }
            name = json["name"] as? String ?? url.lastPathComponent
            resolution = try int("resolution")
            inChannels = try int("in_channels")
            outChannels = try int("out_channels")
            modelChannels = try int("model_channels")
            condChannels = try int("cond_channels")
            blocks = try int("num_blocks")
            heads = try int("num_heads")
            guard modelChannels.isMultiple(of: heads), (modelChannels / heads).isMultiple(of: 2),
                  modelChannels / heads / 2 / 3 > 0 else { throw fail("num_heads") }
            guard args["pe_mode"] as? String == "rope" else { throw fail("pe_mode") }
            guard args["share_mod"] as? Bool == true else { throw fail("share_mod") }
            guard args["qk_rms_norm"] as? Bool == true else { throw fail("qk_rms_norm") }
            guard args["qk_rms_norm_cross"] as? Bool == true else { throw fail("qk_rms_norm_cross") }
            guard (args["image_attn_mode"] as? String ?? "cross") == "cross" else { throw fail("image_attn_mode") }
            guard (args["mlp_ratio"] as? Double).map({ Int($0 * Double(modelChannels)) }) != nil else { throw fail("mlp_ratio") }
        }
    }

    struct TooManyTokens: LocalizedError {
        let count: Int
        var errorDescription: String? {
            "The object is too detailed to reconstruct (\(count) voxels; the limit is \(Trellis2FlowDiT.tokenLimit))."
        }
    }

    /// Reference guards (`SLAT_DENSE_SELF_ATTN_THRESHOLD`, `SLAT_FULL_SELF_ATTN_TOKEN_LIMIT`, `…_QUERY_CHUNK_SIZE`).
    static let denseAttentionLimit = 4096
    static let tokenLimit = 49_152
    static let queryBlock = 512

    let config: Config
    private let weights: Trellis2Weights

    init(directory: URL, checkpoint: String) throws {
        let base = directory.appendingPathComponent("ckpts").appendingPathComponent(checkpoint)
        config = try Config(url: base.appendingPathExtension("json"))
        weights = try Trellis2Weights(url: base.appendingPathExtension("safetensors"))
    }

    // MARK: - Pieces

    private func dense(_ key: String) throws -> MLXArray { try weights.dense(key, as: .float32) }

    private func linear(_ x: MLXArray, _ prefix: String) throws -> MLXArray { try weights.linear(x, prefix) }

    private static func layerNorm(_ x: MLXArray) -> MLXArray {
        let mean = x.mean(axis: -1, keepDims: true)
        return (x - mean) * rsqrt(x.variance(axis: -1, keepDims: true) + 1e-6)
    }

    /// Per-head L2 normalisation × γ × √headDim (`_multi_head_rms_norm`). `x` is `[1, N, H, D]`, γ `[H, D]`.
    private func rmsNorm(_ x: MLXArray, _ key: String) throws -> MLXArray {
        let norm = sqrt((x * x).sum(axis: -1, keepDims: true))
        return try x / maximum(norm, MLXArray(Float(1e-12))) * dense(key).expandedDimensions(axis: 0)
            * Float(x.dim(-1)).squareRoot()
    }

    static func timestepEmbedding(_ t: Float, dim: Int = 256) -> MLXArray {
        let half = dim / 2
        let freqs = exp(-log(Float(10000)) * MLXArray(0..<half).asType(.float32) / Float(half))
        let args = MLXArray([1000 * t]).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        return concatenated([cos(args), sin(args)], axis: -1)
    }

    /// `[1, 6C]`: the timestep MLP and the shared adaLN head.
    private func sharedModulation(t: Float) throws -> MLXArray {
        var h = try linear(Self.timestepEmbedding(t), "t_embedder.mlp.0")
        h = try linear(silu(h), "t_embedder.mlp.2")
        return try linear(silu(h), "adaLN_modulation.1")
    }

    /// cos/sin `[N, headDim/2]` for integer voxel positions `[N, 3]` (z, y, x), padded with angle 0.
    func rope(positions: MLXArray) -> (MLXArray, MLXArray) {
        let freqDim = config.headDim / 2 / 3
        let freqs = 1 / pow(MLXArray(Float(10000)), MLXArray(0..<freqDim).asType(.float32) / Float(freqDim))
        var angles = (positions.asType(.float32).expandedDimensions(axis: 2) * freqs.reshaped(1, 1, freqDim))
            .reshaped(positions.dim(0), 3 * freqDim)
        let pairs = config.headDim / 2
        if 3 * freqDim < pairs {
            angles = concatenated([angles, MLXArray.zeros([positions.dim(0), pairs - 3 * freqDim])], axis: -1)
        }
        return (cos(angles), sin(angles))
    }

    /// Rotates interleaved (even, odd) pairs of `[1, N, H, D]`.
    private static func applyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let shape = x.shape
        let pairs = x.reshaped(shape[0], shape[1], shape[2], shape[3] / 2, 2)
        let first = pairs[.ellipsis, 0], second = pairs[.ellipsis, 1]
        let c = cos.reshaped(1, cos.dim(0), 1, cos.dim(1)), s = sin.reshaped(1, sin.dim(0), 1, sin.dim(1))
        return stacked([first * c - second * s, first * s + second * c], axis: -1).reshaped(shape)
    }

    /// `[1, N, H, D]` inputs; returns `[1, N, H, D]`.
    private func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) throws -> MLXArray {
        let scale = 1 / Float(config.headDim).squareRoot()
        let qt = q.transposed(0, 2, 1, 3), kt = k.transposed(0, 2, 1, 3), vt = v.transposed(0, 2, 1, 3)
        let count = qt.dim(2)
        guard count > Self.denseAttentionLimit else {
            return MLXFast.scaledDotProductAttention(queries: qt, keys: kt, values: vt, scale: scale, mask: nil)
                .transposed(0, 2, 1, 3)
        }
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: count, by: Self.queryBlock) {
            try Task.checkCancellation()
            let block = MLXFast.scaledDotProductAttention(queries: qt[0..., 0..., start..<min(start + Self.queryBlock, count), 0...],
                                                          keys: kt, values: vt, scale: scale, mask: nil)
            try MLXErrorGuard.evaluate(block)
            chunks.append(block)
        }
        return concatenated(chunks, axis: 2).transposed(0, 2, 1, 3)
    }

    private func selfAttention(_ x: MLXArray, _ prefix: String, rope: (MLXArray, MLXArray)) throws -> MLXArray {
        let n = x.dim(0)
        let qkv = try linear(x, prefix + ".to_qkv").reshaped(1, n, 3, config.heads, config.headDim)
        var q = qkv[0..., 0..., 0, 0..., 0...], k = qkv[0..., 0..., 1, 0..., 0...]
        let v = qkv[0..., 0..., 2, 0..., 0...]
        q = Self.applyRope(try rmsNorm(q, prefix + ".q_rms_norm.gamma"), cos: rope.0, sin: rope.1)
        k = Self.applyRope(try rmsNorm(k, prefix + ".k_rms_norm.gamma"), cos: rope.0, sin: rope.1)
        return try linear(attend(q, k, v).reshaped(n, config.modelChannels), prefix + ".to_out")
    }

    private func crossAttention(_ x: MLXArray, _ prefix: String, keysValues kv: MLXArray) throws -> MLXArray {
        let n = x.dim(0)
        var q = try linear(x, prefix + ".to_q").reshaped(1, n, config.heads, config.headDim)
        q = try rmsNorm(q, prefix + ".q_rms_norm.gamma")
        let m = kv.dim(1)
        let pair = kv.reshaped(1, m, 2, config.heads, config.headDim)
        let k = try rmsNorm(pair[0..., 0..., 0, 0..., 0...], prefix + ".k_rms_norm.gamma")
        let v = pair[0..., 0..., 1, 0..., 0...]
        return try linear(attend(q, k, v).reshaped(n, config.modelChannels), prefix + ".to_out")
    }

    // MARK: - Forward

    /// Velocity for `tokens` `[N, inChannels]` at `positions` `[N, 3]` and flow time `t`, conditioned on `cond`
    /// `[1, M, condChannels]`. Returns `[N, outChannels]`.
    func callAsFunction(_ tokens: MLXArray, positions: MLXArray, t: Float, cond: MLXArray) throws -> MLXArray {
        let n = tokens.dim(0)
        guard n <= Self.tokenLimit else { throw TooManyTokens(count: n) }
        guard tokens.dim(1) == config.inChannels, cond.dim(-1) == config.condChannels else {
            throw Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 \(config.name): input widths do not match")
        }
        let rope = rope(positions: positions)
        let shared = try sharedModulation(t: t)
        let condition = cond.asType(.float32)
        // As the reference: the input projection runs in the tokens' own dtype (the first step's noise is BF16, so its
        // weight is cast to BF16, `trellis2_linear`), and every block then works in float32.
        var x = try linear(tokens, "input_layer").asType(.float32)
        for index in 0..<config.blocks {
            try Task.checkCancellation()
            let prefix = "blocks.\(index)"
            let mod = try (dense(prefix + ".modulation").expandedDimensions(axis: 0) + shared).split(parts: 6, axis: -1)
            let (shiftA, scaleA, gateA, shiftM, scaleM, gateM) = (mod[0], mod[1], mod[2], mod[3], mod[4], mod[5])
            let a = Self.layerNorm(x) * (1 + scaleA) + shiftA
            x = try x + selfAttention(a, prefix + ".self_attn", rope: rope) * gateA
            let c = try Self.layerNorm(x) * dense(prefix + ".norm2.weight") + dense(prefix + ".norm2.bias")
            let kv = try linear(condition, prefix + ".cross_attn.to_kv")
            x = try x + crossAttention(c, prefix + ".cross_attn", keysValues: kv)
            let m = Self.layerNorm(x) * (1 + scaleM) + shiftM
            let hidden = try linear(m, prefix + ".mlp.mlp.0")
            x = try x + linear(geluApproximate(hidden), prefix + ".mlp.mlp.2") * gateM
            try MLXErrorGuard.evaluate(x)
        }
        return try linear(Self.layerNorm(x), "out_layer")
    }

    /// The sparse-structure grid positions, `[R³, 3]` (z, y, x) in scan-line order.
    static func gridPositions(resolution r: Int) -> MLXArray {
        var values: [Int32] = []
        values.reserveCapacity(r * r * r * 3)
        for z in 0..<r { for y in 0..<r { for x in 0..<r { values += [Int32(z), Int32(y), Int32(x)] } } }
        return MLXArray(values).reshaped(r * r * r, 3)
    }
}
