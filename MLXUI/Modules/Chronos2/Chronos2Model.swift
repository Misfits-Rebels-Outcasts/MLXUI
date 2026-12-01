import Foundation
import MLX
import MLXNN

/// T5's RMS-style layer norm (`chronos2/layers.py::Chronos2LayerNorm`): **no mean subtraction, no bias** —
/// `weight * x * rsqrt(mean(x²) + eps)`, with the variance computed in float32.
nonisolated final class Chronos2T5LayerNorm: Module {
    let weight: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        let variance = (wide * wide).mean(axis: -1, keepDims: true)
        return weight * (x * rsqrt(variance + MLXArray(eps)))
    }
}

/// `chronos2/layers.py::MLP` — `wo(relu(wi(x)))`, both `nn.Linear(bias=False)`.
nonisolated final class Chronos2MLP: Module {
    let wi: Linear
    let wo: Linear

    init(dModel: Int, dFF: Int) {
        self.wi = Linear(dModel, dFF, bias: false)
        self.wo = Linear(dFF, dModel, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        wo(relu(wi(x)))
    }
}

/// `chronos2/layers.py::FeedForward` — pre-norm ReLU FFN with a residual.
nonisolated final class Chronos2FeedForward: Module {
    let layerNorm: Chronos2T5LayerNorm
    let mlp: Chronos2MLP

    init(config: Chronos2Config) {
        self.layerNorm = Chronos2T5LayerNorm(dimensions: config.dModel, eps: Float(config.layerNormEpsilon))
        self.mlp = Chronos2MLP(dModel: config.dModel, dFF: config.dFF)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + mlp(layerNorm(x))
    }
}

/// `chronos2/layers.py::ResidualBlock` — the input patch embedding (48 → d_ff → d_model) and the quantile head
/// (d_model → d_ff → 21·16), each with a linear residual path. All three layers carry a bias in the reference.
nonisolated final class Chronos2ResidualBlock: Module {
    let hiddenLayer: Linear
    let outputLayer: Linear
    let residualLayer: Linear

    init(inDim: Int, hDim: Int, outDim: Int) {
        self.hiddenLayer = Linear(inDim, hDim)
        self.outputLayer = Linear(hDim, outDim)
        self.residualLayer = Linear(inDim, outDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        outputLayer(relu(hiddenLayer(x))) + residualLayer(x)
    }
}

/// `chronos2/layers.py::MHA` — T5-style multi-head attention.
///
/// **No `1/√d` scaling** (the reference's `_eager_attention` and its `scale=1.0` SDPA path both omit it;
/// T5 folds the scale into the weights), no biases, and RoPE on q/k when `useRoPE` is set (time attention only —
/// there is no natural order along the batch axis, so group attention is unrotated).
nonisolated final class Chronos2MultiHeadAttention: Module {
    let dModel: Int
    let headDim: Int
    let numHeads: Int
    let innerDim: Int
    let useRoPE: Bool
    let ropeTheta: Float

    let q: Linear
    let k: Linear
    let v: Linear
    let o: Linear

    init(config: Chronos2Config, useRoPE: Bool) {
        self.dModel = config.dModel
        self.headDim = config.dKV
        self.numHeads = config.numHeads
        self.innerDim = config.numHeads * config.dKV
        self.useRoPE = useRoPE
        self.ropeTheta = Float(config.ropeTheta)
        self.q = Linear(config.dModel, config.numHeads * config.dKV, bias: false)
        self.k = Linear(config.dModel, config.numHeads * config.dKV, bias: false)
        self.v = Linear(config.dModel, config.numHeads * config.dKV, bias: false)
        self.o = Linear(config.numHeads * config.dKV, config.dModel, bias: false)
        super.init()
    }

    /// `[batch, seq, inner]` → `[batch, heads, seq, headDim]`.
    private func shape(_ x: MLXArray) -> MLXArray {
        x.reshaped(x.dim(0), x.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
    }

    /// RoPE: `inv_freq = 1 / theta^(arange(0, d, 2) / d)`, `emb = cat(freqs, freqs)`, then
    /// `q*cos + rotate_half(q)*sin` (the reference's `Chronos2RotaryEmbedding.apply_rotary_pos_emb`).
    private func rotary(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let half = headDim / 2
        let exponents = MLXArray((0 ..< half).map { Float($0) * 2 / Float(headDim) })
        let invFrequency = 1.0 / pow(MLXArray(ropeTheta), exponents)
        let angles = positions.expandedDimensions(axis: -1) * invFrequency.expandedDimensions(axis: 0)
        let embedding = concatenated([angles, angles], axis: -1)      // [seq, headDim]
        let cosines = cos(embedding).expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let sines = sin(embedding).expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let (first, second) = Chronos2Ops.halves(x)
        let rotated = concatenated([-second, first], axis: -1)
        return x * cosines + rotated * sines
    }

    /// - `mask`: additive attention mask, broadcastable to `[batch, heads, q, kv]`.
    /// - `positions`: RoPE positions `[seq]` (time attention only).
    func callAsFunction(_ x: MLXArray, mask: MLXArray, positions: MLXArray?) -> MLXArray {
        let batch = x.dim(0)
        let sequence = x.dim(1)
        var queries = shape(q(x))
        var keys = shape(k(x))
        let values = shape(v(x))
        if useRoPE, let positions {
            queries = rotary(queries, positions: positions)
            keys = rotary(keys, positions: positions)
        }
        // No scaling: the reference's eager path multiplies q·kᵀ directly ("no scaling - this is the original
        // Chronos-2 implementation", layers.py::MHA._eager_attention).
        var scores = matmul(queries, keys.transposed(0, 1, 3, 2))
        scores = scores + mask
        let weights = softmax(scores, axis: -1)
        let output = matmul(weights, values)
        return o(output.transposed(0, 2, 1, 3).reshaped(batch, sequence, innerDim))
    }
}

/// `chronos2/layers.py::TimeSelfAttention` — pre-norm time attention with RoPE and a residual.
nonisolated final class Chronos2TimeSelfAttention: Module {
    let layerNorm: Chronos2T5LayerNorm
    let selfAttention: Chronos2MultiHeadAttention

    init(config: Chronos2Config) {
        self.layerNorm = Chronos2T5LayerNorm(dimensions: config.dModel, eps: Float(config.layerNormEpsilon))
        self.selfAttention = Chronos2MultiHeadAttention(config: config, useRoPE: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray, positions: MLXArray) -> MLXArray {
        x + selfAttention(layerNorm(x), mask: mask, positions: positions)
    }
}

/// `chronos2/layers.py::GroupSelfAttention` — attention **along the batch axis**, masked so only tokens of the
/// same group (and unmasked time positions) attend to one another. Runs even for a group of one (Trap 2): its
/// projections, norms and residual are real work, only its mask is trivial.
nonisolated final class Chronos2GroupSelfAttention: Module {
    let layerNorm: Chronos2T5LayerNorm
    let selfAttention: Chronos2MultiHeadAttention

    init(config: Chronos2Config) {
        self.layerNorm = Chronos2T5LayerNorm(dimensions: config.dModel, eps: Float(config.layerNormEpsilon))
        self.selfAttention = Chronos2MultiHeadAttention(config: config, useRoPE: false)
        super.init()
    }

    /// `x`: `[batch, time, dim]`; the attention runs over `time` copies of the batch axis.
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let transposed = x.transposed(1, 0, 2)                       // [time, batch, dim]
        let attended = selfAttention(layerNorm(transposed), mask: mask, positions: nil)
        return (transposed + attended).transposed(1, 0, 2)
    }
}

/// `chronos2/model.py::Chronos2EncoderBlock` — time attention, then group attention, then the ReLU FFN.
nonisolated final class Chronos2EncoderBlock: Module {
    let timeSelfAttention: Chronos2TimeSelfAttention
    let groupSelfAttention: Chronos2GroupSelfAttention
    let feedForward: Chronos2FeedForward

    init(config: Chronos2Config) {
        self.timeSelfAttention = Chronos2TimeSelfAttention(config: config)
        self.groupSelfAttention = Chronos2GroupSelfAttention(config: config)
        self.feedForward = Chronos2FeedForward(config: config)
        super.init()
    }
}

/// `chronos2/model.py::Chronos2Encoder` — the 12 T5 blocks plus the final T5 layer norm.
nonisolated final class Chronos2Encoder: Module {
    let block: [Chronos2EncoderBlock]
    let finalLayerNorm: Chronos2T5LayerNorm

    init(config: Chronos2Config) {
        self.block = (0 ..< config.numLayers).map { _ in Chronos2EncoderBlock(config: config) }
        self.finalLayerNorm = Chronos2T5LayerNorm(
            dimensions: config.dModel, eps: Float(config.layerNormEpsilon))
        super.init()
    }

    /// `attentionMask`: `[batch, seq]` 1.0/0.0; `groupIDs`: `[batch]`.
    /// Returns the final hidden state and, when `capture`, the hidden state after every block.
    func callAsFunction(
        _ embeds: MLXArray, attentionMask: MLXArray, groupIDs: MLXArray, capture: Bool
    ) -> (hidden: MLXArray, blockHidden: [MLXArray]?) {
        let batch = embeds.dim(0)
        let sequence = embeds.dim(1)

        // Time attention mask: [batch, 1, 1, seq] additive.
        let timeMask = Chronos2Ops.additiveMask(attentionMask).reshaped(batch, 1, 1, sequence)
        // Group attention mask: same group, and the key position is itself attended in time.
        // `chronos2/model.py::Chronos2Encoder._construct_and_invert_group_time_mask` lines 122-142.
        let groupMask = (groupIDs.expandedDimensions(axis: -1) .== groupIDs.expandedDimensions(axis: -2))
            .asType(.float32)                                        // [batch, batch]
        let groupTime = groupMask.reshaped(batch, batch, 1) * attentionMask.reshaped(1, batch, sequence)
        let groupTimeMask = Chronos2Ops.additiveMask(groupTime.transposed(2, 0, 1).expandedDimensions(axis: 1))

        let positions = MLXArray.arange(0, sequence).asType(.float32)
        var hidden = embeds
        var captured: [MLXArray] = []
        for layer in block {
            hidden = layer.timeSelfAttention(hidden, mask: timeMask, positions: positions)
            hidden = layer.groupSelfAttention(hidden, mask: groupTimeMask)
            hidden = layer.feedForward(hidden)
            if capture { captured.append(hidden) }
        }
        let final = finalLayerNorm(hidden)
        return (final, capture ? captured : nil)
    }
}

/// The full Chronos-2 network: the shared 2-row `[PAD]`/`[REG]` embedding, the input patch embedding, the T5-style
/// encoder with time + group attention, and the quantile head — loading the published fp32 `model.safetensors`
/// unchanged (layout conversion is name-only).
nonisolated final class Chronos2Model: Module {

    struct Loaded: @unchecked Sendable {
        let model: Chronos2Model
        let config: Chronos2Config
    }

    /// One forward pass, with the intermediates the parity suites compare against the reference.
    struct Output: @unchecked Sendable {
        /// `[batch, quantiles, outputPatches * patchSize]` in the target column's units.
        let quantilePreds: MLXArray
        /// The same head output **before** the inverse transform, in scaled space.
        let rawHead: MLXArray
        let blockHidden: [MLXArray]?
        let finalHidden: MLXArray?
        let inputEmbeds: MLXArray?
        let futureEmbeds: MLXArray?
        let prepared: Chronos2Prepared
        let numOutputPatches: Int
    }

    /// The published checkpoint's tensor and parameter counts (the strict loader's guards).
    static let checkpointTensorCount = 170
    static let publishedParameterCount = 119_477_664

    let config: Chronos2Config
    let shared: Embedding
    let inputPatchEmbedding: Chronos2ResidualBlock
    let encoder: Chronos2Encoder
    let outputPatchEmbedding: Chronos2ResidualBlock

    init(config: Chronos2Config) {
        self.config = config
        self.shared = Embedding(embeddingCount: config.vocabularySize, dimensions: config.dModel)
        self.inputPatchEmbedding = Chronos2ResidualBlock(
            inDim: config.inputPatchSize * 3, hDim: config.dFF, outDim: config.dModel)
        self.encoder = Chronos2Encoder(config: config)
        self.outputPatchEmbedding = Chronos2ResidualBlock(
            inDim: config.dModel, hDim: config.dFF, outDim: config.outputPatchWidth)
        super.init()
    }

    static func load(directory: URL) throws -> Loaded {
        let config = try Chronos2Weights.loadConfig(directory: directory)
        let model = Chronos2Model(config: config)
        let weights = try Chronos2Weights.loadArrays(directory: directory)
        try Chronos2Weights.install(weights: weights, into: model)
        return Loaded(model: model, config: config)
    }

    /// The forward pass, ported from `chronos2/model.py::Chronos2Model.forward` / `encode` / `_prepare_patched_*`.
    ///
    /// - `context`: `[batch, length]` target history, NaN where missing;
    /// - `mask`: `[batch, length]` 1.0/0.0;
    /// - `numOutputPatches`: `ceil(horizon / 16)`, at most `max_output_patches`;
    /// - `groupIDs`: `[batch]`, defaulting to one group per series (the reference's default).
    func quantilePredictions(
        context: MLXArray,
        mask: MLXArray,
        numOutputPatches: Int,
        groupIDs: [Int32]? = nil,
        capture: Bool = false
    ) throws -> Output {
        guard numOutputPatches >= 1, numOutputPatches <= config.maxOutputPatches else {
            throw Chronos2Error.badInput(
                "output patch count \(numOutputPatches) outside 1...\(config.maxOutputPatches)")
        }
        let prepared = try Chronos2Preprocessor.prepare(context: context, mask: mask, config: config)
        let batch = context.dim(0)
        let patches = prepared.numPatches

        // `input_patch_embedding` on the context patches, then the [REG] token (after the context, before the future).
        let contextEmbeds = inputPatchEmbedding(prepared.patchFeatures)
        let futureEmbeds = inputPatchEmbedding(
            Chronos2Preprocessor.futureFeatures(
                batchSize: batch, outputPatches: numOutputPatches, config: config))

        var embeds = contextEmbeds
        var attentionMask = prepared.attentionMask                  // [batch, patches]
        if config.useRegToken {
            let regID = MLXArray([Int32(config.registerTokenID)])
            let regEmbed = shared(regID).reshaped(1, 1, config.dModel)
            embeds = concatenated([embeds, broadcast(regEmbed, to: [batch, 1, config.dModel])], axis: 1)
            attentionMask = concatenated(
                [attentionMask, MLXArray.ones([batch, 1])], axis: 1)
        }
        embeds = concatenated([embeds, futureEmbeds], axis: 1)
        attentionMask = concatenated(
            [attentionMask, MLXArray.ones([batch, numOutputPatches])], axis: 1)

        let groupIDs = MLXArray(groupIDs ?? (0 ..< batch).map { Int32($0) })
        let sequence = embeds.dim(1)
        let (finalHidden, blockHidden) = encoder(
            embeds, attentionMask: attentionMask, groupIDs: groupIDs, capture: capture)

        // Only the last `numOutputPatches` hidden states feed the quantile head.
        let forecastEmbeds = finalHidden[0..., (sequence - numOutputPatches) ..< sequence, 0...]
        let head = outputPatchEmbedding(forecastEmbeds)             // [batch, patches, 21 * 16]
        let rawHead = head
            .reshaped(batch, numOutputPatches, config.numQuantiles, config.outputPatchSize)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, config.numQuantiles, numOutputPatches * config.outputPatchSize)
        let quantilePreds = Chronos2Postprocessor.quantiles(
            rawHead: rawHead, loc: prepared.loc, scale: prepared.scale,
            horizon: numOutputPatches * config.outputPatchSize, useArcsinh: config.useArcsinh)

        return Output(
            quantilePreds: quantilePreds,
            rawHead: rawHead,
            blockHidden: blockHidden,
            finalHidden: capture ? finalHidden : nil,
            inputEmbeds: capture ? embeds : nil,
            futureEmbeds: capture ? futureEmbeds : nil,
            prepared: prepared,
            numOutputPatches: numOutputPatches)
    }

    /// The count guard the strict loader is written against: 170 published tensors, 119,477,664 fp32 parameters.
    var parameterCount: Int {
        parameters().flattened().reduce(0) { $0 + $1.1.size }
    }
}
