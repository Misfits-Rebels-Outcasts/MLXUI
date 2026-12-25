import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

// Granite Docling V2 500M (IBM, Apache-2.0), written from the MLX reference in mlx-vlm (MIT): a small picture encoder over 512-pixel
// tiles, a connector with a coarse and a fine setting, and a Granite text decoder. What the encoder sees part-way through is also
// added to the first three decoder layers.

/// The one published size. The weights are pinned, so the numbers are too; loading fails if a shape doesn't fit.
nonisolated enum GraniteDoclingShape {
    static let tile = 512, patch = 16, side = 32            // 32 x 32 patches in a tile
    static let vision = 768, visionLayers = 12, visionHeads = 12, visionHidden = 3_072
    static let taps = [3, 7, 10]
    static let text = 1_024, textLayers = 28, textHeads = 16, keyHeads = 4, textHidden = 2_048
    static let vocabulary = 133_800
    static let routeThreshold: Float = 0.4
}

nonisolated final class GraniteDoclingVisionAttention: Module {
    @ModuleInfo(key: "q_proj") var q = Linear(GraniteDoclingShape.vision, GraniteDoclingShape.vision)
    @ModuleInfo(key: "k_proj") var k = Linear(GraniteDoclingShape.vision, GraniteDoclingShape.vision)
    @ModuleInfo(key: "v_proj") var v = Linear(GraniteDoclingShape.vision, GraniteDoclingShape.vision)
    @ModuleInfo(key: "out_proj") var out = Linear(GraniteDoclingShape.vision, GraniteDoclingShape.vision)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (count, length, heads) = (x.dim(0), x.dim(1), GraniteDoclingShape.visionHeads)
        func split(_ y: MLXArray) -> MLXArray { y.reshaped(count, length, heads, -1).transposed(0, 2, 1, 3) }
        let scale = 1 / Float(GraniteDoclingShape.vision / heads).squareRoot()
        let y = MLXFast.scaledDotProductAttention(queries: split(q(x)), keys: split(k(x)), values: split(v(x)), scale: scale, mask: .none)
        return out(y.transposed(0, 2, 1, 3).reshaped(count, length, -1))
    }
}

nonisolated final class GraniteDoclingVisionMLP: Module {
    @ModuleInfo(key: "fc1") var fc1 = Linear(GraniteDoclingShape.vision, GraniteDoclingShape.visionHidden)
    @ModuleInfo(key: "fc2") var fc2 = Linear(GraniteDoclingShape.visionHidden, GraniteDoclingShape.vision)

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(geluApproximate(fc1(x))) }
}

nonisolated final class GraniteDoclingVisionLayer: Module {
    @ModuleInfo(key: "self_attn") var attention = GraniteDoclingVisionAttention()
    @ModuleInfo(key: "layer_norm1") var norm1 = LayerNorm(dimensions: GraniteDoclingShape.vision, eps: 1e-6)
    @ModuleInfo(key: "mlp") var mlp = GraniteDoclingVisionMLP()
    @ModuleInfo(key: "layer_norm2") var norm2 = LayerNorm(dimensions: GraniteDoclingShape.vision, eps: 1e-6)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attention(norm1(x))
        return h + mlp(norm2(h))
    }
}

nonisolated final class GraniteDoclingVisionEncoder: Module {
    @ModuleInfo(key: "layers") var layers = (0 ..< GraniteDoclingShape.visionLayers).map { _ in GraniteDoclingVisionLayer() }
}

nonisolated final class GraniteDoclingEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patches = Conv2d(
        inputChannels: 3, outputChannels: GraniteDoclingShape.vision, kernelSize: .init(GraniteDoclingShape.patch),
        stride: .init(GraniteDoclingShape.patch))
    @ModuleInfo(key: "position_embedding") var positions = Embedding(
        embeddingCount: GraniteDoclingShape.side * GraniteDoclingShape.side, dimensions: GraniteDoclingShape.vision)

    func callAsFunction(_ tiles: MLXArray) -> MLXArray { patches(tiles).flattened(start: 1, end: 2) + positions.weight }
}

nonisolated final class GraniteDoclingMerger: Module {
    @ModuleInfo(key: "layer_norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2 = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text)

    init(factor: Int) {
        let merged = GraniteDoclingShape.vision * factor * factor
        _norm.wrappedValue = LayerNorm(dimensions: merged)
        _linear1.wrappedValue = Linear(merged, GraniteDoclingShape.text)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(gelu(linear1(norm(x)))) }
}

/// Joins `factor` by `factor` neighbouring patches into one token.
nonisolated final class GraniteDoclingPath: Module {
    let factor: Int
    @ModuleInfo(key: "projection") var projection: Linear
    @ModuleInfo(key: "deepstack_mergers") var mergers: [GraniteDoclingMerger]

    init(factor: Int) {
        self.factor = factor
        _projection.wrappedValue = Linear(GraniteDoclingShape.vision * factor * factor, GraniteDoclingShape.text, bias: false)
        _mergers.wrappedValue = GraniteDoclingShape.taps.map { _ in GraniteDoclingMerger(factor: factor) }
        super.init()
    }

    func callAsFunction(_ x: MLXArray, taps: [MLXArray]) -> (tokens: MLXArray, deep: MLXArray) {
        let tokens = projection(Self.joined(x, factor: factor))
        let positions = Self.positions(side: GraniteDoclingShape.side / factor).asType(tokens.dtype)
        let deep = zip(mergers, taps).map { $0(Self.joined($1, factor: factor)).reshaped(-1, GraniteDoclingShape.text) }
        return (tokens + positions, stacked(deep, axis: 1))
    }

    /// (tiles, patches, width) → (tiles, patches / factor², width x factor²), row by row.
    static func joined(_ x: MLXArray, factor: Int) -> MLXArray {
        let (count, length, width) = (x.dim(0), x.dim(1), x.dim(2))
        let side = Int(Double(length).squareRoot().rounded())
        return x.reshaped(count, side, side / factor, width * factor)
            .transposed(0, 2, 1, 3)
            .reshaped(count, side / factor, side / factor, width * factor * factor)
            .transposed(0, 2, 1, 3)
            .reshaped(count, length / (factor * factor), width * factor * factor)
    }

    /// Fixed waves for each cell of a square grid: across (sine, cosine), then down (sine, cosine).
    static func positions(side: Int) -> MLXArray {
        let quarter = GraniteDoclingShape.text / 4
        let rates = (0 ..< quarter).map { 1 / pow(10_000, Double($0) / Double(quarter)) }
        var values: [Float] = []
        values.reserveCapacity(side * side * GraniteDoclingShape.text)
        for row in 0 ..< side {
            for column in 0 ..< side {
                for place in [column, row] {
                    values += rates.map { Float(sin(Double(place) * $0)) }
                    values += rates.map { Float(cos(Double(place) * $0)) }
                }
            }
        }
        return MLXArray(values, [side * side, GraniteDoclingShape.text])
    }
}

nonisolated final class GraniteDoclingConnector: Module {
    @ModuleInfo(key: "ln_in") var normIn = LayerNorm(dimensions: GraniteDoclingShape.vision)
    @ModuleInfo(key: "coarse") var coarse = GraniteDoclingPath(factor: 4)
    @ModuleInfo(key: "fine") var fine = GraniteDoclingPath(factor: 2)
    @ModuleInfo(key: "ln_mid") var normMid = LayerNorm(dimensions: GraniteDoclingShape.text)
    @ModuleInfo(key: "mlp_fc2") var project = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text, bias: false)
    @ModuleInfo(key: "ln_out") var normOut = LayerNorm(dimensions: GraniteDoclingShape.text)

    func callAsFunction(_ x: MLXArray, taps: [MLXArray], fine useFine: Bool) -> (tokens: MLXArray, deep: MLXArray) {
        let (tokens, deep) = (useFine ? fine : coarse)(normIn(x), taps: taps)
        return (normOut(project(gelu(normMid(tokens)))).reshaped(-1, GraniteDoclingShape.text), deep)
    }
}

nonisolated final class GraniteDoclingVision: Module {
    @ModuleInfo(key: "embeddings") var embeddings = GraniteDoclingEmbeddings()
    @ModuleInfo(key: "encoder") var encoder = GraniteDoclingVisionEncoder()
    @ModuleInfo(key: "post_layernorm") var norm = LayerNorm(dimensions: GraniteDoclingShape.vision, eps: 1e-6)
    @ModuleInfo(key: "connector") var connector = GraniteDoclingConnector()

    /// The finished picture features, and what three of the layers saw on the way.
    func encode(_ tiles: MLXArray) -> (features: MLXArray, taps: [MLXArray]) {
        var x = embeddings(tiles.asType(embeddings.patches.weight.dtype))
        var taps: [MLXArray] = []
        for (index, layer) in encoder.layers.enumerated() {
            x = layer(x)
            if GraniteDoclingShape.taps.contains(index) { taps.append(x) }
        }
        return (norm(x), taps)
    }
}

/// Decides whether a page is dense enough to need four times as many picture tokens.
nonisolated final class GraniteDoclingRouter: Module {
    @ModuleInfo(key: "att") var attention = Linear(GraniteDoclingShape.vision, 1)
    @ModuleInfo(key: "norm") var norm = LayerNorm(dimensions: GraniteDoclingShape.vision)
    @ModuleInfo(key: "fc1") var fc1 = Linear(GraniteDoclingShape.vision, 128)
    @ModuleInfo(key: "fc2") var fc2 = Linear(128, 1)

    /// The chance, 0 to 1, that the page needs the fine setting.
    func callAsFunction(_ features: MLXArray) -> MLXArray {
        let perTile = (features * softmax(attention(features), axis: 1)).sum(axis: 1)
        return sigmoid(fc2(gelu(fc1(norm(perTile.mean(axis: 0, keepDims: true)))))).asType(.float32)
    }
}

nonisolated final class GraniteDoclingAttention: Module {
    @ModuleInfo(key: "q_proj") var q = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text, bias: false)
    @ModuleInfo(key: "k_proj") var k = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text / 4, bias: false)
    @ModuleInfo(key: "v_proj") var v = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text / 4, bias: false)
    @ModuleInfo(key: "o_proj") var o = Linear(GraniteDoclingShape.text, GraniteDoclingShape.text, bias: false)
    let rope = RoPE(dimensions: GraniteDoclingShape.text / GraniteDoclingShape.textHeads, traditional: false, base: 10_000_000)

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: any KVCache) -> MLXArray {
        let (count, length) = (x.dim(0), x.dim(1))
        func split(_ y: MLXArray, _ heads: Int) -> MLXArray { y.reshaped(count, length, heads, -1).transposed(0, 2, 1, 3) }
        let queries = rope(split(q(x), GraniteDoclingShape.textHeads), offset: cache.offset)
        let keys = rope(split(k(x), GraniteDoclingShape.keyHeads), offset: cache.offset)
        let y = attentionWithCacheUpdate(queries: queries, keys: keys, values: split(v(x), GraniteDoclingShape.keyHeads), cache: cache,
                                         scale: 0.015625, mask: mask)
        return o(y.transposed(0, 2, 1, 3).reshaped(count, length, -1))
    }
}

nonisolated final class GraniteDoclingMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate = Linear(GraniteDoclingShape.text, GraniteDoclingShape.textHidden, bias: false)
    @ModuleInfo(key: "up_proj") var up = Linear(GraniteDoclingShape.text, GraniteDoclingShape.textHidden, bias: false)
    @ModuleInfo(key: "down_proj") var down = Linear(GraniteDoclingShape.textHidden, GraniteDoclingShape.text, bias: false)

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

nonisolated final class GraniteDoclingLayer: Module {
    @ModuleInfo(key: "self_attn") var attention = GraniteDoclingAttention()
    @ModuleInfo(key: "mlp") var mlp = GraniteDoclingMLP()
    @ModuleInfo(key: "input_layernorm") var normIn = RMSNorm(dimensions: GraniteDoclingShape.text, eps: 1e-5)
    @ModuleInfo(key: "post_attention_layernorm") var normAfter = RMSNorm(dimensions: GraniteDoclingShape.text, eps: 1e-5)

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: any KVCache) -> MLXArray {
        let h = x + attention(normIn(x), mask: mask, cache: cache) * 0.263
        return h + mlp(normAfter(h)) * 0.263
    }
}

nonisolated final class GraniteDoclingText: Module {
    @ModuleInfo(key: "embed_tokens") var embed = Embedding(embeddingCount: GraniteDoclingShape.vocabulary, dimensions: GraniteDoclingShape.text)
    @ModuleInfo(key: "layers") var layers = (0 ..< GraniteDoclingShape.textLayers).map { _ in GraniteDoclingLayer() }
    @ModuleInfo(key: "norm") var norm = RMSNorm(dimensions: GraniteDoclingShape.text, eps: 1e-5)

    /// `deep` is (1, length, 3, width), zero where there's text.
    func callAsFunction(_ embeddings: MLXArray, deep: MLXArray? = nil, cache: [any KVCache]) -> MLXArray {
        var h = embeddings * 12
        let mask = createAttentionMask(h: h, cache: cache.first)
        for (index, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache[index])
            if let deep, index < deep.dim(2) { h = h + deep[0..., 0..., index] }
        }
        return norm(h)
    }

    /// The most likely next token after the last position. The published scaling (÷ 4) doesn't change which one that is.
    func next(after hidden: MLXArray) -> MLXArray { embed.asLinear(hidden[0..., -1]).argMax(axis: -1) }
}

nonisolated final class GraniteDoclingLanguage: Module {
    @ModuleInfo(key: "model") var model = GraniteDoclingText()
}

nonisolated final class GraniteDoclingModel: Module {
    @ModuleInfo(key: "vision_model") var vision = GraniteDoclingVision()
    @ModuleInfo(key: "language_model") var language = GraniteDoclingLanguage()
    @ModuleInfo(key: "density_router") var router = GraniteDoclingRouter()
}
