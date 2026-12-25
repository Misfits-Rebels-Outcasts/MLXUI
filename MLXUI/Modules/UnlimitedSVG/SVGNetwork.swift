import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Unlimited-SVG: DeepSeek-OCR's first design (SAM and CLIP side by side, then a DeepSeek-V2 language model). SAM and the language model are
/// the ones `Modules/DeepSeekOCR` already has; CLIP and the way the picture's features are laid out are here.
nonisolated final class SVGNetwork {
    struct Missing: Error { let name: String }

    /// The one picture size it was trained on.
    static let side = 2_048
    /// 32 rows of 32 and a line end each, then a separator.
    static let imageTokens = 32 * 33 + 1

    let language: DeepSeekOCRLanguage
    private let sam: SAMEncoder
    private let other: [String: MLXArray]

    init(weights: [String: MLXArray]) throws {
        // Every setting that isn't here is the same as the app's defaults for DeepSeek-OCR 2.
        let settings = #"{"vision_config":{"image_size":2048,"width":{"qwen2-0-5b":{},"sam_vit_b":{"final_out_chans":1024}}},"projector_config":{"input_dim":2048}}"#
        let config = try JSONDecoder().decode(DeepSeekOCRConfig.self, from: Data(settings.utf8))
        sam = SAMEncoder(config.vision)
        language = DeepSeekOCRLanguage(config)
        var samWeights: [String: MLXArray] = [:], languageWeights = samWeights, other = samWeights
        for (name, array) in weights {
            if name.hasPrefix("sam_model.") {
                samWeights[String(name.dropFirst(10))] = Self.fitted(array, name)
            } else if name.hasPrefix("language_model.") {
                languageWeights[String(name.dropFirst(15))] = array
            } else {
                other[name] = array
            }
        }
        self.other = other
        quantize(model: language, groupSize: 64, bits: 8) { path, _ in languageWeights[path + ".scales"] != nil }
        try sam.update(parameters: ModuleParameters.unflattened(samWeights), verify: [.all])
        try language.update(parameters: ModuleParameters.unflattened(languageWeights), verify: [.all])
    }

    private func w(_ name: String) throws -> MLXArray {
        guard let array = other[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, 2048, 2048, 3]` from -1 to 1 in, one row per image token out.
    func features(_ picture: MLXArray) throws -> MLXArray {
        let seen = sam(picture.asType(.bfloat16))
        eval(seen)
        let side = seen.dim(1)
        let both = concatenated([try clip(seen), seen.reshaped(1, side * side, -1)], axis: -1)
        let features = quantizedMM(both, try w("projector.layers.weight"), scales: try w("projector.layers.scales"), biases: try w("projector.layers.biases"),
                                   transpose: true, groupSize: 64, bits: 8) + (try w("projector.layers.bias"))
        let lineEnds = broadcast(try w("image_newline").reshaped(1, 1, -1), to: [side, 1, features.dim(2)])
        let rows = concatenated([features.reshaped(side, side, -1), lineEnds], axis: 1).reshaped(side * (side + 1), -1)
        return concatenated([rows, try w("view_separator").reshaped(1, -1)], axis: 0)
    }

    /// CLIP ViT-L/14, which here looks at SAM's features and not at the picture itself.
    private func clip(_ seen: MLXArray) throws -> MLXArray {
        let side = seen.dim(1), name = "vision_model."
        func linear(_ x: MLXArray, _ part: String) throws -> MLXArray { matmul(x, (try w(part + ".weight")).T) + (try w(part + ".bias")) }
        func norm(_ x: MLXArray, _ part: String) throws -> MLXArray {
            MLXFast.layerNorm(x, weight: try w(part + ".weight"), bias: try w(part + ".bias"), eps: 1e-5)
        }
        let positions = try w(name + "embeddings.position_embedding.weight")
        let grid = Self.stretched(positions[1...].reshaped(1, 16, 16, -1), to: side).reshaped(1, side * side, -1)
        let start = (try w(name + "embeddings.class_embedding")).reshaped(1, 1, -1) + positions[0 ..< 1][.newAxis]
        var x = try norm(concatenated([start, seen.reshaped(1, side * side, -1) + grid], axis: 1), name + "pre_layrnorm")
        for layer in 0 ..< 24 {
            let part = name + "transformer.layers.\(layer)"
            let qkv = try linear(norm(x, part + ".layer_norm1"), part + ".self_attn.qkv_proj").reshaped(1, x.dim(1), 3, 16, -1).transposed(2, 0, 3, 1, 4)
            let out = MLXFast.scaledDotProductAttention(queries: qkv[0], keys: qkv[1], values: qkv[2], scale: 1 / Float(qkv.dim(4)).squareRoot(), mask: .none)
            x = x + (try linear(out.transposed(0, 2, 1, 3).reshaped(1, x.dim(1), -1), part + ".self_attn.out_proj"))
            let wide = try linear(norm(x, part + ".layer_norm2"), part + ".mlp.fc1")
            x = x + (try linear(wide * sigmoid(1.702 * wide), part + ".mlp.fc2"))
        }
        return x[0..., 1...]
    }

    // MARK: Positions, made for a smaller picture and stretched to this one as PyTorch does

    private static func fitted(_ array: MLXArray, _ name: String) -> MLXArray {
        let grid = side / 16
        if name.hasSuffix("pos_embed") { return stretched(array, to: grid) }
        // Only the four layers that look at the whole picture; the others look at squares of 14 whatever its size.
        guard name.contains(".rel_pos_"), array.dim(0) == 127 else { return array }
        return matmul(MLXArray(resize(from: 127, to: 2 * grid - 1, cubic: false), [2 * grid - 1, 127]), array.asType(.float32)).asType(array.dtype)
    }

    /// `[1, n, n, c]` to `[1, side, side, c]`.
    private static func stretched(_ grid: MLXArray, to side: Int) -> MLXArray {
        let n = grid.dim(1)
        guard n != side else { return grid }
        let weights = MLXArray(resize(from: n, to: side, cubic: true), [side, n])
        let tall = matmul(weights, grid[0].asType(.float32).reshaped(n, -1)).reshaped(side, n, -1)
        return matmul(weights, tall)[.newAxis].asType(grid.dtype)
    }

    /// How much of each of `n` values goes into each of `count`, row by row. `cubic` is PyTorch's antialiased bicubic, otherwise linear.
    static func resize(from n: Int, to count: Int, cubic: Bool) -> [Float] {
        var rows: [Float] = []
        rows.reserveCapacity(n * count)
        for i in 0 ..< count {
            let centre = (Double(i) + 0.5) * Double(n) / Double(count) - 0.5
            var row = [Double](repeating: 0, count: n)
            let first = Int(centre.rounded(.down))
            if cubic {
                for k in first - 1 ... first + 2 where k >= 0 && k < n {
                    let t = abs(centre - Double(k))
                    row[k] = t < 1 ? 1.5 * t * t * t - 2.5 * t * t + 1 : t < 2 ? -0.5 * t * t * t + 2.5 * t * t - 4 * t + 2 : 0
                }
                let sum = row.reduce(0, +)
                row = row.map { $0 / sum }
            } else {
                row[min(max(first, 0), n - 1)] += 1 - (centre - Double(first))
                row[min(max(first + 1, 0), n - 1)] += centre - Double(first)
            }
            rows += row.map(Float.init)
        }
        return rows
    }
}
