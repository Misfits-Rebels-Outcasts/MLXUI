import Foundation
import MLX

/// DDColor's network (piddnad/DDColor, Apache-2.0; its picture reader is ConvNeXt, MIT), after xocialize/mlx-ddcolor-swift (MIT).
/// One half enlarges what the reader saw back to a picture, the other learns 100 colours to put on it.
nonisolated struct DDColorNetwork {
    struct Missing: Error { let name: String }

    static let blocks = [3, 3, 27, 3]

    let weights: [String: MLXArray]

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, h, w, 1]`: a gray picture from 0 to 1, the sides multiples of 32. Out: `[1, h, w, 2]`, the a and b of Lab.
    func callAsFunction(_ gray: MLXArray, stepDone: (Double) throws -> Void = { _ in }) throws -> MLXArray {
        let picture = (gray - MLXArray([0.485, 0.456, 0.406] as [Float])) / MLXArray([0.229, 0.224, 0.225] as [Float])
        let seen = try read(picture) { try stepDone($0 * 0.7) }
        var levels: [MLXArray] = [], x = seen[3]
        for level in 0 ..< 3 {
            x = try enlarge(x, beside: seen[2 - level], "decoder.layers.\(level)")
            levels.append(x)
        }
        let large = blurred(shuffled(relu(try conv(x, "decoder.last_shuf.conv.0")), 4))
        try MLXErrorGuard.evaluate(levels + [large])
        try stepDone(0.85)
        let colours = try colours(levels)
        let painted = matmul(large, colours.transposed())
        return try conv(concatenated([painted, picture], axis: -1), "refine_net.0.0")
    }

    // MARK: Reading the picture

    /// What the picture looks like at a quarter, an eighth, a sixteenth and a thirty-second of its size.
    private func read(_ picture: MLXArray, stepDone: (Double) throws -> Void) throws -> [MLXArray] {
        var x = picture, seen: [MLXArray] = []
        for (stage, count) in Self.blocks.enumerated() {
            let name = "encoder.arch.downsample_layers.\(stage)"
            x = stage == 0 ? try layerNorm(try conv(x, name + ".0", stride: 4), name + ".1", 1e-6)
                : try conv(try layerNorm(x, name + ".0", 1e-6), name + ".1", stride: 2)
            for block in 0 ..< count {
                let name = "encoder.arch.stages.\(stage).\(block)"
                var y = try conv(x, name + ".dwconv", padding: 3, groups: x.dim(-1))
                y = try linear(try layerNorm(y, name + ".norm", 1e-6), name + ".pwconv1")
                y = 0.5 * y * (1 + erf(y / Float(2).squareRoot()))
                x = x + (try linear(y, name + ".pwconv2")) * (try w(name + ".gamma"))
            }
            seen.append(try layerNorm(x, "encoder.arch.norm\(stage)", 1e-6))
            try MLXErrorGuard.evaluate([x] + seen.suffix(1))
            try stepDone(Double(stage + 1) / Double(Self.blocks.count))
        }
        return seen
    }

    // MARK: Back to a picture

    private func enlarge(_ x: MLXArray, beside seen: MLXArray, _ name: String) throws -> MLXArray {
        let large = blurred(shuffled(relu(try batchNorm(try conv(x, name + ".shuf.conv.0"), name + ".shuf.conv.1")), 2))
        let both = relu(concatenated([large, try batchNorm(seen, name + ".bn")], axis: -1))
        return try batchNorm(relu(try conv(both, name + ".conv.0", padding: 1)), name + ".conv.2")
    }

    /// `r * r` channels become `r` by `r` pixels.
    private func shuffled(_ x: MLXArray, _ r: Int) -> MLXArray {
        let h = x.dim(1), width = x.dim(2), channels = x.dim(3) / (r * r)
        return x.reshaped(1, h, width, channels, r, r).transposed(0, 1, 4, 2, 5, 3).reshaped(1, h * r, width * r, channels)
    }

    /// Each pixel averaged with the ones above and to the left, the first row and column counted twice.
    private func blurred(_ x: MLXArray) -> MLXArray {
        let edged = padded(x, widths: [0, [1, 0], [1, 0], 0], mode: .edge)
        let h = x.dim(1), width = x.dim(2)
        let rows = edged[0..., 0 ..< h] + edged[0..., 1 ..< h + 1]
        return (rows[0..., 0..., 0 ..< width] + rows[0..., 0..., 1 ..< width + 1]) / 4
    }

    // MARK: Colours

    /// `[100, 256]`: how much each colour goes with each of the enlarged picture's channels.
    private func colours(_ levels: [MLXArray]) throws -> MLXArray {
        let name = "decoder.color_decoder"
        let levelMarks = try w(name + ".level_embed.weight"), marks = try w(name + ".query_embed.weight")
        var values: [MLXArray] = [], keys: [MLXArray] = []
        for (index, level) in levels.enumerated() {
            let value = try conv(level, "\(name).input_proj.\(index)").reshaped(-1, 256) + levelMarks[index]
            values.append(value)
            keys.append(value + Self.places(level.dim(1), level.dim(2)))
        }
        var x = try w(name + ".query_feat.weight")
        for layer in 0 ..< 9 {
            let level = layer % 3
            let across = "\(name).transformer_cross_attention_layers.\(layer)", among = "\(name).transformer_self_attention_layers.\(layer)"
            let after = "\(name).transformer_ffn_layers.\(layer)"
            x = try layerNorm(x + (try attention(x + marks, keys[level], values[level], across + ".multihead_attn")), across + ".norm", 1e-5)
            x = try layerNorm(x + (try attention(x + marks, x + marks, x, among + ".self_attn")), among + ".norm", 1e-5)
            x = try layerNorm(x + (try linear(relu(try linear(x, after + ".linear1")), after + ".linear2")), after + ".norm", 1e-5)
        }
        x = try layerNorm(x, name + ".decoder_norm", 1e-5)
        for layer in 0 ..< 3 {
            x = try linear(x, "\(name).color_embed.layers.\(layer)")
            if layer < 2 { x = relu(x) }
        }
        return x
    }

    private func attention(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, _ name: String) throws -> MLXArray {
        let weight = split(try w(name + ".in_proj_weight"), parts: 3, axis: 0), bias = split(try w(name + ".in_proj_bias"), parts: 3, axis: 0)
        func heads(_ x: MLXArray, _ part: Int) -> MLXArray {
            (matmul(x, weight[part].transposed()) + bias[part]).reshaped(1, -1, 8, 32).transposed(0, 2, 1, 3)
        }
        let mixed = MLXFast.scaledDotProductAttention(queries: heads(queries, 0), keys: heads(keys, 1), values: heads(values, 2),
                                                      scale: 1 / Float(32).squareRoot(), mask: .none)
        return try linear(mixed.transposed(0, 2, 1, 3).reshaped(-1, 256), name + ".out_proj")
    }

    /// `[h * w, 256]`: waves that say where each cell is, first down, then across.
    static func places(_ h: Int, _ w: Int) -> MLXArray {
        func waves(_ count: Int) -> [[Float]] {
            (0 ..< count).map { index in
                let at = Float(index + 1) / (Float(count) + 1e-6) * 2 * .pi
                return (0 ..< 128).map { wave in
                    let angle = at / powf(10_000, Float(wave / 2 * 2) / 128)
                    return wave.isMultiple(of: 2) ? sinf(angle) : cosf(angle)
                }
            }
        }
        let down = waves(h), across = waves(w)
        return MLXArray(down.flatMap { row in across.flatMap { row + $0 } }, [h * w, 256])
    }

    // MARK: Parts

    private func conv(_ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0, groups: Int = 1) throws -> MLXArray {
        let y = conv2d(x, try w(name + ".weight"), stride: .init(stride), padding: .init(padding), groups: groups)
        return weights[name + ".bias"].map { y + $0 } ?? y
    }

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        matmul(x, try w(name + ".weight").transposed()) + (try w(name + ".bias"))
    }

    private func layerNorm(_ x: MLXArray, _ name: String, _ eps: Float) throws -> MLXArray {
        MLXFast.layerNorm(x, weight: try w(name + ".weight"), bias: try w(name + ".bias"), eps: eps)
    }

    private func batchNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        (x - (try w(name + ".running_mean"))) / sqrt(try w(name + ".running_var") + 1e-5) * (try w(name + ".weight")) + (try w(name + ".bias"))
    }

    private func relu(_ x: MLXArray) -> MLXArray { maximum(x, 0) }
}
