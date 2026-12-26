import Foundation
import MLX

/// Florence-2 Base (Microsoft, MIT): a DaViT picture encoder, then a BART encoder and decoder that write what they see as text.
nonisolated struct Florence2Network {
    struct Missing: Error { let name: String }

    /// The photo is squeezed to this many pixels each way.
    static let side = 768
    static let window = 12
    static let depths = [1, 1, 9, 1]
    static let heads = [4, 8, 16, 32]
    static let layers = 6
    static let textHeads = 12
    /// BART's places start at 2.
    static let firstPlace = 2

    let weights: [String: MLXArray]

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    // MARK: Picture

    /// `[1, 768, 768, 3]`, already normalised, to `[1, 577, 768]`: one step for the whole photo and one for each of 24 x 24 places.
    func see(_ picture: MLXArray) throws -> MLXArray {
        var x = picture
        for stage in 0 ..< 4 {
            let name = "vision_tower.convs.\(stage)"
            if stage > 0 { x = try layerNorm(x, name + ".norm") }
            x = conv2d(x, try w(name + ".proj.weight"), stride: .init(stage == 0 ? 4 : 2), padding: .init(stage == 0 ? 3 : 1))
                + (try w(name + ".proj.bias"))
            if stage == 0 { x = try layerNorm(x, name + ".norm") }
            for depth in 0 ..< Self.depths[stage] {
                let block = "vision_tower.blocks.\(stage).\(depth)"
                x = try half(x, block + ".spatial_block", "window_attn") { try windows($0, $1, heads: Self.heads[stage]) }
                x.eval()   // block by block, so that the steps in between don't pile up in memory
                x = try half(x, block + ".channel_block", "channel_attn") { try channels($0, $1, groups: Self.heads[stage]) }
                x.eval()
            }
        }
        let h = x.dim(1), width = x.dim(2), size = x.dim(3)
        let across = try w("image_pos_embed.column_embeddings.weight")[0 ..< width].expandedDimensions(axis: 0)
        let down = try w("image_pos_embed.row_embeddings.weight")[0 ..< h].expandedDimensions(axis: 1)
        let places = concatenated([broadcast(across, to: [h, width, size / 2]), broadcast(down, to: [h, width, size / 2])], axis: -1)
        let seen = (x + places).reshaped(1, h * width, size) + (try w("visual_temporal_embed.pos_idx_to_embed")[0])
        let all = concatenated([seen.mean(axis: 1, keepDims: true), seen], axis: 1)
        return try layerNorm(matmul(all, try w("image_projection")), "image_proj_norm")
    }

    private func half(_ input: MLXArray, _ name: String, _ kind: String, attend: (MLXArray, String) throws -> MLXArray) throws -> MLXArray {
        var x = input + (try local(input, name + ".conv1"))
        x = x + (try attend(try layerNorm(x, "\(name).\(kind).norm"), "\(name).\(kind).fn"))
        x = x + (try local(x, name + ".conv2"))
        let wide = gelu(try linear(try layerNorm(x, name + ".ffn.norm"), name + ".ffn.fn.net.fc1"))
        return x + (try linear(wide, name + ".ffn.fn.net.fc2"))
    }

    private func local(_ x: MLXArray, _ name: String) throws -> MLXArray {
        conv2d(x, try w(name + ".fn.dw.weight"), padding: 1, groups: x.dim(3)) + (try w(name + ".fn.dw.bias"))
    }

    private func windows(_ x: MLXArray, _ name: String, heads: Int) throws -> MLXArray {
        let h = x.dim(1), width = x.dim(2), size = x.dim(3), side = Self.window
        let addH = (side - h % side) % side, addW = (side - width % side) % side, high = h + addH, wide = width + addW
        let cut = padded(x, widths: [0, [0, addH], [0, addW], 0]).reshaped(high / side, side, wide / side, side, size)
            .transposed(0, 2, 1, 3, 4).reshaped(-1, side * side, size)
        let parts = try linear(cut, name + ".qkv").reshaped(-1, side * side, 3, heads, size / heads).transposed(2, 0, 3, 1, 4)
        let seen = MLXFast.scaledDotProductAttention(queries: parts[0], keys: parts[1], values: parts[2],
                                                     scale: 1 / Float(size / heads).squareRoot(), mask: .none)
        let mixed = try linear(seen.transposed(0, 2, 1, 3).reshaped(-1, side * side, size), name + ".proj")
        return mixed.reshaped(high / side, wide / side, side, side, size).transposed(0, 2, 1, 3, 4)
            .reshaped(1, high, wide, size)[0..., 0 ..< h, 0 ..< width]
    }

    /// The channels of each group look at each other instead of the places.
    private func channels(_ x: MLXArray, _ name: String, groups: Int) throws -> MLXArray {
        let h = x.dim(1), width = x.dim(2), size = x.dim(3), count = h * width
        let parts = try linear(x, name + ".qkv").reshaped(count, 3, groups, size / groups).transposed(1, 2, 3, 0)
        let share = softmax(matmul(parts[0], parts[1].transposed(0, 2, 1)) / Float(count).squareRoot(), axis: -1)
        return try linear(matmul(share, parts[2]).transposed(2, 0, 1).reshaped(1, h, width, size), name + ".proj")
    }

    // MARK: Text

    /// What the picture and the question say together, for the decoder to look at.
    func read(picture: MLXArray, question: [Int32]) throws -> MLXArray {
        let name = "language_model.model.encoder"
        let words = take(try w("language_model.model.shared.weight"), MLXArray(question), axis: 0).expandedDimensions(axis: 0)
        var x = concatenated([picture, words], axis: 1)
        x = try layerNorm(x + (try places(name, from: 0, count: x.dim(1))), name + ".layernorm_embedding")
        for layer in 0 ..< Self.layers {
            let layer = "\(name).layers.\(layer)", own = layer + ".self_attn"
            let looked = try attend(try queries(x, own), try keys(x, own), own)
            x = try feed(try layerNorm(x + looked, layer + ".self_attn_layer_norm"), layer)
        }
        return x
    }

    typealias Pair = (keys: MLXArray, values: MLXArray)

    /// The decoder's memory: what it wrote, layer by layer, and what it looks at.
    struct Memory {
        fileprivate var own: [Pair] = []
        fileprivate let seen: [Pair]
        fileprivate(set) var count = 0
        var arrays: [MLXArray] { own.flatMap { [$0.keys, $0.values] } }
    }

    func memory(of read: MLXArray) throws -> Memory {
        Memory(seen: try (0 ..< Self.layers).map { try keys(read, "language_model.model.decoder.layers.\($0).encoder_attn") })
    }

    /// One more word: how likely each next one is, `[words]`.
    func next(_ token: Int32, _ memory: inout Memory) throws -> MLXArray {
        let name = "language_model.model.decoder"
        var x = take(try w("language_model.model.shared.weight"), MLXArray([token]), axis: 0).expandedDimensions(axis: 0)
        x = try layerNorm(x + (try places(name, from: memory.count, count: 1)), name + ".layernorm_embedding")
        for index in 0 ..< Self.layers {
            let layer = "\(name).layers.\(index)", own = layer + ".self_attn", other = layer + ".encoder_attn"
            var pair = try keys(x, own)
            if index < memory.own.count {
                pair = (concatenated([memory.own[index].keys, pair.keys], axis: 2), concatenated([memory.own[index].values, pair.values], axis: 2))
                memory.own[index] = pair
            } else {
                memory.own.append(pair)
            }
            x = try layerNorm(x + (try attend(try queries(x, own), pair, own)), layer + ".self_attn_layer_norm")
            x = try layerNorm(x + (try attend(try queries(x, other), memory.seen[index], other)), layer + ".encoder_attn_layer_norm")
            x = try feed(x, layer)
        }
        memory.count += 1
        return matmul(x[0, 0], try w("language_model.lm_head.weight").T)
    }

    private func places(_ name: String, from: Int, count: Int) throws -> MLXArray {
        try w(name + ".embed_positions.weight")[from + Self.firstPlace ..< from + Self.firstPlace + count]
    }

    private func feed(_ x: MLXArray, _ layer: String) throws -> MLXArray {
        try layerNorm(x + (try linear(gelu(try linear(x, layer + ".fc1")), layer + ".fc2")), layer + ".final_layer_norm")
    }

    private func heads(_ x: MLXArray) -> MLXArray { x.reshaped(1, x.dim(1), Self.textHeads, -1).transposed(0, 2, 1, 3) }
    private func queries(_ x: MLXArray, _ name: String) throws -> MLXArray { heads(try linear(x, name + ".q_proj")) }
    private func keys(_ x: MLXArray, _ name: String) throws -> Pair {
        (heads(try linear(x, name + ".k_proj")), heads(try linear(x, name + ".v_proj")))
    }

    private func attend(_ queries: MLXArray, _ pair: Pair, _ name: String) throws -> MLXArray {
        let seen = MLXFast.scaledDotProductAttention(queries: queries, keys: pair.keys, values: pair.values,
                                                     scale: 1 / Float(queries.dim(3)).squareRoot(), mask: .none)
        return try linear(seen.transposed(0, 2, 1, 3).reshaped(1, queries.dim(2), -1), name + ".out_proj")
    }

    // MARK: Pieces

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        matmul(x, try w(name + ".weight").T) + (try w(name + ".bias"))
    }

    private func layerNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        MLXFast.layerNorm(x, weight: try w(name + ".weight"), bias: try w(name + ".bias"), eps: 1e-5)
    }

    private func gelu(_ x: MLXArray) -> MLXArray { x * (1 + erf(x / Float(2).squareRoot())) / 2 }
}
