// Copyright 2026 the HuggingFace Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Implements the Inkling 2 Mini inference equations from mlx-vlm 0.8.2,
// mlx_vlm/models/inkling2, adapted for the pinned affine MLX checkpoint.
import Foundation
import MLX
import MLXNN
import MLXLMCommon

nonisolated struct InklingWeights {
    let tensors: [String: MLXArray]

    subscript(_ name: String) -> MLXArray {
        // The checkpoint index is validated before the model is constructed.
        guard let value = tensors[name] else { preconditionFailure("Missing Inkling tensor: \(name)") }
        return value
    }

    func linear(_ x: MLXArray, _ path: String, experts: MLXArray? = nil) -> MLXArray {
        let weight = self[path + ".weight"]
        let output: MLXArray
        if let scales = tensors[path + ".scales"] {
            let biases = self[path + ".biases"]
            let groupSize = 64
            let bits = weight.dim(-1) * 32 / (scales.dim(-1) * groupSize)
            if let experts {
                output = gatherQuantizedMM(
                    x, weight, scales: scales, biases: biases, rhsIndices: experts,
                    groupSize: groupSize, bits: bits)
            } else {
                output = quantizedMM(x, weight, scales: scales, biases: biases,
                                         groupSize: groupSize, bits: bits)
            }
        } else {
            output = matmul(x, weight.T)
        }
        if let bias = tensors[path + ".bias"] {
            return output + bias
        }
        return output
    }

    func embedding(_ ids: MLXArray, _ path: String) -> MLXArray {
        dequantized(self[path + ".weight"][ids], scales: self[path + ".scales"][ids],
                    biases: self[path + ".biases"][ids], groupSize: 64, bits: 8)
    }
}

/// The short-context port uses chronological K/V storage for every visit. The processor
/// bounds the entire request and each generation, so no ring reorder is needed.
nonisolated final class InklingModel: Module, LanguageModel {
    static let width = 2304
    static let epsilon: Float = 1e-6
    static let visits = Array(0..<6) + Array(repeating: Array(6..<18), count: 3).flatMap { $0 }
        + Array(18..<24)
    static let globalLayers: Set<Int> = [5, 11, 17, 23]

    private let weights: InklingWeights
    private let root = "language_model.model."

    init(weights: InklingWeights) {
        self.weights = weights
        super.init()
    }

    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        Self.visits.map { _ in CacheList(KVCacheSimple(), ArraysCache(size: 4)) }
    }

    func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens
        let count = tokens.dim(-1)
        let image = try input.image.map { try InklingVision(weights: weights).encode($0) }
        let consumed = try prefill.forEachChunk(total: count, reserving: 1, defaultStepSize: 128, maximumStepSize: 128) { range in
            let chunk = tokens[.ellipsis, range]
            let hidden = self.hidden(chunk, cache: cache, image: image)
            eval(hidden, cache)
        }
        let last = tokens[.ellipsis, consumed..<count]
        let output = logits(hidden(last, cache: cache, image: image))
        prefill.progress?(count, count)
        return .logits(LMOutput(logits: output))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        logits(hidden(inputs, cache: cache, image: nil))
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        let scores = weights.linear(hidden.asType(.float32), "language_model.lm_head")
        return (tanh(scores / 30) * 30)[.ellipsis, ..<200058]
    }

    private func rmsWithoutWeight(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: Self.epsilon)
    }

    private func norm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weights[name + ".weight"], eps: Self.epsilon)
    }

    private func hidden(_ ids: MLXArray, cache: [any KVCache]?, image: InklingVision.Features?) -> MLXArray {
        let ids = ids.reshaped(1, -1)
        var x = norm(weights.embedding(ids, root + "embed_tokens"), root + "embed_norm")
        if let image {
            let offset = ((cache?.first as? CacheList)?[0]).map(\.offset) ?? 0
            let positions = MLXArray(Array(offset..<(offset + ids.dim(1))))
            let indices = clip(positions - image.start, min: 0, max: image.values.dim(0) - 1)
            x = which((ids .== InklingPrompt.imageToken).expandedDimensions(axis: -1),
                      image.values[indices].asType(x.dtype).expandedDimensions(axis: 0), x)
        }
        var blocks: [MLXArray] = []
        var prelude = x
        var preludeBlocks: [MLXArray] = []
        var bank: MLXArray?
        for (visit, layer) in Self.visits.enumerated() {
            if layer == 6 {
                if visit == 6 {
                    prelude = x
                    preludeBlocks = blocks
                } else {
                    let states = stacked(Array(blocks.dropFirst(preludeBlocks.count + 1)) + [x], axis: -2)
                    bank = rmsWithoutWeight(states.asType(.float32))
                    x = prelude
                    blocks = preludeBlocks
                }
            }
            var messages: MLXArray?
            if let bank, layer < 18 {
                let query = weights[root + "message_queries"][layer - 6]
                let scores = matmul(query, bank.swappedAxes(-1, -2)) / sqrt(Float(Self.width))
                messages = matmul(softmax(scores, axis: -1), bank)
            }
            let visitCache = cache?[visit] as? CacheList
            x = decode(x, layer: layer, blocks: &blocks,
                       kv: visitCache?[0], conv: visitCache?[1] as? ArraysCache, messages: messages)
        }
        return norm(mix(blocks, x, query: weights[root + "final_input.query"])[.ellipsis, 0, 0...],
                    root + "norm").asType(x.dtype)
    }

    private func mix(_ blocks: [MLXArray], _ partial: MLXArray, query: MLXArray) -> MLXArray {
        let states = stacked(blocks + [partial], axis: -2).asType(.float32)
        let keys = rmsWithoutWeight(states)
        let scores = matmul(keys, query.reshaped(-1, Self.width).T) / sqrt(Float(Self.width))
        return matmul(softmax(scores, axis: -2).swappedAxes(-1, -2), keys)
    }

    private func blend(_ x: MLXArray, _ message: MLXArray, _ path: String) -> MLXArray {
        let pair = concatenated([x, message].map {
            rmsWithoutWeight($0)
        }, axis: -1)
        let down = weights[path + ".down_weight"]
        let hidden = matmul(pair.asType(down.dtype), down.T).asType(.float32)
        let forget = tanh(matmul(hidden, weights[path + ".forget_weight"].T))
        let gain = tanh(matmul(hidden, weights[path + ".gain_weight"].T))
        return (1 - forget) * x + gain * message
    }

    private func decode(
        _ x: MLXArray, layer: Int, blocks: inout [MLXArray], kv: (any KVCache)?,
        conv: ArraysCache?, messages: MLXArray?
    ) -> MLXArray {
        let global = Self.globalLayers.contains(layer)
        let path = root + "layers.\(layer)."
        let mixed = layer == 0 ? x.expandedDimensions(axis: -2)
            : mix(blocks, x, query: weights[path + "attention_input.query"])
        let inputs = ["attn", "k", "v"].enumerated().map { index, name in
            var part = mixed[.ellipsis, global ? index : 0, 0...]
            if let messages {
                part = blend(part, messages[.ellipsis, index, 0...], path + "controllers." + name)
            }
            let normName = global ? ["q", "k", "v"][index] + "_input_layernorm" : "input_layernorm"
            return norm(part, path + normName).asType(x.dtype)
        }
        let attended = attention(inputs, path: path + "self_attn.", global: global, kv: kv, conv: conv)
        let boundary = layer.isMultiple(of: 6)
        var residual = shortConvolution(attended, path: path + "attn_sconv", cache: conv, index: 2)
            .asType(.float32)
        if boundary {
            blocks.append(x)
        } else {
            residual = residual + x.asType(.float32)
        }
        var hidden = mix(blocks, residual, query: weights[path + "mlp_input.query"])[.ellipsis, 0, 0...]
        if let messages {
            hidden = blend(hidden, messages[.ellipsis, 3, 0...], path + "controllers.mlp")
        }
        hidden = norm(hidden, path + "post_attention_layernorm").asType(x.dtype)
        let experts = moe(hidden, path: path + "mlp.")
        let output = shortConvolution(experts, path: path + "mlp_sconv", cache: conv, index: 3)
        return (output.asType(.float32) + residual).asType(x.dtype)
    }

    private func convolutionContext(_ x: MLXArray, cache: ArraysCache?, index: Int) -> MLXArray {
        let state = cache?[index] ?? MLXArray.zeros([1, 3, x.dim(-1)])
        let context = concatenated([state, x.asType(.float32)], axis: 1)
        cache?[index] = context[0..., (context.dim(1) - 3)..., 0...]
        return context
    }

    private func shortConvolution(_ x: MLXArray, path: String, cache: ArraysCache?, index: Int) -> MLXArray {
        let context = convolutionContext(x, cache: cache, index: index)
        let weight = weights[path + ".conv.weight"].asType(.float32)
        let result = conv1d(context, weight, groups: x.dim(-1))
        return ((result + x.asType(.float32)) / sqrt(Float(5))).asType(x.dtype)
    }

    private func dynamicConvolution(
        _ x: MLXArray, input: MLXArray, path: String, cache: ArraysCache?, index: Int
    ) -> MLXArray {
        let length = x.dim(1)
        let context = convolutionContext(x, cache: cache, index: index)
        let taps = weights[path + ".static_weight"].T.reshaped(8, -1, 4)
            + weights.linear(input, path + ".weight_proj").asType(.float32).reshaped(1, length, 8, 1, 4)
        var out = MLXArray.zeros([1, length, 8, 128])
        for lag in 0..<4 {
            let start = 3 - lag
            let values = context[0..., start..<(start + length), 0...].reshaped(out.shape)
            out = out + values * taps[.ellipsis, lag]
        }
        return ((out.reshaped(x.shape) + x.asType(.float32)) / 3).asType(x.dtype)
    }

    private func clipped(_ x: MLXArray, at limit: Float, scale: MLXArray? = nil) -> MLXArray {
        var y = x.asType(.float32)
        if let scale { y = y * scale.asType(.float32) }
        let norm = sqrt(sum(square(y), axis: -1, keepDims: true))
        return (y * minimum(limit / (norm + 1e-6), 1)).asType(x.dtype)
    }

    private func attention(
        _ input: [MLXArray], path: String, global: Bool, kv: (any KVCache)?, conv: ArraysCache?
    ) -> MLXArray {
        let x = input[0]
        let length = x.dim(1)
        var keyValues = ["k", "v"].enumerated().map { index, name in
            let source = input[index + 1]
            let projected = weights.linear(source, path + name + "_proj")
            let convolution = path + name + "_sconv"
            let result = global
                ? dynamicConvolution(projected, input: source, path: convolution, cache: conv, index: index)
                : shortConvolution(projected, path: convolution, cache: conv, index: index)
            return result.reshaped(1, length, 8, 128)
        }
        var q = clipped(weights.linear(x, path + "q_proj").reshaped(1, length, 24, 128),
                        at: 22.627417, scale: weights[path + "q_scale"])
        var relative = clipped(weights.linear(x, path + "r_proj").reshaped(1, length, 24, 16),
                               at: 8, scale: weights[path + "rel_scale"])
        if global, let kv, kv.offset + length > 8192 {
            let positions = MLXArray(Array((kv.offset + 1)...(kv.offset + length))).asType(.float32)
            let tau = (1 + 0.1 * log(maximum(positions / 8192, 1))).reshaped(1, length, 1, 1)
            q = (q.asType(.float32) * tau).asType(x.dtype)
            relative = (relative.asType(.float32) * tau).asType(x.dtype)
        }
        keyValues[0] = clipped(keyValues[0], at: 22.627417)
        keyValues[1] = rmsWithoutWeight(keyValues[1].asType(.float32))
            .asType(x.dtype)
        var k = keyValues[0].transposed(0, 2, 1, 3)
        var v = keyValues[1].transposed(0, 2, 1, 3)
        if let kv { (k, v) = kv.update(keys: k, values: v) }
        let size = k.dim(2)
        let extent = 1024
        let qPositions = MLXArray(Array((size - length)..<size)).reshaped(length, 1)
        let kPositions = MLXArray(Array(0..<size)).reshaped(1, size)
        let distance = qPositions - kPositions
        let relativeLogits = matmul(relative, weights[path + "rel_proj"].asType(x.dtype))
            .transposed(0, 2, 1, 3)
        let gather = broadcast(clip(distance, min: 0, max: extent - 1), to: [1, 24, length, size])
        let band = takeAlong(relativeLogits, gather, axis: -1)
        let valid = distance .>= 0
        let near = distance .< extent
        let allowed = global ? valid : logicalAnd(valid, near)
        let mask = which(allowed, which(near, band, MLXArray(0).asType(x.dtype)),
                         MLXArray(-1e30 as Float).asType(x.dtype))
        let sink = weights.linear(x, path + "sink_proj").transposed(0, 2, 1).expandedDimensions(axis: -1)
        let zero = MLXArray.zeros([1, 8, 1, 128], dtype: x.dtype)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3), keys: concatenated([k, zero], axis: 2),
            values: concatenated([v, zero], axis: 2), scale: 1 / sqrt(Float(128)),
            mask: .array(concatenated([mask, sink.asType(x.dtype)], axis: -1)))
        let flattened = attended.transposed(0, 2, 1, 3).reshaped(1, length, -1)
        let gate = sigmoid(weights.linear(x, path + "gate_proj").asType(.float32))
        return weights.linear((flattened.asType(.float32) * gate).asType(x.dtype), path + "o_proj")
    }

    private func moe(_ x: MLXArray, path: String) -> MLXArray {
        let scores = sigmoid(matmul(x.asType(.float32), weights[path + "gate_weight"].asType(.float32).T))
        let corrected = scores + weights[path + "e_score_correction_bias"]
        let routes = argPartition(-corrected, kth: 7, axis: -1)[.ellipsis, ..<8]
        var scales = takeAlong(scores, routes, axis: -1)
        scales = scales / (sum(scales, axis: -1, keepDims: true) + 1e-20) * 8
        let input = x.expandedDimensions(axes: [-2, -3])
        let expertPath = path + "switch_mlp."
        let up = weights.linear(input, expertPath + "up_proj", experts: routes).asType(.float32)
        let gate = weights.linear(input, expertPath + "gate_proj", experts: routes).asType(.float32)
        let activation = (tanh(gate / 4) * 4 * sigmoid(gate) * tanh(up / 25) * 25).asType(x.dtype)
        let down = weights.linear(activation, expertPath + "down_proj", experts: routes).squeezed(axis: -2)
        return sum(down.asType(.float32) * scales.expandedDimensions(axis: -1), axis: -2).asType(x.dtype)
    }
}
