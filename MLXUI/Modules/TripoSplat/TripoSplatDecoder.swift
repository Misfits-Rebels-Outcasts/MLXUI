import Foundation
import MLX
import MLXNN

/// TripoSplat's octree probability network and elastic Gaussian decoder.
/// Inputs are one object's normalized XYZ coordinates and its 8192 × 16 flow latent.
nonisolated struct TripoSplatDecoder {
    struct InvalidInput: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private let weights: [String: MLXArray]
    private let width = 1024
    private let heads = 16
    private let headSize = 64

    init(directory: URL) throws {
        let url = directory.appendingPathComponent("triposplat_vae_decoder_fp16.safetensors")
        weights = try MLX.loadArrays(url: url)
    }

    func parameter(_ key: String) throws -> MLXArray {
        guard let value = weights[key] else { throw InvalidInput(message: "Missing decoder tensor " + key) }
        return value
    }

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let weight = try parameter(name + ".weight")
        let bias = try parameter(name + ".bias")
        guard weight.ndim == 2, x.dim(-1) == weight.dim(1), bias.shape == [weight.dim(0)] else {
            throw InvalidInput(message: "Unexpected decoder tensor dimensions for " + name)
        }
        return matmul(x.asType(weight.dtype), weight.T) + bias
    }

    private func normalized(_ x: MLXArray, affine: String? = nil, epsilon: Float = 1e-6) throws -> MLXArray {
        let weight = try affine.map { try parameter($0 + ".weight").asType(.float32) }
        let bias = try affine.map { try parameter($0 + ".bias").asType(.float32) }
        return MLXFast.layerNorm(x.asType(.float32), weight: weight, bias: bias, eps: epsilon).asType(x.dtype)
    }

    private func normalizeHeads(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let f = x.asType(.float32)
        let length = maximum(sqrt(square(f).sum(axis: -1, keepDims: true)), Float(1e-12))
        let gamma = try parameter(name + ".gamma")
        guard gamma.shape == [heads, headSize] else { throw InvalidInput(message: "Invalid attention head scale") }
        return (f / length * gamma.asType(.float32) * sqrt(Float(headSize))).asType(x.dtype)
    }

    /// Every query chunk attends to the complete key/value sequence. Evaluating chunks
    /// eagerly keeps the expanded attention workspaces from accumulating in the graph.
    private func attention(_ x: MLXArray, context: MLXArray?, name: String) throws -> MLXArray {
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        if let context {
            q = try linear(x, name + ".to_q")
            (k, v) = try linear(context, name + ".to_kv").split(axis: -1)
        } else {
            let qkv = try linear(x, name + ".to_qkv").split(parts: 3, axis: -1)
            (q, k, v) = (qkv[0], qkv[1], qkv[2])
        }
        let queries = try normalizeHeads(q.reshaped(1, -1, heads, headSize), name + ".q_rms_norm").transposed(0, 2, 1, 3)
        let keys = try normalizeHeads(k.reshaped(1, -1, heads, headSize), name + ".k_rms_norm").transposed(0, 2, 1, 3)
        let values = v.reshaped(1, -1, heads, headSize).transposed(0, 2, 1, 3)
        var blocks: [MLXArray] = []
        for first in stride(from: 0, to: x.dim(1), by: 256) {
            try Task.checkCancellation()
            let range = first..<min(first + 256, x.dim(1))
            let block = MLXFast.scaledDotProductAttention(queries: queries[0..., 0..., range, 0...],
                keys: keys, values: values, scale: 1 / sqrt(Float(headSize)), mask: nil)
            try MLXErrorGuard.evaluate(block)
            blocks.append(block)
        }
        let joined = concatenated(blocks, axis: 2).transposed(0, 2, 1, 3).reshaped(1, -1, width)
        return try linear(joined, name + ".to_out")
    }

    private func feedForward(_ x: MLXArray, _ name: String) throws -> MLXArray {
        try linear(geluApproximate(linear(x, name + ".mlp.0")), name + ".mlp.2")
    }

    private func pointEmbedding(_ points: MLXArray, prefix: String) throws -> MLXArray {
        guard points.ndim == 3, points.dim(0) == 1, points.dim(1) > 0, points.dim(2) == 3 else {
            throw InvalidInput(message: "Expected a nonempty set of 3D points")
        }
        let bands = width / 6
        let frequencies = MLXArray((0..<bands).map { pow(Float(2), 10 * Float($0) / Float(bands - 1)) })
        let angles = points.asType(.float32).expandedDimensions(axis: -1) * frequencies * Float.pi
        let embedding = concatenated([sin(angles), cos(angles)], axis: -1).reshaped(1, -1, bands * 6)
        let padded = concatenated([embedding, MLXArray.zeros([1, points.dim(1), width - bands * 6])], axis: -1)
        let projected = try linear(points, prefix + ".in_proj")
        return try linear(projected + padded.asType(projected.dtype), prefix + ".input_layer")
    }

    private func validateLatent(_ latent: MLXArray) throws {
        guard latent.shape == [1, 8192, 16] else {
            throw InvalidInput(message: "Expected a TripoSplat flow latent of shape [1, 8192, 16]")
        }
    }

    func octreeLogits(points: MLXArray, resolution: Int, latent: MLXArray) throws -> MLXArray {
        try validateLatent(latent)
        let angles = MLXArray((0..<128).map { 2 * Float.pi * Float(resolution) * exp(-log(Float(1024)) * Float($0) / 128) })
        let embedding = concatenated([cos(angles), sin(angles)]).reshaped(1, 256)
        let level = try linear(silu(linear(embedding, "octree.l_embedder.mlp.0")), "octree.l_embedder.mlp.2")
        let modulation = try linear(silu(level), "octree.adaLN_modulation.1").split(parts: 6, axis: -1)
        var h = try pointEmbedding(points, prefix: "octree")
        for index in 0..<4 {
            let prefix = "octree.blocks." + String(index)
            let q = try normalized(h) * (1 + modulation[1]) + modulation[0]
            h = try h + attention(q, context: latent, name: prefix + ".cross_attn") * modulation[2]
            let f = try normalized(h) * (1 + modulation[4]) + modulation[3]
            h = try h + feedForward(f, prefix + ".mlp") * modulation[5]
            try MLXErrorGuard.evaluate(h)
        }
        return try linear(normalized(h, epsilon: 1e-5), "octree.out_proj")
    }

    /// Thirty-two Gaussian parameter sets per sampled octree point.
    func gaussianFeatures(points: MLXArray, latent: MLXArray) throws -> MLXArray {
        try validateLatent(latent)
        var h = try pointEmbedding(points, prefix: "gs")
        for index in 0..<16 {
            let prefix = "gs.blocks." + String(index)
            h = try h + attention(normalized(h), context: nil, name: prefix + ".self_attn")
            h = try h + attention(normalized(h, affine: prefix + ".norm2"), context: latent, name: prefix + ".cross_attn")
            h = try h + feedForward(normalized(h), prefix + ".mlp")
            try MLXErrorGuard.evaluate(h)
        }
        return try linear(normalized(h, epsilon: 1e-5), "gs.out_proj")
    }
}
