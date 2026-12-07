import Foundation
import MLX
import MLXNN

/// ViT-H/16+ conditioning encoder for the pinned TripoSplat DINOv3 checkpoint.
nonisolated struct TripoSplatDINOEncoder {
    private let weights: [String: MLXArray]

    init(directory: URL) throws {
        let url = directory.appendingPathComponent("dino_v3_vit_h.safetensors")
        weights = try MLX.loadArrays(url: url)
    }

    private func weight(_ key: String) throws -> MLXArray {
        guard let tensor = weights[key] else {
            throw TripoSplatDecoder.InvalidInput(message: "Missing DINOv3 tensor " + key)
        }
        // The reference imports the BF16 checkpoint into FP16 before inference.
        return tensor.asType(.float16)
    }

    private func linear(_ x: MLXArray, _ name: String, bias: Bool = true) throws -> MLXArray {
        let projected = try matmul(x, weight(name + ".weight").T)
        return bias ? try projected + weight(name + ".bias") : projected
    }

    private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        try MLXFast.layerNorm(x, weight: weight(name + ".weight"), bias: weight(name + ".bias"), eps: 1e-5)
    }

    // Five unrotated prefix tokens are followed by patches in scan-line order.
    private func rotaryAngles(height: Int, width: Int) -> MLXArray {
        let frequencies = (0..<16).map { 2 * Float.pi * pow(100, -Float($0) / 16) }
        var angles: [Float] = []
        angles.reserveCapacity(height * width * 32)
        for y in 0..<height {
            for x in 0..<width {
                for coordinate in [(2 * Float(y) + 1) / Float(height) - 1,
                                   (2 * Float(x) + 1) / Float(width) - 1] {
                    angles.append(contentsOf: frequencies.map { $0 * coordinate })
                }
            }
        }
        let half = MLXArray(angles).reshaped(1, 1, height * width, 32)
        return concatenated([half, half], axis: -1)
    }

    private func attention(_ x: MLXArray, _ name: String, cosines: MLXArray, sines: MLXArray) throws -> MLXArray {
        func project(_ suffix: String, bias: Bool = true) throws -> MLXArray {
            try linear(x, name + suffix, bias: bias).reshaped(1, -1, 20, 64).transposed(0, 2, 1, 3)
        }
        func rotate(_ tensor: MLXArray) -> MLXArray {
            let pre = tensor[0..., 0..., 0..<5, 0...]
            let patches = tensor[0..., 0..., 5..., 0...]
            let (a, b) = patches.split(axis: -1)
            return concatenated([pre, patches * cosines + concatenated([-b, a], axis: -1) * sines], axis: 2)
        }
        let queries = try rotate(project(".q_proj"))
        let keys = try rotate(project(".k_proj", bias: false))
        let values = try project(".v_proj")
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: x.dim(1), by: 256) {
            try Task.checkCancellation()
            let range = start..<min(start + 256, x.dim(1))
            let block = MLXFast.scaledDotProductAttention(queries: queries[0..., 0..., range, 0...],
                keys: keys, values: values, scale: 0.125, mask: nil)
            try MLXErrorGuard.evaluate(block)
            chunks.append(block)
        }
        return try linear(concatenated(chunks, axis: 2).transposed(0, 2, 1, 3).reshaped(1, -1, 1280), name + ".o_proj")
    }

    /// RGB in [0,1], NHWC. Returns five prefix tokens plus one 1280-wide token per patch.
    func encode(rgb: MLXArray) throws -> MLXArray {
        guard rgb.ndim == 4, rgb.dim(0) == 1, rgb.dim(3) == 3,
              [rgb.dim(1), rgb.dim(2)].allSatisfy({ (16...1024).contains($0) && $0.isMultiple(of: 16) }) else {
            throw TripoSplatDecoder.InvalidInput(message: "Expected one RGB image with dimensions in multiples of 16 up to 1024")
        }
        try Task.checkCancellation()
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let std = MLXArray([Float(0.229), 0.224, 0.225])
        let pixels = (rgb.asType(.float32) - mean) / std
        let kernel = try weight("embeddings.patch_embeddings.weight").transposed(0, 2, 3, 1)
        let patches = try conv2d(pixels, kernel, stride: 16) + weight("embeddings.patch_embeddings.bias")
        var x = try concatenated([weight("embeddings.cls_token"), weight("embeddings.register_tokens"),
                                  patches.reshaped(1, -1, 1280)], axis: 1)
        let angles = rotaryAngles(height: rgb.dim(1) / 16, width: rgb.dim(2) / 16)
        let cosines = cos(angles), sines = sin(angles)
        for index in 0..<32 {
            let name = "layer." + String(index)
            let attention = try attention(norm(x, name + ".norm1"), name + ".attention", cosines: cosines, sines: sines)
            x = try x + attention * weight(name + ".layer_scale1.lambda1")
            let normalized = try norm(x, name + ".norm2")
            let gated = try silu(linear(normalized, name + ".mlp.gate_proj")) * linear(normalized, name + ".mlp.up_proj")
            x = try x + linear(gated, name + ".mlp.down_proj") * weight(name + ".layer_scale2.lambda1")
            try MLXErrorGuard.evaluate(x)
        }
        let output = try norm(x, "norm")
        return (output - output.mean(axis: -1, keepDims: true)) / sqrt(output.variance(axis: -1, keepDims: true) + 1e-5)
    }
}
