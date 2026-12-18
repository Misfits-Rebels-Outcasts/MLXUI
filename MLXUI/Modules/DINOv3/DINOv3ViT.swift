import Foundation
import MLX
import MLXNN

/// The DINOv3 ViT/16 image encoder shared by TripoSplat (ViT-H/16+, gated MLP) and TRELLIS.2 (ViT-L/16, GELU MLP,
/// 8-bit packed linears). TRELLIS.2 AM4a generalised TripoSplat's encoder to this; the TripoSplat configuration runs
/// the same operations in the same order as before (`DINOv3ViTEquivalenceTests` pins that).
nonisolated struct DINOv3ViT {
    nonisolated struct Config: Sendable, Equatable {
        var hiddenSize: Int
        var heads: Int
        var layers: Int
        var registerTokens: Int = 4
        var ropeTheta: Float = 100
        /// SwiGLU (`gate_proj`/`up_proj`/`down_proj`) instead of GELU (`up_proj`/`down_proj`).
        var gatedMLP: Bool
        /// Apply the checkpoint's affine `norm` before the final parameter-free layer norm. TRELLIS.2's conditioner
        /// skips it (reference `run_dinov3_layer_stack`); TripoSplat's applies it.
        var finalAffineNorm: Bool
        /// Full-precision tensors are cast to this before use (TripoSplat's reference imports BF16 as FP16).
        var tensorType: DType
        var headDim: Int { hiddenSize / heads }

        static let tripoSplatViTH = Config(hiddenSize: 1280, heads: 20, layers: 32, gatedMLP: true,
                                           finalAffineNorm: true, tensorType: .float16)
        static let trellis2ViTL = Config(hiddenSize: 1024, heads: 16, layers: 24, gatedMLP: false,
                                         finalAffineNorm: false, tensorType: .float32)
    }

    struct InvalidInput: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    let config: Config
    /// A full-precision tensor by checkpoint name, already in `config.tensorType`.
    let tensor: (String) throws -> MLXArray
    /// `x · Wᵀ (+ b)` for the named linear, dense or packed.
    let linear: (MLXArray, String, Bool) throws -> MLXArray

    private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        try MLXFast.layerNorm(x, weight: tensor(name + ".weight"), bias: tensor(name + ".bias"), eps: 1e-5)
    }

    // Prefix tokens (CLS + registers) are not rotated; patches follow in scan-line order.
    private func rotaryAngles(height: Int, width: Int) -> MLXArray {
        let count = config.headDim / 4
        let frequencies = (0..<count).map { 2 * Float.pi * pow(config.ropeTheta, -Float($0) / Float(count)) }
        var angles: [Float] = []
        angles.reserveCapacity(height * width * count * 2)
        for y in 0..<height {
            for x in 0..<width {
                for coordinate in [(2 * Float(y) + 1) / Float(height) - 1,
                                   (2 * Float(x) + 1) / Float(width) - 1] {
                    angles.append(contentsOf: frequencies.map { $0 * coordinate })
                }
            }
        }
        let half = MLXArray(angles).reshaped(1, 1, height * width, count * 2)
        return concatenated([half, half], axis: -1)
    }

    private func attention(_ x: MLXArray, _ name: String, cosines: MLXArray, sines: MLXArray) throws -> MLXArray {
        let prefix = 1 + config.registerTokens
        func project(_ suffix: String, bias: Bool = true) throws -> MLXArray {
            try linear(x, name + suffix, bias).reshaped(1, -1, config.heads, config.headDim).transposed(0, 2, 1, 3)
        }
        func rotate(_ tensor: MLXArray) -> MLXArray {
            let pre = tensor[0..., 0..., 0..<prefix, 0...]
            let patches = tensor[0..., 0..., prefix..., 0...]
            let (a, b) = patches.split(axis: -1)
            return concatenated([pre, patches * cosines + concatenated([-b, a], axis: -1) * sines], axis: 2)
        }
        let queries = try rotate(project(".q_proj"))
        let keys = try rotate(project(".k_proj", bias: false))
        let values = try project(".v_proj")
        let scale = 1 / Float(config.headDim).squareRoot()
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: x.dim(1), by: 256) {
            try Task.checkCancellation()
            let range = start..<min(start + 256, x.dim(1))
            let block = MLXFast.scaledDotProductAttention(queries: queries[0..., 0..., range, 0...],
                keys: keys, values: values, scale: scale, mask: nil)
            try MLXErrorGuard.evaluate(block)
            chunks.append(block)
        }
        return try linear(concatenated(chunks, axis: 2).transposed(0, 2, 1, 3).reshaped(1, -1, config.hiddenSize),
                          name + ".o_proj", true)
    }

    /// RGB in [0,1], NHWC, sides multiples of 16 up to 1024. Returns the prefix tokens plus one token per patch,
    /// layer-normalised without affine parameters.
    func encode(rgb: MLXArray) throws -> MLXArray {
        guard rgb.ndim == 4, rgb.dim(0) == 1, rgb.dim(3) == 3,
              [rgb.dim(1), rgb.dim(2)].allSatisfy({ (16...1024).contains($0) && $0.isMultiple(of: 16) }) else {
            throw InvalidInput(message: "Expected one RGB image with dimensions in multiples of 16 up to 1024")
        }
        try Task.checkCancellation()
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let std = MLXArray([Float(0.229), 0.224, 0.225])
        let pixels = (rgb.asType(.float32) - mean) / std
        let kernel = try tensor("embeddings.patch_embeddings.weight").transposed(0, 2, 3, 1)
        let patches = try conv2d(pixels, kernel, stride: 16) + tensor("embeddings.patch_embeddings.bias")
        var x = try concatenated([tensor("embeddings.cls_token"), tensor("embeddings.register_tokens"),
                                  patches.reshaped(1, -1, config.hiddenSize)], axis: 1)
        let angles = rotaryAngles(height: rgb.dim(1) / 16, width: rgb.dim(2) / 16)
        let cosines = cos(angles), sines = sin(angles)
        for index in 0..<config.layers {
            let name = "layer." + String(index)
            let attention = try attention(norm(x, name + ".norm1"), name + ".attention", cosines: cosines, sines: sines)
            x = try x + attention * tensor(name + ".layer_scale1.lambda1")
            let normalized = try norm(x, name + ".norm2")
            let hidden = config.gatedMLP
                ? try silu(linear(normalized, name + ".mlp.gate_proj", true)) * linear(normalized, name + ".mlp.up_proj", true)
                : try gelu(linear(normalized, name + ".mlp.up_proj", true))
            x = try x + linear(hidden, name + ".mlp.down_proj", true) * tensor(name + ".layer_scale2.lambda1")
            try MLXErrorGuard.evaluate(x)
        }
        let output = config.finalAffineNorm ? try norm(x, "norm") : x
        return (output - output.mean(axis: -1, keepDims: true)) / sqrt(output.variance(axis: -1, keepDims: true) + 1e-5)
    }
}
