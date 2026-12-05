import Foundation
import MLX
import MLXNN

/// Publisher FLUX.2 autoencoder, encoder half, with the TripoSplat conditioning layout.
nonisolated struct TripoSplatVAEEncoder {
    private let weights: [String: MLXArray]

    init(directory: URL) throws {
        let file = directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
        weights = try MLX.loadArrays(url: file).filter { $0.key.hasPrefix("encoder.") || $0.key.hasPrefix("quant_conv.") }
    }

    private func weight(_ name: String) throws -> MLXArray {
        guard let tensor = weights[name] else {
            throw TripoSplatDecoder.InvalidInput(message: "Missing FLUX.2 encoder tensor " + name)
        }
        return tensor.dtype == .bfloat16 ? tensor.asType(.float16) : tensor
    }

    private func convolution(_ x: MLXArray, _ name: String, stride: Int = 1) throws -> MLXArray {
        let kernel = try weight(name + ".weight").transposed(0, 2, 3, 1)
        let padding = stride == 1 ? kernel.dim(1) / 2 : 0
        return try conv2d(x, kernel, stride: .init(stride), padding: .init(padding)) + weight(name + ".bias")
    }

    private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        // SplatStudio uses MLX GroupNorm's default interleaved channel grouping.
        let normalized = GroupNorm(groupCount: 32, dimensions: x.dim(-1), eps: 1e-6, affine: false)(x)
        return try normalized * weight(name + ".weight") + weight(name + ".bias")
    }

    private func residual(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let h = try convolution(silu(norm(x, name + ".norm1")), name + ".conv1")
        let out = try convolution(silu(norm(h, name + ".norm2")), name + ".conv2")
        let shortcut = try x.dim(-1) == out.dim(-1) ? x : convolution(x, name + ".conv_shortcut")
        return out + shortcut
    }

    private func attention(_ x: MLXArray) throws -> MLXArray {
        let name = "encoder.mid_block.attentions.0"
        let h = try norm(x, name + ".group_norm").reshaped(1, -1, x.dim(-1))
        func project(_ input: MLXArray, _ suffix: String) throws -> MLXArray {
            try matmul(input, weight(name + suffix + ".weight").T) + weight(name + suffix + ".bias")
        }
        let q = try project(h, ".to_q").expandedDimensions(axis: 1)
        let k = try project(h, ".to_k").expandedDimensions(axis: 1)
        let v = try project(h, ".to_v").expandedDimensions(axis: 1)
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: h.dim(1), by: 256) {
            try Task.checkCancellation()
            let range = start..<min(start + 256, h.dim(1))
            let block = MLXFast.scaledDotProductAttention(queries: q[0..., 0..., range, 0...],
                keys: k, values: v, scale: 1 / sqrt(Float(x.dim(-1))), mask: nil)
            try MLXErrorGuard.evaluate(block)
            chunks.append(block)
        }
        let attended = concatenated(chunks, axis: 2).reshaped(h.shape)
        return try x + project(attended, ".to_out.0").reshaped(x.shape)
    }

    /// RGB in [0,1], NHWC. Optional standard-normal noise uses the reference NCHW layout.
    func encode(rgb: MLXArray, noise: MLXArray? = nil) throws -> MLXArray {
        guard rgb.ndim == 4, rgb.dim(0) == 1, rgb.dim(3) == 3,
              [rgb.dim(1), rgb.dim(2)].allSatisfy({ (16...1024).contains($0) && $0.isMultiple(of: 16) }) else {
            throw TripoSplatDecoder.InvalidInput(message: "Expected one RGB image with dimensions in multiples of 16 up to 1024")
        }
        try Task.checkCancellation()
        var x = try convolution(rgb.asType(.float32) * 2 - 1, "encoder.conv_in")
        for stage in 0..<4 {
            let name = "encoder.down_blocks." + String(stage)
            for index in 0..<2 {
                try Task.checkCancellation()
                x = try residual(x, name + ".resnets." + String(index))
                try MLXErrorGuard.evaluate(x)
            }
            if stage < 3 {
                let padded = MLX.padded(x, widths: [0, [0, 1], [0, 1], 0])
                x = try convolution(padded, name + ".downsamplers.0.conv", stride: 2)
            }
        }
        x = try residual(x, "encoder.mid_block.resnets.0")
        x = try attention(x)
        x = try residual(x, "encoder.mid_block.resnets.1")
        x = try convolution(silu(norm(x, "encoder.conv_norm_out")), "encoder.conv_out")
        let moments = try convolution(x, "quant_conv").transposed(0, 3, 1, 2)
        let (mean, logVariance) = moments.split(axis: 1)
        var latent = mean
        if let noise {
            guard noise.shape == mean.shape else {
                throw TripoSplatDecoder.InvalidInput(message: "Unexpected FLUX.2 encoder noise dimensions")
            }
            latent = mean + exp(logVariance * 0.5) * noise
        }
        let height = latent.dim(2) / 2, width = latent.dim(3) / 2
        let packed = latent.reshaped(1, 32, height, 2, width, 2).transposed(0, 2, 4, 1, 3, 5)
            .reshaped(1, height * width, 128)
        // The verified reference encoder takes per-image BatchNorm statistics.
        let normalized = (packed - packed.mean(axis: 1, keepDims: true)) * rsqrt(packed.variance(axis: 1, keepDims: true) + 1e-5)
        try MLXErrorGuard.evaluate(normalized)
        return normalized.asType(.float32)
    }
}
