import Foundation
import MLX
import MLXNN
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4a moved TripoSplat's DINOv3 encoder onto the shared `DINOv3ViT`. TripoSplat's own parity test needs its
/// 1.7 GB checkpoint, so this pins the refactor without it: `Legacy` is the pre-AM4a encoder body copied verbatim, with
/// only its ViT-H constants (20 heads, width 1280, 32 layers) lifted to parameters, run against `DINOv3ViT` on the
/// TripoSplat configuration at a small size with random FP16 weights. The two must agree bit for bit.
struct DINOv3ViTEquivalenceTests {
    struct Legacy {
        let weights: [String: MLXArray]
        let heads: Int, width: Int, layers: Int

        private func weight(_ key: String) throws -> MLXArray {
            guard let tensor = weights[key] else { throw DINOv3ViT.InvalidInput(message: key) }
            return tensor.asType(.float16)
        }
        private func linear(_ x: MLXArray, _ name: String, bias: Bool = true) throws -> MLXArray {
            let projected = try matmul(x, weight(name + ".weight").T)
            return bias ? try projected + weight(name + ".bias") : projected
        }
        private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
            try MLXFast.layerNorm(x, weight: weight(name + ".weight"), bias: weight(name + ".bias"), eps: 1e-5)
        }
        private func rotaryAngles(height: Int, width: Int) -> MLXArray {
            let frequencies = (0..<16).map { 2 * Float.pi * pow(100, -Float($0) / 16) }
            var angles: [Float] = []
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
                try linear(x, name + suffix, bias: bias).reshaped(1, -1, heads, 64).transposed(0, 2, 1, 3)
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
                let range = start..<min(start + 256, x.dim(1))
                chunks.append(MLXFast.scaledDotProductAttention(queries: queries[0..., 0..., range, 0...],
                    keys: keys, values: values, scale: 0.125, mask: nil))
            }
            return try linear(concatenated(chunks, axis: 2).transposed(0, 2, 1, 3).reshaped(1, -1, width), name + ".o_proj")
        }
        func encode(rgb: MLXArray) throws -> MLXArray {
            let mean = MLXArray([Float(0.485), 0.456, 0.406])
            let std = MLXArray([Float(0.229), 0.224, 0.225])
            let pixels = (rgb.asType(.float32) - mean) / std
            let kernel = try weight("embeddings.patch_embeddings.weight").transposed(0, 2, 3, 1)
            let patches = try conv2d(pixels, kernel, stride: 16) + weight("embeddings.patch_embeddings.bias")
            var x = try concatenated([weight("embeddings.cls_token"), weight("embeddings.register_tokens"),
                                      patches.reshaped(1, -1, width)], axis: 1)
            let angles = rotaryAngles(height: rgb.dim(1) / 16, width: rgb.dim(2) / 16)
            let cosines = cos(angles), sines = sin(angles)
            for index in 0..<layers {
                let name = "layer." + String(index)
                let attention = try attention(norm(x, name + ".norm1"), name + ".attention", cosines: cosines, sines: sines)
                x = try x + attention * weight(name + ".layer_scale1.lambda1")
                let normalized = try norm(x, name + ".norm2")
                let gated = try silu(linear(normalized, name + ".mlp.gate_proj")) * linear(normalized, name + ".mlp.up_proj")
                x = try x + linear(gated, name + ".mlp.down_proj") * weight(name + ".layer_scale2.lambda1")
            }
            let output = try norm(x, "norm")
            return (output - output.mean(axis: -1, keepDims: true)) / sqrt(output.variance(axis: -1, keepDims: true) + 1e-5)
        }
    }

    static func randomWeights(width: Int, layers: Int, hidden: Int) -> [String: MLXArray] {
        var seed: UInt64 = 11
        func r(_ shape: [Int], scale: Float = 0.05) -> MLXArray {
            seed += 1
            return (MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale).asType(.bfloat16)
        }
        var w: [String: MLXArray] = [
            "embeddings.patch_embeddings.weight": r([width, 3, 16, 16]), "embeddings.patch_embeddings.bias": r([width]),
            "embeddings.cls_token": r([1, 1, width]), "embeddings.register_tokens": r([1, 4, width]),
            "norm.weight": r([width], scale: 1) + 1, "norm.bias": r([width]),
        ]
        for i in 0..<layers {
            let l = "layer.\(i)."
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"] { w[l + "attention.\(p).weight"] = r([width, width]) }
            for p in ["q_proj", "v_proj", "o_proj"] { w[l + "attention.\(p).bias"] = r([width]) }
            for n in ["norm1", "norm2"] { w[l + n + ".weight"] = r([width], scale: 1) + 1; w[l + n + ".bias"] = r([width]) }
            w[l + "layer_scale1.lambda1"] = r([width], scale: 1); w[l + "layer_scale2.lambda1"] = r([width], scale: 1)
            w[l + "mlp.gate_proj.weight"] = r([hidden, width]); w[l + "mlp.gate_proj.bias"] = r([hidden])
            w[l + "mlp.up_proj.weight"] = r([hidden, width]); w[l + "mlp.up_proj.bias"] = r([hidden])
            w[l + "mlp.down_proj.weight"] = r([width, hidden]); w[l + "mlp.down_proj.bias"] = r([width])
        }
        return w
    }

    @Test func tripoSplatConfigurationIsBitIdenticalToThePreRefactorEncoder() throws {
        let width = 128, heads = 2, layers = 3
        let weights = Self.randomWeights(width: width, layers: layers, hidden: 256)
        var config = DINOv3ViT.Config.tripoSplatViTH
        config.hiddenSize = width; config.heads = heads; config.layers = layers
        #expect(config.headDim == 64)
        let cast: (String) throws -> MLXArray = { key in
            guard let t = weights[key] else { throw DINOv3ViT.InvalidInput(message: key) }
            return t.asType(.float16)
        }
        let shared = DINOv3ViT(config: config, tensor: cast, linear: { x, name, bias in
            let projected = try matmul(x, cast(name + ".weight").T)
            return bias ? try projected + cast(name + ".bias") : projected
        })
        let pixels = (0..<(32 * 48 * 3)).map { Float($0 % 251) / 250 }
        let rgb = MLXArray(pixels).reshaped(1, 32, 48, 3)
        let new = try shared.encode(rgb: rgb)
        let old = try Legacy(weights: weights, heads: heads, width: width, layers: layers).encode(rgb: rgb)
        #expect(new.shape == [1, 11, width])
        #expect(try MLXErrorGuard.item(abs(new - old).max(), as: Float.self) == 0)
    }

    @Test func tripoSplatPresetIsTheShippedViTH() {
        let c = DINOv3ViT.Config.tripoSplatViTH
        #expect(c.hiddenSize == 1280 && c.heads == 20 && c.layers == 32 && c.headDim == 64)
        #expect(c.gatedMLP && c.finalAffineNorm && c.tensorType == .float16 && c.ropeTheta == 100 && c.registerTokens == 4)
    }
}
