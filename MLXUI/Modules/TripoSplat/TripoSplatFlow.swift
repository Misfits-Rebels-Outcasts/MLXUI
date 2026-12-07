import Foundation
import MLX
import MLXNN

nonisolated struct TripoSplatFlow {
    struct State {
        var latent: MLXArray
        var camera: MLXArray
    }

    private let weights: [String: MLXArray]
    private let positions: MLXArray

    init(directory: URL) throws {
        weights = try MLX.loadArrays(url: directory.appendingPathComponent("triposplat_fp16.safetensors"))
        // The tested TripoFlux MLX runner generates a base-2/3/5 Halton sequence.
        var coordinates: [Float] = []
        coordinates.reserveCapacity(8192 * 3)
        for token in 0..<8192 {
            for base in [2, 3, 5] {
                var n = token, factor = 1.0 / Double(base), value = 0.0
                while n > 0 {
                    value += Double(n % base) * factor
                    n /= base
                    factor /= Double(base)
                }
                coordinates.append(Float(value))
            }
        }
        let octaves = (0..<16).map(Float.init)
        let fractional: [Float] = (0..<154).map { Float($0) / 154 * 16 }
        let logs = octaves + fractional
        let frequencies = pow(MLXArray(Float(2)), MLXArray(logs))
        let angles = MLXArray(coordinates).reshaped(1, 8192, 3, 1) * frequencies * 2 * Float.pi
        let embedding = concatenated([sin(angles), cos(angles)], axis: -1).reshaped(1, 8192, 1020)
        positions = concatenated([embedding, MLXArray.zeros([1, 8192, 4])], axis: -1).asType(.float16)
        try MLXErrorGuard.evaluate(positions)
    }

    private func weight(_ key: String) throws -> MLXArray {
        guard let w = weights[key] else {
            throw TripoSplatDecoder.InvalidInput(message: "Missing TripoSplat flow tensor " + key)
        }
        return w
    }

    private func linear(_ x: MLXArray, _ name: String, bias: Bool = true) throws -> MLXArray {
        let y = try matmul(x, weight(name + ".weight").T)
        return bias ? try y + weight(name + ".bias") : y
    }

    private func norm(_ x: MLXArray, affine: String? = nil, eps: Float = 1e-6) throws -> MLXArray {
        let f = x.asType(.float32)
        var y = (f - f.mean(axis: -1, keepDims: true)) / sqrt(f.variance(axis: -1, keepDims: true) + eps)
        if let affine { y = try y * weight(affine + ".weight").asType(.float32) + weight(affine + ".bias").asType(.float32) }
        return y.asType(x.dtype)
    }

    private func angles(_ x: MLXArray, name: String) throws -> MLXArray {
        let h = try norm(x, affine: name + ".norm", eps: 1e-5)
        let gated = try silu(linear(h, name + ".gate_map", bias: false)) * linear(h, name + ".content_map", bias: false)
        let delta = try linear(gated, name + ".final_map", bias: false).reshaped(1, -1, 16, 3)
        var bands: [MLXArray] = []
        for axis in 0..<3 {
            let f = try weight(name + ".freqs_" + String(axis))
            let t = tanh(f)
            let d = delta[0..., 0..., 0..., axis..<(axis + 1)]
            bands.append((d * t + d * (f - t)) * Float.pi)
        }
        return concatenated(bands, axis: -1).asType(.float32)
    }

    private func attention(_ x: MLXArray, name: String, angles: MLXArray) throws -> MLXArray {
        let qkv = try linear(x, name + ".qkv").split(parts: 3, axis: -1)
        let c = cos(angles), s = sin(angles)
        func rotateAndNormalize(_ tensor: MLXArray, _ key: String) throws -> MLXArray {
            let pairs = tensor.asType(.float32).reshaped(1, -1, 16, 32, 2)
            let (re, im) = pairs.split(axis: -1)
            let a = re.squeezed(axis: -1), b = im.squeezed(axis: -1)
            let f = stacked([a * c - b * s, a * s + b * c], axis: -1).reshaped(1, -1, 16, 64)
                .asType(tensor.dtype).asType(.float32)
            let normalized = try f / sqrt(square(f).sum(axis: -1, keepDims: true) + 1e-12) * weight(name + key).asType(.float32) * 8
            return normalized.asType(tensor.dtype).transposed(0, 2, 1, 3)
        }
        let q = try rotateAndNormalize(qkv[0], ".q_norm.gamma")
        let k = try rotateAndNormalize(qkv[1], ".k_norm.gamma")
        let v = qkv[2].reshaped(1, -1, 16, 64).transposed(0, 2, 1, 3)
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: x.dim(1), by: 256) {
            try Task.checkCancellation()
            let range = start..<min(start + 256, x.dim(1))
            let chunk = MLXFast.scaledDotProductAttention(queries: q[0..., 0..., range, 0...], keys: k, values: v,
                                                          scale: 0.125, mask: nil)
            try MLXErrorGuard.evaluate(chunk)
            chunks.append(chunk)
        }
        return try linear(concatenated(chunks, axis: 2).transposed(0, 2, 1, 3).reshaped(1, -1, 1024), name + ".out")
    }

    private func block(_ input: MLXArray, name: String, positional: String, modulation: MLXArray?) throws -> MLXArray {
        try Task.checkCancellation()
        let rotation = try angles(input, name: positional)
        let m = try modulation.map { try ($0 + weight(name + ".shift_table").asType($0.dtype)).split(parts: 6, axis: -1) }
        var h = try norm(input, affine: m == nil ? name + ".norm1" : nil)
        if let m { h = h * (1 + m[1]) + m[0] }
        h = try attention(h, name: name + ".attn", angles: rotation)
        let attended = input + (m.map { h * $0[2] } ?? h)
        h = try norm(attended, affine: m == nil ? name + ".norm2" : nil)
        if let m { h = h * (1 + m[4]) + m[3] }
        h = try linear(gelu(linear(h, name + ".mlp.mlp.0")), name + ".mlp.mlp.2")
        let result = attended + (m.map { h * $0[5] } ?? h)
        try MLXErrorGuard.evaluate(result)
        return result
    }

    func velocity(_ state: State, time: Float, image: MLXArray, vae: MLXArray) throws -> State {
        guard state.latent.shape == [1, 8192, 16], state.camera.shape == [1, 1, 5],
              image.ndim == 3, image.dim(0) == 1, image.dim(2) == 1280,
              (1...4101).contains(image.dim(1)), vae.shape == [1, image.dim(1), 128] else {
            throw TripoSplatDecoder.InvalidInput(message: "Unexpected TripoSplat flow conditioning or latent dimensions")
        }
        let timeAngles = MLXArray((0..<128).map { exp(-log(Float(10000)) * Float($0) / 128) }) * time
        let timeInput = concatenated([cos(timeAngles), sin(timeAngles)]).reshaped(1, 256)
        let t = try linear(silu(linear(timeInput, "t_embedder.mlp.0")), "t_embedder.mlp.2")
        let m = try linear(silu(t), "adaLN_modulation.1")
        var latent = try linear(state.latent.asType(.float16), "input_layer") + positions
        var context = try linear(image.asType(.float16), "cond_embedder") + linear(vae.asType(.float16), "cond_embedder2")
        for i in 0..<2 {
            latent = try block(latent, name: "noise_refiner." + String(i), positional: "noise_repo_layers." + String(i), modulation: m)
            context = try block(context, name: "context_refiner." + String(i), positional: "context_repo_layers." + String(i), modulation: nil)
        }
        let camera = try linear(gelu(linear(state.camera.asType(.float16), "cam_refiner.mlp.0")), "cam_refiner.mlp.2")
        var h = concatenated([latent, context, camera], axis: 1)
        for i in 0..<24 {
            h = try block(h, name: "blocks." + String(i), positional: "repo_layers." + String(i), modulation: m)
        }
        let (shift, scale) = try (weight("shift_table") + t.expandedDimensions(axis: 1)).split(axis: 1)
        func output(_ seq: MLXArray, name: String) throws -> MLXArray {
            try linear(norm(seq).asType(.float16) * (1 + scale) + shift, name)
        }
        return try State(latent: output(h[0..., 0..<8192, 0...], name: "out_layer"),
                         camera: output(h[0..., (h.dim(1) - 1)..., 0...], name: "cam_out_layer"))
    }

    /// Reference Euler classifier-free sampler with the tested 20-step, shift-3 schedule.
    func sample(image: MLXArray, vae: MLXArray, seed: UInt64, steps: Int = 20,
                progress: (Int, Int) -> Void = { _, _ in }) throws -> MLXArray {
        guard (1...50).contains(steps) else {
            throw TripoSplatDecoder.InvalidInput(message: "Expected between 1 and 50 sampling steps")
        }
        let random = MLXRandom.RandomState(seed: seed)
        var state = State(latent: MLXRandom.normal([1, 8192, 16], key: random),
                          camera: MLXRandom.normal([1, 1, 5], key: random))
        let emptyImage = MLXArray.zeros(like: image), emptyVAE = MLXArray.zeros(like: vae)
        let times: [Float] = (0...steps).map { index in
            let t = 1 - Double(index) / Double(steps)
            return Float(3 * t / (1 + 2 * t))
        }
        for index in 0..<steps {
            try Task.checkCancellation()
            let time = times[index] * 1000
            let pos = try velocity(state, time: time, image: image, vae: vae)
            try MLXErrorGuard.evaluate(pos.latent, pos.camera)
            let neg = try velocity(state, time: time, image: emptyImage, vae: emptyVAE)
            let dt = times[index] - times[index + 1]
            state.latent = state.latent - (3 * pos.latent - 2 * neg.latent) * dt
            state.camera = state.camera - (3 * pos.camera - 2 * neg.camera) * dt
            try MLXErrorGuard.evaluate(state.latent, state.camera)
            progress(index + 1, steps)
        }
        return state.latent
    }
}
