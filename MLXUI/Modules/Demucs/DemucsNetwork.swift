import Foundation
import MLX

/// HTDemucs (facebookresearch/demucs, MIT): one half works on the sound's spectrum, the other on its waveform, and a transformer lets them
/// see each other. Takes exactly `length` stereo samples and gives back the vocals in them.
nonisolated struct DemucsNetwork {
    struct Missing: Error { let name: String }

    static let sampleRate = 44_100
    /// 7.8 seconds, what it was trained on.
    static let length = 343_980
    private static let window = 4_096, hop = 1_024
    private static var frames: Int { (length + hop - 1) / hop }

    private let weights: [String: MLXArray]
    private let hann: MLXArray
    /// Which sample goes where when the sound is cut into overlapping frames, mirrored at both ends.
    private let framing: MLXArray

    init(weights: [String: MLXArray]) {
        self.weights = weights.mapValues { $0.asType(.float32) }
        hann = MLXArray((0 ..< Self.window).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(Self.window))) })
        let last = Self.length - 1
        var order: [Int32] = []
        order.reserveCapacity(Self.frames * Self.window)
        for frame in 0 ..< Self.frames {
            for n in 0 ..< Self.window {
                let at = abs(frame * Self.hop - Self.hop * 3 / 2 + n)
                order.append(Int32(at > last ? 2 * last - at : at))
            }
        }
        framing = MLXArray(order, [Self.frames, Self.window])
    }

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[length, 2]` in and out.
    func callAsFunction(_ mix: MLXArray) throws -> MLXArray {
        // [frames, bins, 2] complex, without the highest bin; then real and imaginary parts side by side for each channel.
        let framed = mix.take(framing.reshaped(-1), axis: 0).reshaped(Self.frames, Self.window, 2) * hann.reshaped(1, -1, 1)
        let spectrum = (MLXFFT.rfft(framed, axis: 1) / Float(Self.window).squareRoot())[0..., 0 ..< Self.window / 2]
        var x = stacked([spectrum.realPart(), spectrum.imaginaryPart()], axis: -1).reshaped(Self.frames, -1, 4).transposed(1, 0, 2)[.newAxis]
        var wave = mix[.newAxis]
        let mean = x.mean(), spread = std(x, ddof: 1), waveMean = wave.mean(), waveSpread = std(wave, ddof: 1)
        x = (x - mean) / (spread + 1e-5)
        wave = (wave - waveMean) / (waveSpread + 1e-5)

        var saved: [MLXArray] = [], savedWave: [MLXArray] = [], lengths: [Int] = []
        for layer in 0 ..< 4 {
            lengths.append(wave.dim(1))
            wave = try encode(wave, "tencoder.\(layer)")
            x = try encode(x, "encoder.\(layer)")
            if layer == 0 { x = x + (try w("freq_emb.embedding.weight")).reshaped(1, x.dim(1), 1, -1) * 2 }
            saved.append(x)
            savedWave.append(wave)
        }

        (x, wave) = try transformer(x, wave)

        for layer in 0 ..< 4 {
            x = try decode(x + saved.removeLast(), "decoder.\(layer)", length: x.dim(1) * 4, isLast: layer == 3)
            wave = try decode(wave + savedWave.removeLast(), "tdecoder.\(layer)", length: lengths.removeLast(), isLast: layer == 3)
        }

        // Four sounds come out (drums, bass, other, vocals); only the vocals are wanted, and only they are good in this version.
        let vocals = (x[0, 0..., 0..., 12 ..< 16] * spread + mean).transposed(1, 0, 2).reshaped(Self.frames, Self.window / 2, 2, 2)
        let bins = vocals[.ellipsis, 0] + vocals[.ellipsis, 1].asImaginary()
        let pieces = MLXFFT.irfft(padded(bins, widths: [0, [0, 1], 0]), n: Self.window, axis: 1) * Float(Self.window).squareRoot() * hann.reshaped(1, -1, 1)
        // Every sample is in four frames, whose squared windows add up to 1.5.
        let quarters = pieces.reshaped(Self.frames, 4, Self.hop, 2)
        var sound = MLXArray.zeros([Self.frames + 3, Self.hop, 2])
        for quarter in 0 ..< 4 { sound = sound + padded(quarters[0..., quarter], widths: [[quarter, 3 - quarter], 0, 0]) }
        let start = Self.hop * 3 / 2
        return sound.reshaped(-1, 2)[start ..< start + Self.length] / 1.5 + (wave[0, 0..., 6 ..< 8] * waveSpread + waveMean)
    }

    // MARK: Layers. A spectrum is [1, bins, frames, channels], a waveform [1, samples, channels].

    private func encode(_ input: MLXArray, _ name: String) throws -> MLXArray {
        let isSpectrum = input.ndim == 4
        var x = input
        if !isSpectrum, !x.dim(1).isMultiple(of: 4) { x = padded(x, widths: [0, [0, 4 - x.dim(1) % 4], 0]) }
        x = isSpectrum ? conv2d(x, try w(name + ".conv.weight"), stride: [4, 1], padding: [2, 0]) : conv1d(x, try w(name + ".conv.weight"), stride: 4, padding: 2)
        x = try branches(gelu(x + (try w(name + ".conv.bias"))), name)
        return try glu(convolve(x, name + ".rewrite"))
    }

    private func decode(_ input: MLXArray, _ name: String, length: Int, isLast: Bool) throws -> MLXArray {
        let isSpectrum = input.ndim == 4
        var x = try branches(glu(convolve(input, name + ".rewrite", padding: 1)), name)
        let weight = try w(name + ".conv_tr.weight")
        x = isSpectrum ? convTransposed2d(x, weight, stride: [4, 1]) : convTransposed1d(x, weight, stride: 4)
        x = (x + (try w(name + ".conv_tr.bias")))[0..., 2 ..< 2 + length]
        return isLast ? x : gelu(x)
    }

    /// Two small side branches that look along time, the second one twice as far.
    private func branches(_ input: MLXArray, _ name: String) throws -> MLXArray {
        // Each frequency on its own.
        var x = input.ndim == 4 ? input[0] : input
        for layer in 0 ..< 2 {
            let part = "\(name).dconv.layers.\(layer)"
            var y = conv1d(x, try w(part + ".conv1.weight"), padding: 1 + layer, dilation: 1 + layer) + (try w(part + ".conv1.bias"))
            y = gelu(try wholeNorm(y, part + ".norm1"))
            y = glu(try wholeNorm(convolve(y, part + ".conv2"), part + ".norm2"))
            x = x + y * (try w(part + ".layer_scale.scale"))
        }
        return input.ndim == 4 ? x[.newAxis] : x
    }

    private func convolve(_ x: MLXArray, _ name: String, padding: Int = 0) throws -> MLXArray {
        let weight = try w(name + ".weight")
        return (weight.ndim == 4 ? conv2d(x, weight, padding: .init(padding)) : conv1d(x, weight, padding: padding)) + (try w(name + ".bias"))
    }

    // MARK: Transformer

    private func transformer(_ spectrum: MLXArray, _ wave: MLXArray) throws -> (MLXArray, MLXArray) {
        let bins = spectrum.dim(1), frames = spectrum.dim(2), name = "crosstransformer"
        // Frame by frame, low to high within each.
        var x = try project(spectrum.transposed(0, 2, 1, 3).reshaped(1, frames * bins, -1), "channel_upsampler")
        var y = try project(wave, "channel_upsampler_t")
        x = try layerNorm(x, name + ".norm_in") + Self.positions(frames: frames, bins: bins, width: x.dim(2))
        y = try layerNorm(y, name + ".norm_in_t") + Self.positions(y.dim(1), width: y.dim(2))
        for layer in 0 ..< 5 {
            let part = layer / 2
            if layer.isMultiple(of: 2) {
                x = try block(x, nil, "\(name).self_layers.\(part)")
                y = try block(y, nil, "\(name).self_layers_t.\(part)")
            } else {
                let before = x
                x = try block(x, y, "\(name).cross_layers.\(part)")
                y = try block(y, before, "\(name).cross_layers_t.\(part)")
            }
        }
        x = try project(x, "channel_downsampler").reshaped(1, frames, bins, -1).transposed(0, 2, 1, 3)
        return (x, try project(y, "channel_downsampler_t"))
    }

    /// Looks at `other`, or at itself when there is none.
    private func block(_ input: MLXArray, _ other: MLXArray?, _ name: String) throws -> MLXArray {
        let asks = try layerNorm(input, name + ".norm1")
        let answers = try other.map { try layerNorm($0, name + ".norm2") } ?? asks
        let attention = name + (other == nil ? ".self_attn" : ".cross_attn")
        func heads(_ x: MLXArray, _ part: String) throws -> MLXArray {
            try linear(x, "\(attention).\(part)_proj").reshaped(1, x.dim(1), 8, -1).transposed(0, 2, 1, 3)
        }
        let queries = try heads(asks, "query")
        let seen = MLXFast.scaledDotProductAttention(queries: queries, keys: try heads(answers, "key"), values: try heads(answers, "value"),
                                                     scale: 1 / Float(queries.dim(3)).squareRoot(), mask: .none)
        var x = input + (try linear(seen.transposed(0, 2, 1, 3).reshaped(1, input.dim(1), -1), attention + ".out_proj")) * (try w(name + ".gamma_1.scale"))
        let wide = gelu(try linear(layerNorm(x, name + (other == nil ? ".norm2" : ".norm3")), name + ".linear1"))
        x = x + (try linear(wide, name + ".linear2")) * (try w(name + ".gamma_2.scale"))
        return try wholeNorm(x, name + ".norm_out")
    }

    private func project(_ x: MLXArray, _ name: String) throws -> MLXArray { try convolve(x, name) }

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        matmul(x, (try w(name + ".weight")).T) + (try w(name + ".bias"))
    }

    private func layerNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        MLXFast.layerNorm(x, weight: try w(name + ".weight"), bias: try w(name + ".bias"), eps: 1e-5)
    }

    /// PyTorch's group norm with one group: over time and channels together.
    private func wholeNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let centred = x - x.mean(axes: [1, 2], keepDims: true)
        return centred / sqrt(centred.square().mean(axes: [1, 2], keepDims: true) + 1e-5) * (try w(name + ".weight")) + (try w(name + ".bias"))
    }

    private func gelu(_ x: MLXArray) -> MLXArray { x * (1 + erf(x / Float(2).squareRoot())) / 2 }

    private func glu(_ x: MLXArray) -> MLXArray {
        let halves = split(x, parts: 2, axis: -1)
        return halves[0] * sigmoid(halves[1])
    }

    /// `[1, count, width]`: cosines, then sines.
    static func positions(_ count: Int, width: Int) -> MLXArray {
        let half = width / 2
        var values = [Float](repeating: 0, count: count * width)
        for i in 0 ..< count {
            for k in 0 ..< half {
                let angle = Double(i) / pow(10_000, Double(k) / Double(half - 1))
                values[i * width + k] = Float(cos(angle))
                values[i * width + half + k] = Float(sin(angle))
            }
        }
        return MLXArray(values, [1, count, width])
    }

    /// `[1, frames * bins, width]`: the first half of the width says when, the second which frequency, sines and cosines taking turns.
    static func positions(frames: Int, bins: Int, width: Int) -> MLXArray {
        let half = width / 2
        let rates = stride(from: 0, to: half, by: 2).map { exp(-Double($0) * log(10_000) / Double(half)) }
        var values = [Float](repeating: 0, count: frames * bins * width)
        for frame in 0 ..< frames {
            for bin in 0 ..< bins {
                let at = (frame * bins + bin) * width
                for (k, rate) in rates.enumerated() {
                    values[at + 2 * k] = Float(sin(Double(frame) * rate))
                    values[at + 2 * k + 1] = Float(cos(Double(frame) * rate))
                    values[at + half + 2 * k] = Float(sin(Double(bin) * rate))
                    values[at + half + 2 * k + 1] = Float(cos(Double(bin) * rate))
                }
            }
        }
        return MLXArray(values, [1, frames * bins, width])
    }
}
