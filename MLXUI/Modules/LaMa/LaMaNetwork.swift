import Foundation
import MLX

/// Big-LaMa's generator (saic-mdal/lama, Apache-2.0). Half of what each layer looks at is the whole picture's frequencies, which is how it
/// carries a wall or a pattern across a hole. Pictures are `[1, h, w, channels]`; the sides are multiples of 8.
nonisolated struct LaMaNetwork {
    struct Missing: Error { let name: String }

    let weights: [String: MLXArray]

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, h, w, 4]`: the picture from 0 to 1 with the hole blacked out, and the hole as ones. Out: `[1, h, w, 3]`, from 0 to 1.
    func callAsFunction(_ input: MLXArray, layerDone: (Double) throws -> Void = { _ in }) throws -> MLXArray {
        var (local, global) = try fourierConv(input, nil, "model.1")
        for layer in 2 ... 4 { (local, global) = try fourierConv(local, global, "model.\(layer)", stride: 2) }
        for layer in 5 ... 22 {
            guard let from = global else { throw Missing(name: "model.4.ffc.convl2g.weight") }
            let first = try fourierConv(local, from, "model.\(layer).conv1")
            let second = try fourierConv(first.local, first.global, "model.\(layer).conv2")
            local = local + second.local
            global = second.global.map { from + $0 }
            try MLXErrorGuard.evaluate([local, global].compactMap { $0 })
            try layerDone(Double(layer - 4) / 19)
        }
        var x = concatenated([local, global].compactMap { $0 }, axis: -1)
        for layer in [24, 27, 30] {
            x = convTransposed2d(x, try w("model.\(layer).weight"), stride: 2, padding: 1, outputPadding: 1) + (try w("model.\(layer).bias"))
            x = relu(try norm(x, "model.\(layer + 1)"))
        }
        return sigmoid(conv2d(mirrored(x, 3), try w("model.34.weight")) + (try w("model.34.bias")))
    }

    private func fourierConv(_ local: MLXArray, _ global: MLXArray?, _ name: String, stride: Int = 1) throws -> (local: MLXArray, global: MLXArray?) {
        let kernel = try w(name + ".ffc.convl2l.weight")
        let edge = (kernel.dim(1) - 1) / 2
        let from = mirrored(local, edge), fromGlobal = global.map { mirrored($0, edge) }
        func conv(_ x: MLXArray, _ part: String) throws -> MLXArray {
            conv2d(x, try w("\(name).ffc.\(part).weight"), stride: .init(stride))
        }
        var toLocal = try conv(from, "convl2l")
        if let fromGlobal { toLocal = toLocal + (try conv(fromGlobal, "convg2l")) }
        var toGlobal: MLXArray?
        if weights[name + ".ffc.convl2g.weight"] != nil {
            var x = try conv(from, "convl2g")
            if let global { x = x + (try spectrum(global, name + ".ffc.convg2g")) }
            toGlobal = relu(try norm(x, name + ".bn_g"))
        }
        return (relu(try norm(toLocal, name + ".bn_l")), toGlobal)
    }

    /// Mixes the picture's frequencies, so every pixel sees every other.
    private func spectrum(_ input: MLXArray, _ name: String) throws -> MLXArray {
        let x = relu(try norm(conv2d(input, try w(name + ".conv1.0.weight")), name + ".conv1.1"))
        let h = x.dim(1), width = x.dim(2), channels = x.dim(3)
        let scale = Float(h * width).squareRoot()
        let waves = MLXFFT.rfftn(x, axes: [1, 2]) / scale
        let half = waves.dim(2)
        var y = stacked([waves.realPart(), waves.imaginaryPart()], axis: -1).reshaped(1, h, half, channels * 2)
        y = relu(try norm(conv2d(y, try w(name + ".fu.conv_layer.weight")), name + ".fu.bn")).reshaped(1, h, half, channels, 2)
        let mixed = y[.ellipsis, 0] + y[.ellipsis, 1].asImaginary()
        return conv2d(x + MLXFFT.irfftn(mixed, s: [h, width], axes: [1, 2]) * scale, try w(name + ".conv2.weight"))
    }

    private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        (x - (try w(name + ".running_mean"))) / sqrt(try w(name + ".running_var") + 1e-5) * (try w(name + ".weight")) + (try w(name + ".bias"))
    }

    private func relu(_ x: MLXArray) -> MLXArray { maximum(x, 0) }

    /// `edge` more pixels on every side, mirrored without repeating the last one.
    private func mirrored(_ x: MLXArray, _ edge: Int) -> MLXArray {
        guard edge > 0 else { return x }
        func order(_ n: Int) -> MLXArray { MLXArray((-edge ..< n + edge).map { Int32(LaMaEngine.mirror($0, n)) }) }
        return x.take(order(x.dim(1)), axis: 1).take(order(x.dim(2)), axis: 2)
    }
}
