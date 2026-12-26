import Foundation
import MLX

/// NAFNet's network (megvii-research/NAFNet, MIT), after xocialize/mlx-nafnet-swift (MIT). The picture is halved four times, then
/// built back up, and what comes out is added to the picture that went in.
nonisolated struct NAFNetNetwork {
    struct Missing: Error { let name: String }

    static let reading = [2, 2, 4, 8]
    static let middle = 12
    static let building = [2, 2, 2, 2]
    /// Both sides of a picture must be multiples of this.
    static let multiple = 16

    let weights: [String: MLXArray]

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, h, w, 3]` from 0 to 1 in, the same shape out, not yet limited to 0 to 1.
    func callAsFunction(_ picture: MLXArray) throws -> MLXArray {
        var x = try conv(picture, "intro", padding: 1), seen: [MLXArray] = []
        for (level, count) in Self.reading.enumerated() {
            for index in 0 ..< count { x = try block(x, "encoders.\(level).\(index)") }
            seen.append(x)
            x = try conv(x, "downs.\(level)", stride: 2)
        }
        for index in 0 ..< Self.middle { x = try block(x, "middle_blks.\(index)") }
        for (level, count) in Self.building.enumerated() {
            x = Self.shuffled(try conv(x, "ups.\(level)")) + seen[seen.count - 1 - level]
            for index in 0 ..< count { x = try block(x, "decoders.\(level).\(index)") }
        }
        return try conv(x, "ending", padding: 1) + picture
    }

    private func block(_ x: MLXArray, _ name: String) throws -> MLXArray {
        var y = try conv(try layerNorm(x, name + ".norm1"), name + ".conv1")
        y = gate(try conv(y, name + ".conv2", padding: 1, groups: y.dim(-1)))
        y = y * (try conv(y.mean(axes: [1, 2], keepDims: true), name + ".sca"))
        let half = x + (try conv(y, name + ".conv3")) * (try w(name + ".beta"))
        let z = gate(try conv(try layerNorm(half, name + ".norm2"), name + ".conv4"))
        return half + (try conv(z, name + ".conv5")) * (try w(name + ".gamma"))
    }

    /// One half of the channels times the other.
    private func gate(_ x: MLXArray) -> MLXArray {
        let halves = split(x, parts: 2, axis: -1)
        return halves[0] * halves[1]
    }

    /// Four channels become two by two pixels.
    static func shuffled(_ x: MLXArray) -> MLXArray {
        let h = x.dim(1), width = x.dim(2), channels = x.dim(3) / 4
        return x.reshaped(1, h, width, channels, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(1, h * 2, width * 2, channels)
    }

    private func conv(_ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0, groups: Int = 1) throws -> MLXArray {
        let y = conv2d(x, try w(name + ".weight"), stride: .init(stride), padding: .init(padding), groups: groups)
        return weights[name + ".bias"].map { y + $0 } ?? y
    }

    private func layerNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        MLXFast.layerNorm(x, weight: try w(name + ".weight"), bias: try w(name + ".bias"), eps: 1e-6)
    }
}
