import Foundation
import MLX

/// SCUNet's network (cszn/SCUNet, Apache-2.0). The picture is halved three times and built back up. In every block one half of the
/// channels goes through convolutions and the other through attention inside windows of 8 x 8.
nonisolated struct SCUNetNetwork {
    struct Missing: Error { let name: String }

    static let blocks = 4
    static let window = 8
    static let headSize = 32
    /// Both sides of a picture must be multiples of this.
    static let multiple = 64

    let weights: [String: MLXArray]
    private let steps: MLXArray

    init(weights: [String: MLXArray]) {
        self.weights = weights
        steps = Self.steps()
    }

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, h, w, 3]` from 0 to 1 in, the same shape out, not yet limited to 0 to 1.
    func callAsFunction(_ picture: MLXArray) throws -> MLXArray {
        let first = try conv(picture, "m_head.0", padding: 1)
        // One for each size the picture is worked on at.
        let walls = (0 ... 3).map { Self.wall(height: picture.dim(1) >> $0, width: picture.dim(2) >> $0) }
        func passes(_ x: MLXArray, _ name: String, from start: Int = 0, size: Int) throws -> MLXArray {
            try (0 ..< Self.blocks).reduce(x) { try block($0, "\(name).\(start + $1)", wall: $1 % 2 == 1 ? walls[size] : nil) }
        }
        var x = first, seen: [MLXArray] = []
        for level in 1 ... 3 {
            x = try passes(x, "m_down\(level)", size: level - 1)
            x = try conv(x, "m_down\(level).\(Self.blocks)", stride: 2)
            seen.append(x)
        }
        x = try passes(x, "m_body", size: 3)
        for level in (1 ... 3).reversed() {
            x = convTransposed2d(x + seen[level - 1], try w("m_up\(level).0.weight"), stride: 2)
            x = try passes(x, "m_up\(level)", from: 1, size: level - 1)
        }
        return try conv(x + first, "m_tail.0", padding: 1)
    }

    private func block(_ x: MLXArray, _ name: String, wall: MLXArray?) throws -> MLXArray {
        let halves = split(try conv(x, name + ".conv1_1"), parts: 2, axis: -1)
        let near = halves[0] + (try conv(relu(try conv(halves[0], name + ".conv_block.0", padding: 1)), name + ".conv_block.2", padding: 1))
        let inner = name + ".trans_block"
        var far = halves[1]
        far = far + (try attention(try layerNorm(far, inner + ".ln1"), inner + ".msa", wall: wall))
        let wide = try linear(try layerNorm(far, inner + ".ln2"), inner + ".mlp.0")
        far = far + (try linear(gelu(wide), inner + ".mlp.2"))
        return x + (try conv(concatenated([near, far], axis: -1), name + ".conv1_2"))
    }

    /// Every point looks at the 64 points of its own window. With a `wall`, in every second block, the windows sit half a window further on.
    private func attention(_ x: MLXArray, _ name: String, wall: MLXArray?) throws -> MLXArray {
        let h = x.dim(1), width = x.dim(2), channels = x.dim(3), size = Self.window, half = size / 2, heads = channels / Self.headSize
        let moved = wall != nil ? roll(roll(x, shift: -half, axis: 1), shift: -half, axis: 2) : x
        let windows = moved.reshaped(h / size, size, width / size, size, channels).transposed(0, 2, 1, 3, 4).reshaped(-1, size * size, channels)
        let parts = try linear(windows, name + ".embedding_layer").reshaped(-1, size * size, 3, heads, Self.headSize).transposed(2, 0, 3, 1, 4)
        let table = try w(name + ".relative_position_params").reshaped(heads, -1)
        var bias = take(table, steps, axis: 1).reshaped(1, heads, size * size, size * size)
        if let wall { bias = bias + wall }
        let seen = MLXFast.scaledDotProductAttention(queries: parts[0], keys: parts[1], values: parts[2],
                                                     scale: 1 / Float(Self.headSize).squareRoot(), mask: .array(bias))
        let mixed = try linear(seen.transposed(0, 2, 1, 3).reshaped(-1, size * size, channels), name + ".linear")
        let back = mixed.reshaped(h / size, width / size, size, size, channels).transposed(0, 2, 1, 3, 4).reshaped(1, h, width, channels)
        return wall != nil ? roll(roll(back, shift: half, axis: 1), shift: half, axis: 2) : back
    }

    /// Moving the picture brings its far edges together; points from different sides must not see each other.
    static func wall(height: Int, width: Int) -> MLXArray {
        let size = window, half = size / 2
        let rows = MLXArray((0 ..< height).map { Int32($0 >= height - half ? 1 : 0) }, [height, 1])
        let columns = MLXArray((0 ..< width).map { Int32($0 >= width - half ? 2 : 0) }, [1, width])
        let windows = (rows + columns).reshaped(height / size, size, width / size, size).transposed(0, 2, 1, 3).reshaped(-1, size * size)
        let isApart = notEqual(windows.expandedDimensions(axis: 2), windows.expandedDimensions(axis: 1))
        return which(isApart, MLXArray(-Float.infinity), MLXArray(Float(0))).expandedDimensions(axis: 1)
    }

    /// For each pair of a window's 64 points, the place in the 15 x 15 table that says how far apart they are.
    private static func steps() -> MLXArray {
        let count = window * window, reach = 2 * window - 1
        var places: [Int32] = []
        for one in 0 ..< count {
            for other in 0 ..< count {
                places.append(Int32((one / window - other / window + window - 1) * reach + one % window - other % window + window - 1))
            }
        }
        return MLXArray(places)
    }

    private func conv(_ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0) throws -> MLXArray {
        let y = conv2d(x, try w(name + ".weight"), stride: .init(stride), padding: .init(padding))
        return weights[name + ".bias"].map { y + $0 } ?? y
    }

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        matmul(x, try w(name + ".weight").T) + (try w(name + ".bias"))
    }

    private func layerNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        MLXFast.layerNorm(x, weight: try w(name + ".weight"), bias: try w(name + ".bias"), eps: 1e-5)
    }

    private func relu(_ x: MLXArray) -> MLXArray { maximum(x, 0) }
    private func gelu(_ x: MLXArray) -> MLXArray { x * (1 + erf(x / Float(2).squareRoot())) / 2 }
}
