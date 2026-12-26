import Foundation
import MLX

/// UVDoc's network: from a small picture of a page to a coarse net of points that says where each part of the flat page is in the picture.
nonisolated struct UVDocNetwork {
    struct Missing: Error { let name: String }

    static let height = 712
    static let width = 488
    /// For each size the picture is worked on at, how far apart the points are that each block looks at.
    static let stages = [[1, 3, 3], [1, 3, 3, 3], [1, 3, 3, 3, 3, 3]]
    static let bridges = [[1], [2], [5], [8, 3, 2], [12, 7, 4], [18, 12, 6]]

    let weights: [String: MLXArray]

    private func w(_ name: String) throws -> MLXArray {
        guard let array = weights[name] else { throw Missing(name: name) }
        return array
    }

    /// `[1, 712, 488, 3]`, blue first, from 0 to 1, to `[1, 45, 31, 2]`: across and down in the picture, from -1 to 1.
    func callAsFunction(_ picture: MLXArray) throws -> MLXArray {
        var x = picture
        for index in 0 ..< 2 { x = relu(try layer(x, "backbone.resnet.resnet_head.\(index)", stride: 2, padding: 2)) }
        for (stage, blocks) in Self.stages.enumerated() {
            for (index, reach) in blocks.enumerated() {
                let name = "backbone.resnet.resnet_down.\(stage).layers.\(index)", shrinks = stage > 0 && index == 0
                let rest = shrinks ? try layer(x, name + ".conv_down", stride: 2, padding: 2) : x
                let near = relu(try layer(x, name + ".conv_start", stride: shrinks ? 2 : 1, padding: reach * 2, reach: reach))
                x = relu(try layer(near, name + ".conv_final", padding: reach * 2, reach: reach) + rest)
            }
        }
        let seen = try Self.bridges.enumerated().map { index, blocks in
            try blocks.enumerated().reduce(x) {
                relu(try layer($0, "backbone.bridge.bridge.\(index).blocks.\($1.offset)", padding: $1.element, reach: $1.element))
            }
        }
        x = relu(try layer(concatenated(seen, axis: -1), "head.bridge_connector"))
        x = try layer(Self.mirrored(x, by: 2), "head.out_point_positions2D.conv_down")
        x = maximum(x, 0) + (try w("head.out_point_positions2D.conv_down.activation.weight")) * minimum(x, 0)
        return conv2d(Self.mirrored(x, by: 2), try w("head.out_point_positions2D.conv_up.weight")) + (try w("head.out_point_positions2D.conv_up.bias"))
    }

    private func layer(_ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0, reach: Int = 1) throws -> MLXArray {
        var y = conv2d(x, try w(name + ".convolution.weight"), stride: .init(stride), padding: .init(padding), dilation: .init(reach))
        if let bias = weights[name + ".convolution.bias"] { y = y + bias }
        let mean = try w(name + ".normalization.running_mean"), spread = try w(name + ".normalization.running_var")
        return (y - mean) / sqrt(spread + 1e-5) * (try w(name + ".normalization.weight")) + (try w(name + ".normalization.bias"))
    }

    /// The picture goes on past its edges as in a mirror.
    static func mirrored(_ x: MLXArray, by count: Int) -> MLXArray {
        func places(_ length: Int) -> MLXArray {
            MLXArray((-count ..< length + count).map { Int32($0 < 0 ? -$0 : $0 >= length ? 2 * (length - 1) - $0 : $0) })
        }
        return take(take(x, places(x.dim(1)), axis: 1), places(x.dim(2)), axis: 2)
    }

    private func relu(_ x: MLXArray) -> MLXArray { maximum(x, 0) }
}
