import Foundation
import MLX
import MLXNN

/// BiRefNet's two-scale Swin-L backbone and deformable decoder. All image tensors are NHWC.
nonisolated struct TripoSplatMatte {
    private let weights: [String: MLXArray]

    init(directory: URL) throws {
        try self.init(weights: MLX.loadArrays(url: directory.appendingPathComponent("birefnet.safetensors")))
    }

    init(weights: [String: MLXArray]) { self.weights = weights }

    private func parameter(_ key: String) throws -> MLXArray {
        guard let value = weights[key] else { throw TripoSplatDecoder.InvalidInput(message: "Missing BiRefNet tensor " + key) }
        return value
    }

    private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let h = try matmul(x, parameter(name + ".weight").T)
        return weights[name + ".bias"].map { h + $0 } ?? h
    }

    private func conv(_ x: MLXArray, _ name: String, stride: Int = 1) throws -> MLXArray {
        let kernel = try parameter(name + ".weight").transposed(0, 2, 3, 1)
        let h = conv2d(x, kernel, stride: .init(stride), padding: .init(stride == 1 ? kernel.dim(1) / 2 : 0))
        return weights[name + ".bias"].map { h + $0 } ?? h
    }

    private func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        try MLXFast.layerNorm(x, weight: parameter(name + ".weight"), bias: parameter(name + ".bias"), eps: 1e-5)
    }

    private func batchNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let mean = try parameter(name + ".running_mean").asType(.float32)
        let factor = try rsqrt(parameter(name + ".running_var").asType(.float32) + 1e-5) * parameter(name + ".weight")
        return try ((x.asType(.float32) - mean) * factor + parameter(name + ".bias")).asType(x.dtype)
    }

    private func partition(_ x: MLXArray) -> MLXArray {
        x.reshaped(1, x.dim(1) / 12, 12, x.dim(2) / 12, 12, x.dim(3)).transposed(0, 1, 3, 2, 4, 5)
            .reshaped(-1, 144, x.dim(3))
    }

    private func shiftedMask(height: Int, width: Int) -> MLXArray {
        func region(_ v: Int, _ size: Int) -> Int32 { v < size - 12 ? 0 : (v < size - 6 ? 1 : 2) }
        var cells: [Int32] = []
        for y in 0..<height {
            for x in 0..<width { cells.append(3 * region(y, height) + region(x, width)) }
        }
        let labels = partition(MLXArray(cells).reshaped(1, height, width, 1)).squeezed(axis: -1)
        let different = labels.expandedDimensions(axis: 1) .!= labels.expandedDimensions(axis: 2)
        return (different.asType(.float16) * -100).expandedDimensions(axis: 1)
    }

    private func swin(_ x: MLXArray, name: String, mask: MLXArray?) throws -> MLXArray {
        let h = x.dim(1), w = x.dim(2), c = x.dim(3), heads = c / 32
        let hp = (h + 11) / 12 * 12, wp = (w + 11) / 12 * 12
        var padded = try MLX.padded(norm(x, name + ".norm1"), widths: [0, [0, hp - h], [0, wp - w], 0])
        if mask != nil { padded = roll(roll(padded, shift: -6, axis: 1), shift: -6, axis: 2) }
        let windows = partition(padded)
        let qkv = try linear(windows, name + ".attn.qkv").split(parts: 3, axis: -1)
        func head(_ v: MLXArray) -> MLXArray { v.reshaped(-1, 144, heads, 32).transposed(0, 2, 1, 3) }
        let table = try parameter(name + ".attn.relative_position_bias_table")
        let indices = try parameter(name + ".attn.relative_position_index").asType(.int32)
        let bias = table.take(indices, axis: 0).transposed(2, 0, 1)
        var scores = matmul(head(qkv[0]) * (1 / sqrt(Float(32))), head(qkv[1]).transposed(0, 1, 3, 2)) + bias
        if let mask { scores = scores + mask }
        let attended = matmul(softmax(scores, axis: -1), head(qkv[2])).transposed(0, 2, 1, 3).reshaped(windows.shape)
        var grid = try linear(attended, name + ".attn.proj").reshaped(1, hp / 12, wp / 12, 12, 12, c)
            .transposed(0, 1, 3, 2, 4, 5).reshaped(1, hp, wp, c)
        if mask != nil { grid = roll(roll(grid, shift: 6, axis: 1), shift: 6, axis: 2) }
        let residual = x + grid[0..., 0..<h, 0..<w, 0...]
        let out = try residual + linear(gelu(linear(norm(residual, name + ".norm2"), name + ".mlp.fc1")), name + ".mlp.fc2")
        try MLXErrorGuard.evaluate(out)
        return out
    }

    private func backbone(_ image: MLXArray) throws -> [MLXArray] {
        var x = try norm(conv(image, "bb.patch_embed.proj", stride: 4), "bb.patch_embed.norm")
        var stages: [MLXArray] = []
        for (stage, depth) in [2, 2, 18, 2].enumerated() {
            let name = "bb.layers." + String(stage)
            let mask = shiftedMask(height: (x.dim(1) + 11) / 12 * 12, width: (x.dim(2) + 11) / 12 * 12)
            for i in 0..<depth {
                try Task.checkCancellation()
                x = try swin(x, name: name + ".blocks." + String(i), mask: i.isMultiple(of: 2) ? nil : mask)
            }
            stages.append(try norm(x, "bb.norm" + String(stage)))
            if stage < 3 {
                let merged = x.reshaped(1, x.dim(1) / 2, 2, x.dim(2) / 2, 2, x.dim(3))
                    .transposed(0, 1, 3, 4, 2, 5).reshaped(1, x.dim(1) / 2, x.dim(2) / 2, 4 * x.dim(3))
                x = try linear(norm(merged, name + ".downsample.norm"), name + ".downsample.reduction")
            }
        }
        return stages
    }

    /// Bilinear interpolation with the align_corners convention used by BiRefNet.
    private func resize(_ x: MLXArray, _ height: Int, _ width: Int) -> MLXArray {
        var result = x
        for (axis, size) in [(1, height), (2, width)] where result.dim(axis) != size {
            let last = result.dim(axis) - 1
            let coords = MLXArray(0..<size).asType(.float32) * Float(last) / Float(max(1, size - 1))
            let low = floor(coords).asType(.int32)
            var shape = [1, 1, 1, 1]
            shape[axis] = size
            let fraction = (coords - low.asType(.float32)).reshaped(shape)
            let lo = result.take(low, axis: axis), hi = result.take(minimum(low + 1, last), axis: axis)
            result = (lo * (1 - fraction) + hi * fraction).asType(x.dtype)
        }
        return result
    }

    /// Sample each learned kernel tap bilinearly. Out-of-image samples contribute zero.
    private func deform(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let prefix = name + ".atrous_conv"
        let offsets = try conv(x, prefix + ".offset_conv").asType(.float32)
        let masks = try 2 * sigmoid(conv(x, prefix + ".modulator_conv"))
        let kernel = try parameter(prefix + ".regular_conv.weight")
        let h = x.dim(1), w = x.dim(2), c = x.dim(3), size = kernel.dim(2)
        let rows = MLXArray(0..<h).asType(.float32).reshaped(1, h, 1)
        let cols = MLXArray(0..<w).asType(.float32).reshaped(1, 1, w)
        let flat = x.reshaped(h * w, c)
        func gather(_ y: MLXArray, _ col: MLXArray) -> MLXArray {
            let valid = (y .>= 0) .&& (y .< h) .&& (col .>= 0) .&& (col .< w)
            let index = clip(y, min: 0, max: h - 1) * w + clip(col, min: 0, max: w - 1)
            return flat.take(index.asType(.int32), axis: 0) * valid.expandedDimensions(axis: -1)
        }
        var sum = MLXArray.zeros([1, h, w, kernel.dim(0)], dtype: .float32)
        for ky in 0..<size {
            try Task.checkCancellation()
            for kx in 0..<size {
                let tap = ky * size + kx
                let y = rows + Float(ky - size / 2) + offsets[0..., 0..., 0..., 2 * tap]
                let col = cols + Float(kx - size / 2) + offsets[0..., 0..., 0..., 2 * tap + 1]
                let y0 = floor(y), x0 = floor(col)
                let dy = (y - y0).expandedDimensions(axis: -1), dx = (col - x0).expandedDimensions(axis: -1)
                let upper = gather(y0, x0) * (1 - dx) + gather(y0, x0 + 1) * dx
                let lower = gather(y0 + 1, x0) * (1 - dx) + gather(y0 + 1, x0 + 1) * dx
                let mask = masks[0..., 0..., 0..., tap..<(tap + 1)]
                let sampled = ((upper * (1 - dy) + lower * dy) * mask).asType(x.dtype)
                let projection = matmul(sampled, kernel[0..., 0..., ky, kx].T)
                sum = sum + projection.asType(.float32)
                try MLXErrorGuard.evaluate(sum)
            }
        }
        return try relu(batchNorm(sum.asType(x.dtype), name + ".bn"))
    }

    private func decoderBlock(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let h = try relu(batchNorm(conv(x, name + ".conv_in"), name + ".bn_in"))
        let att = name + ".dec_att"
        var branches = [try deform(h, att + ".aspp1")]
        for i in 0..<3 { branches.append(try deform(h, att + ".aspp_deforms." + String(i))) }
        let pooled = try conv(h.mean(axes: [1, 2], keepDims: true), att + ".global_avg_pool.1")
        let global = try relu(batchNorm(pooled, att + ".global_avg_pool.2"))
        branches.append(broadcast(global, to: [1, h.dim(1), h.dim(2), global.dim(3)]))
        let mixed = try relu(batchNorm(conv(concatenated(branches, axis: -1), att + ".conv1"), att + ".bn1"))
        return try batchNorm(conv(mixed, name + ".conv_out"), name + ".bn_out")
    }

    func alpha(rgb: MLXArray) throws -> MLXArray {
        guard rgb.ndim == 4, rgb.dim(0) == 1, rgb.dim(3) == 3, rgb.dim(1) > 0, rgb.dim(2) > 0 else {
            throw TripoSplatDecoder.InvalidInput(message: "BiRefNet requires a nonempty RGB image")
        }
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), std = MLXArray([Float(0.229), 0.224, 0.225])
        let image = ((resize(rgb, 1024, 1024) - mean) / std).asType(.float16)
        let full = try backbone(image)
        let half = try backbone(resize(image, 512, 512))
        let features = zip(full, half).map { concatenated([$0, resize($1, $0.dim(1), $0.dim(2))], axis: -1) }
        var h = try decoderBlock(concatenated(features.map { resize($0, 32, 32) }, axis: -1), "squeeze_module.0")
        for level in stride(from: 4, through: 0, by: -1) {
            try Task.checkCancellation()
            let grid = 1024 / h.dim(1)
            let patches = image.reshaped(1, grid, h.dim(1), grid, h.dim(2), 3).transposed(0, 2, 4, 5, 1, 3)
                .reshaped(1, h.dim(1), h.dim(2), 3 * grid * grid)
            let input = "decoder.ipt_blk" + String(level + 1)
            let detail = try conv(conv(patches, input + ".conv1"), input + ".conv_out")
            let joined = concatenated([h, detail], axis: -1)
            if level == 0 {
                let logits = try conv(joined, "decoder.conv_out1.0")
                let mask = resize(sigmoid(logits).asType(.float32), rgb.dim(1), rgb.dim(2))
                try MLXErrorGuard.evaluate(mask)
                return mask
            }
            h = try decoderBlock(joined, "decoder.decoder_block" + String(level))
            if level > 1 {
                let gate = "decoder.gdt_convs_" + String(level)
                let hidden = try relu(batchNorm(conv(h, gate + ".0"), gate + ".1"))
                h = try h * sigmoid(conv(hidden, "decoder.gdt_convs_attn_" + String(level) + ".0"))
                let skip = features[level - 2]
                h = try resize(h, skip.dim(1), skip.dim(2)) + conv(skip, "decoder.lateral_block" + String(level) + ".conv")
            } else {
                h = resize(h, 1024, 1024)
            }
            try MLXErrorGuard.evaluate(h)
        }
        throw TripoSplatDecoder.InvalidInput(message: "BiRefNet produced no matte")
    }
}
