// Copyright 2026 the HuggingFace Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Implements the still-image path from mlx-vlm 0.8.2's Inkling 2 model.
import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXNN
import MLXLMCommon

nonisolated struct InklingVision {
    struct Features {
        let start: Int
        let values: MLXArray
    }

    static let patch = 40
    static let maxEdge = 640
    private static let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

    let weights: InklingWeights
    private let root = "vision_tower."

    static func patches(_ image: UserInput.Image, start: Int) throws -> LMInput.ProcessedImage {
        let source: CIImage
        if case .url(let url) = image.source {
            guard let oriented = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else {
                throw InklingError.invalidImage
            }
            source = oriented
        } else {
            source = try image.asCIImage()
        }
        let extent = source.extent.integral
        guard extent.width.isFinite, extent.height.isFinite, extent.width > 0, extent.height > 0 else {
            throw InklingError.invalidImage
        }
        let scale = min(1, CGFloat(maxEdge) / max(extent.width, extent.height))
        let width = max(1, Int((extent.width * scale).rounded(.down)))
        let height = max(1, Int((extent.height * scale).rounded(.down)))
        let ci = source.transformed(by: .init(translationX: -extent.minX, y: -extent.minY))
            .transformed(by: .init(scaleX: scale, y: scale))
        let ciContext = CIContext()
        guard let bitmap = ciContext.createCGImage(ci, from: CGRect(x: 0, y: 0, width: width, height: height)) else {
            throw InklingError.invalidImage
        }
        let rows = (height + patch - 1) / patch
        let cols = (width + patch - 1) / patch
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let rendered = bytes.withUnsafeMutableBytes { storage -> Bool in
            guard let context = CGContext(
                data: storage.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4, space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            context.draw(bitmap, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard rendered else { throw InklingError.invalidImage }

        var pixels = [Float](repeating: -1 - 2 / 255, count: rows * cols * patch * patch * 3)
        for y in 0..<height {
            for x in 0..<width {
                let tile = (y / patch) * cols + x / patch
                let offset = (tile * patch * patch + (y % patch) * patch + x % patch) * 3
                let rgba = (y * width + x) * 4
                let background: Float = (y / 8 + x / 8).isMultiple(of: 2) ? 204 : 153
                let transparent = 1 - Float(bytes[rgba + 3]) / 255
                for channel in 0..<3 {
                    let value = (Float(bytes[rgba + channel]) + background * transparent).rounded()
                    pixels[offset + channel] = value * (2 / 255) - 1
                }
            }
        }
        return .init(pixels: MLXArray(pixels, [rows * cols, patch, patch, 3]),
                     frames: [THW(start, rows, cols)])
    }

    func encode(_ image: LMInput.ProcessedImage) throws -> Features {
        guard let grid = image.frames?.first else { throw InklingError.invalidImage }
        let rows = grid.h
        let cols = grid.w
        let count = rows * cols
        let emb = root + "embeddings."
        let pixels = image.pixels.asType(weights[root + "pre_layernorm.weight"].dtype)
        let patches = pixels.reshaped(count, 2, 20, 2, 20, 3)
            .transposed(0, 1, 3, 2, 4, 5).reshaped(count * 4, 1200)
        var x = weights.linear(patches, emb + "patch_embedding")
        let (xx, yy) = positions(rows: rows, cols: cols)
        let left = clip(xx.asType(.float32) * (16 / Float(cols)) + (8 / Float(cols) - 0.5), min: 0, max: 31)
        let top = clip(yy.asType(.float32) * (16 / Float(rows)) + (8 / Float(rows) - 0.5), min: 0, max: 31)
        let table = weights[emb + "position_embedding"].asType(.float32)
        let x0 = floor(left).asType(.int32)
        let y0 = floor(top).asType(.int32)
        let x1 = minimum(x0 + 1, 31)
        let y1 = minimum(y0 + 1, 31)
        let dx = (left - x0.asType(.float32)).expandedDimensions(axis: -1)
        let dy = (top - y0.asType(.float32)).expandedDimensions(axis: -1)
        let topRow = table[y0 * 32 + x0] * (1 - dx) + table[y0 * 32 + x1] * dx
        let bottomRow = table[y1 * 32 + x0] * (1 - dx) + table[y1 * 32 + x1] * dx
        x = x + (topRow * (1 - dy) + bottomRow * dy).asType(x.dtype)
        let cls = weights[emb + "class_embedding"] + weights[emb + "cls_position_embedding"]
        x = norm(concatenated([cls.asType(x.dtype).reshaped(1, 1024), x], axis: 0),
                 root + "pre_layernorm")
        let coords = stacked([xx + 1, yy + 1], axis: -1)
        let allCoords = concatenated([MLXArray.zeros([1, 2], dtype: .int32), coords], axis: 0)
        let inv = MLXArray((0..<16).map { pow(Float(10000), -Float($0) / 16) })
        let angles = (allCoords.asType(.float32).expandedDimensions(axis: -1) * inv).reshaped(-1, 32)
        let frequencies = repeated(angles, count: 2, axis: -1)
        let cosines = cos(frequencies).reshaped(1, -1, 1, 64)
        let sines = sin(frequencies).reshaped(1, -1, 1, 64)
        for layer in 0..<23 {
            let path = root + "layers.\(layer)."
            let input = norm(x, path + "layernorm_before")
            x = x + weights[path + "lambda_1"] * attention(input, path: path + "self_attn.",
                                                            cosines: cosines, sines: sines)
            let mlp = gelu(weights.linear(norm(x, path + "layernorm_after"), path + "mlp.fc1"))
            x = x + weights[path + "lambda_2"] * weights.linear(mlp, path + "mlp.fc2")
        }
        let merged = x[1..., 0...].reshaped(count, 4096)
        let features = weights.linear(gelu(weights.linear(merged, root + "proj_in")), root + "proj_out")
        eval(features)
        return Features(start: grid.t, values: features)
    }

    private func positions(rows: Int, cols: Int) -> (MLXArray, MLXArray) {
        var xs: [Int32] = []
        var ys: [Int32] = []
        for row in 0..<rows {
            for col in 0..<cols {
                for dy in 0..<2 {
                    for dx in 0..<2 {
                        xs.append(Int32(col * 2 + dx))
                        ys.append(Int32(row * 2 + dy))
                    }
                }
            }
        }
        return (MLXArray(xs), MLXArray(ys))
    }

    private func norm(_ x: MLXArray, _ path: String) -> MLXArray {
        MLXFast.layerNorm(x, weight: weights[path + ".weight"], bias: weights[path + ".bias"], eps: 1e-5)
    }

    private func attention(
        _ x: MLXArray, path: String, cosines: MLXArray, sines: MLXArray
    ) -> MLXArray {
        let qkv = ["q", "k", "v"].map {
            weights.linear(x, path + $0 + "_proj").reshaped(1, x.dim(0), 16, 64)
        }
        func rotate(_ array: MLXArray) -> MLXArray {
            let value = array.asType(.float32)
            let pairs = value.reshaped(1, x.dim(0), 16, 32, 2)
            let rotated = stacked([-pairs[.ellipsis, 1], pairs[.ellipsis, 0]], axis: -1)
                .reshaped(value.shape)
            return (value * cosines + rotated * sines).asType(array.dtype).transposed(0, 2, 1, 3)
        }
        let out = MLXFast.scaledDotProductAttention(
            queries: rotate(qkv[0]), keys: rotate(qkv[1]), values: qkv[2].transposed(0, 2, 1, 3),
            scale: 0.125, mask: .none)
        return weights.linear(out.transposed(0, 2, 1, 3).reshaped(x.shape), path + "out_proj")
    }
}
