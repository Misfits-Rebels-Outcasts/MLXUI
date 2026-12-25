import CoreGraphics
import Foundation
import MLX

nonisolated enum RealESRGANError: LocalizedError, Equatable {
    case notInstalled
    case unreadable
    case tooLarge(width: Int, height: Int)

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        case let .tooLarge(width, height):
            "This picture is too large to enlarge: \(width) × \(height). The limit is 12.6 million pixels, such as 4096 × 3072."
        }
    }
}

/// `SRVGGNetCompact`: 34 convolutions with a learned slope between them, then the picture itself, enlarged, added back on.
/// It always enlarges four times; a smaller factor averages that result down.
nonisolated enum RealESRGANEngine {
    static let native = 4
    static let maxPixels = 4_096 * 3_072
    /// Pictures run in squares of `core`. Each output pixel sees 34 pixels around it, so with a wider `margin` the squares come out as
    /// the whole picture would, and there are no seams to blend.
    static let core = 256
    static let margin = 36

    @concurrent
    static func enlarge(_ image: CGImage, scale: Int, modelDirectory: URL,
                        progress: @Sendable (Double) -> Void = { _ in }) async throws -> CGImage {
        let width = image.width, height = image.height
        guard width * height <= maxPixels else { throw RealESRGANError.tooLarge(width: width, height: height) }
        let file = modelDirectory.appendingPathComponent(RealESRGANCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw RealESRGANError.notInstalled }
        let weights = try loadArrays(url: file)
        defer {
            // The GPU lets go of its last buffers a moment after the answer is read; cleared before that, they would stay.
            Stream.gpu.synchronize()
            Memory.clearCache()
        }

        // 1, 2 and 4 divide 4, so each square is averaged down as it is made. 3 is made at 4 and resized at the end.
        let made = native.isMultiple(of: scale) ? scale : native
        let source = try pixels(image, width: width, height: height)
        let isClear = hasAlpha(image) && stride(from: 3, to: source.count, by: 4).contains { source[$0] < 255 }
        // See-through pictures: the edges come from the system's own enlargement, the colours from the model.
        var output = isClear ? Data(try pixels(image, width: width * made, height: height * made))
            : Data(repeating: 255, count: width * height * made * made * 4)

        let across = (width + core - 1) / core, down = (height + core - 1) / core
        for tile in 0 ..< across * down {
            try Task.checkCancellation()
            let x = tile % across * core, y = tile / across * core
            let w = min(core, width - x), h = min(core, height - y)
            let left = max(0, x - margin), top = max(0, y - margin)
            let right = min(width, x + w + margin), bottom = min(height, y + h + margin)
            var bytes = [UInt8]()
            bytes.reserveCapacity((right - left) * (bottom - top) * 4)
            for row in top ..< bottom { bytes += source[(row * width + left) * 4 ..< (row * width + right) * 4] }
            let input = MLXArray(bytes, [1, bottom - top, right - left, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 255
            let large = network(input, weights)[((y - top) * native) ..< ((y - top + h) * native), ((x - left) * native) ..< ((x - left + w) * native)]
            let colours = (reduce(large, by: native / made) * 255).round().asType(.uint8)
            // Where this square goes in the output, four bytes a pixel.
            let rowBytes = w * made * 4
            let rows = (0 ..< h * made).map { ((y * made + $0) * width * made + x * made) * 4 }
            var solid = MLXArray.full([h * made, w * made, 1], values: MLXArray(UInt8(255)))
            if isClear { solid = MLXArray(Array(rows.map { output[$0 ..< $0 + rowBytes] }.joined()), [h * made, w * made, 4])[0..., 0..., 3 ..< 4] }
            let result = try MLXErrorGuard.read(concatenated([minimum(colours, solid), solid], axis: -1).reshaped(-1), as: UInt8.self)
            result.withUnsafeBytes { from in
                output.withUnsafeMutableBytes { to in
                    for (row, start) in rows.enumerated() {
                        to[start ..< start + rowBytes].copyBytes(from: from[row * rowBytes ..< (row + 1) * rowBytes])
                    }
                }
            }
            // Squares at the edges have other sizes, so what they leave behind would pile up instead of being used again.
            Stream.gpu.synchronize()
            Memory.clearCache()
            progress(Double(tile + 1) / Double(across * down))
        }
        let picture = try picture(output, width: width * made, height: height * made, clear: isClear)
        guard made != scale else { return picture }
        return try self.picture(Data(pixels(picture, width: width * scale, height: height * scale)), width: width * scale, height: height * scale, clear: isClear)
    }

    /// `[1, h, w, 3]` from 0 to 1 in, `[4h, 4w, 3]` out, not yet limited to 0 to 1.
    static func network(_ picture: MLXArray, _ weights: [String: MLXArray]) -> MLXArray {
        var x = picture
        for layer in 0 ... 66 {
            guard let weight = weights["body.\(layer).weight"] else { continue }
            if layer.isMultiple(of: 2) {
                x = conv2d(x, weight, padding: 1)
                if let bias = weights["body.\(layer).bias"] { x = x + bias }
            } else {
                x = maximum(x, 0) + weight * minimum(x, 0)
            }
        }
        let h = picture.dim(1), w = picture.dim(2)
        let detail = x.reshaped(h, w, 3, native, native).transposed(0, 3, 1, 4, 2).reshaped(h * native, w * native, 3)
        return detail + repeated(repeated(picture[0], count: native, axis: 0), count: native, axis: 1)
    }

    private static func reduce(_ picture: MLXArray, by factor: Int) -> MLXArray {
        let limited = clip(picture, min: 0, max: 1)
        guard factor > 1 else { return limited }
        return limited.reshaped(limited.dim(0) / factor, factor, limited.dim(1) / factor, factor, 3).mean(axes: [1, 3])
    }

    private static func hasAlpha(_ image: CGImage) -> Bool {
        ![.none, .noneSkipFirst, .noneSkipLast].contains(image.alphaInfo)
    }

    /// Four bytes a pixel, sRGB, colours already multiplied by how solid the pixel is. `background`, from black 0 to white 1, goes behind
    /// see-through parts.
    static func pixels(_ image: CGImage, width: Int, height: Int, over background: CGFloat? = nil) throws -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            if let background {
                context.setFillColor(CGColor(srgbRed: background, green: background, blue: background, alpha: 1))
                context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw RealESRGANError.unreadable }
        return bytes
    }

    static func picture(_ bytes: Data, width: Int, height: Int, clear: Bool) throws -> CGImage {
        let alpha: CGImageAlphaInfo = clear ? .premultipliedLast : .noneSkipLast
        guard let provider = CGDataProvider(data: bytes as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider, decode: nil,
                                  shouldInterpolate: true, intent: .defaultIntent) else { throw RealESRGANError.unreadable }
        return image
    }
}
