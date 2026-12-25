import CoreGraphics
import Foundation
import MLX

nonisolated enum BiRefNetError: LocalizedError, Equatable {
    case notInstalled
    case unreadable

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        }
    }
}

/// A picture in, how much each pixel belongs to the subject out (0 background, 1 subject), at the picture's own size.
nonisolated enum BiRefNetEngine {
    static let side = 1_024

    /// The picture with its background see-through.
    @concurrent
    static func cutOut(_ image: CGImage, modelDirectory: URL) async throws -> CGImage {
        let matte = try await matte(image, weights: modelDirectory.appendingPathComponent(BiRefNetCheckpoint.weights))
        let frame = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        guard let context = CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw BiRefNetError.unreadable }
        context.clip(to: frame, mask: matte)
        context.draw(image, in: frame)
        guard let result = context.makeImage() else { throw BiRefNetError.unreadable }
        return result
    }

    @concurrent
    static func matte(_ image: CGImage, weights: URL) async throws -> CGImage {
        guard FileManager.default.fileExists(atPath: weights.path) else { throw BiRefNetError.notInstalled }
        defer { Memory.clearCache() }
        let alpha = try TripoSplatMatte(weights: layout(try loadArrays(url: weights))).alpha(rgb: input(image))
        try Task.checkCancellation()
        return try picture(try MLXErrorGuard.read(alpha.reshaped(-1), as: Float.self), width: image.width, height: image.height)
    }

    /// The published file in the layout `TripoSplatMatte` reads: kernels with channels first, the last layer's original name, and
    /// the position table every attention block shares, which this file leaves out.
    static func layout(_ published: [String: MLXArray]) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in published {
            let name = key.replacingOccurrences(of: "decoder.conv_out1.", with: "decoder.conv_out1.0.")
            weights[name] = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value
            if key.hasSuffix(".relative_position_bias_table") {
                weights[key.replacingOccurrences(of: "_bias_table", with: "_index")] = positions
            }
        }
        return weights
    }

    /// Row and column distance between every two cells of a 12 by 12 window, as one number.
    private static var positions: MLXArray {
        let cells = (0 ..< 144).map { ($0 / 12, $0 % 12) }
        return MLXArray(cells.flatMap { a in cells.map { b in Int32((a.0 - b.0 + 11) * 23 + a.1 - b.1 + 11) } }, [144, 144])
    }

    private static func input(_ image: CGImage) throws -> MLXArray {
        var bytes = [UInt8](repeating: 0, count: side * side * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
            return true
        }
        guard drawn else { throw BiRefNetError.unreadable }
        return MLXArray(bytes, [1, side, side, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 255
    }

    private static func picture(_ values: [Float], width: Int, height: Int) throws -> CGImage {
        let bytes = Data(values.map { UInt8((min(max($0, 0), 1) * 255).rounded()) })
        guard let provider = CGDataProvider(data: bytes as CFData),
              let small = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: side,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                                  decode: nil, shouldInterpolate: true, intent: .defaultIntent),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { throw BiRefNetError.unreadable }
        context.interpolationQuality = .high
        context.draw(small, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let result = context.makeImage() else { throw BiRefNetError.unreadable }
        return result
    }
}
