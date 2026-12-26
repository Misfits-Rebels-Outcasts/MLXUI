import CoreGraphics
import Foundation
import MLX

nonisolated enum DDColorError: LocalizedError, Equatable {
    case notInstalled
    case unreadable

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        }
    }
}

/// Guesses the colours of a photo. The model looks at a small gray copy; the photo's own light and dark stay, at its own size.
nonisolated enum DDColorEngine {
    static let side = 512
    /// Rows of the photo coloured at a time, which keeps a large photo's memory small.
    static let strip = 256

    @concurrent
    static func colorize(_ image: CGImage, modelDirectory: URL, progress: @Sendable (Double) -> Void = { _ in }) async throws -> CGImage {
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        let colours = try guess(image, modelDirectory: modelDirectory) { progress($0 * 0.8) }
        Stream.gpu.synchronize()
        Memory.clearCache()
        return try paint(image, colours) { progress(0.8 + $0 * 0.2) }
    }

    /// `[side, side, 2]`: the a and b of Lab.
    private static func guess(_ image: CGImage, modelDirectory: URL, progress: (Double) -> Void) throws -> MLXArray {
        let file = modelDirectory.appendingPathComponent(DDColorCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw DDColorError.notInstalled }
        let network = DDColorNetwork(weights: try loadArrays(url: file).mapValues { $0.asType(.float32) })
        let small = MLXArray(try RealESRGANEngine.pixels(image, width: side, height: side, over: 1), [1, side, side, 4])
        try Task.checkCancellation()
        let colours = try network(encoded(luminance(small))) { done in
            try Task.checkCancellation()
            progress(done)
        }[0]
        try MLXErrorGuard.evaluate([colours])
        return colours
    }

    /// The photo with `colours`, `[h, w, 2]` at any size, spread smoothly over it.
    static func paint(_ image: CGImage, _ colours: MLXArray, progress: (Double) -> Void = { _ in }) throws -> CGImage {
        let width = image.width, height = image.height
        var output = try RealESRGANEngine.pixels(image, width: width, height: height, over: 1)
        let columns = blend(0 ..< width, of: width, from: colours.dim(1))
        for top in stride(from: 0, to: height, by: strip) {
            try Task.checkCancellation()
            let bottom = min(height, top + strip), bytes = top * width * 4 ..< bottom * width * 4
            let light = luminance(MLXArray(Array(output[bytes]), [bottom - top, width, 4]))
            let rows = blend(top ..< bottom, of: height, from: colours.dim(0))
            let tall = colours.take(rows.low, axis: 0) * (1 - rows.share.reshaped(-1, 1, 1)) + colours.take(rows.high, axis: 0) * rows.share.reshaped(-1, 1, 1)
            let ab = tall.take(columns.low, axis: 1) * (1 - columns.share.reshaped(1, -1, 1)) + tall.take(columns.high, axis: 1) * columns.share.reshaped(1, -1, 1)
            let rgb = (encoded(linear(light, ab)) * 255).round().asType(.uint8)
            let done = try MLXErrorGuard.read(concatenated([rgb, MLXArray.full([bottom - top, width, 1], values: MLXArray(UInt8(255)))], axis: -1).reshaped(-1), as: UInt8.self)
            output.replaceSubrange(bytes, with: done)
            progress(Double(bottom) / Double(height))
        }
        return try RealESRGANEngine.picture(Data(output), width: width, height: height, clear: false)
    }

    /// For each pixel of a side of `length`, the two cells of `count` it lies between and how far it is towards the second.
    private static func blend(_ pixels: Range<Int>, of length: Int, from count: Int) -> (low: MLXArray, high: MLXArray, share: MLXArray) {
        let at = pixels.map { min(max((Float($0) + 0.5) * Float(count) / Float(length) - 0.5, 0), Float(count - 1)) }
        return (MLXArray(at.map { Int32($0) }), MLXArray(at.map { min(Int32($0) + 1, Int32(count - 1)) }), MLXArray(at.map { $0 - $0.rounded(.down) }))
    }

    // MARK: Lab, with OpenCV's numbers, which the model was trained on

    /// `[..., 4]` bytes in, `[..., 1]` out: how light each pixel is, from 0 to 1.
    private static func luminance(_ pixels: MLXArray) -> MLXArray {
        let c = pixels[.ellipsis, 0 ..< 3].asType(.float32) / 255
        let linear = which(c .> 0.04045, pow((c + 0.055) / 1.055, 2.4), c / 12.92)
        return (linear * MLXArray([0.212671, 0.715160, 0.072169] as [Float])).sum(axis: -1, keepDims: true)
    }

    private static func encoded(_ linear: MLXArray) -> MLXArray {
        let c = clip(linear, min: 0, max: 1)
        return which(c .> 0.0031308, 1.055 * pow(c, 1 / 2.4) - 0.055, 12.92 * c)
    }

    /// Red, green and blue light for a lightness and its a and b.
    private static func linear(_ light: MLXArray, _ ab: MLXArray) -> MLXArray {
        let level = which(light .> 0.008856, pow(light, Float(1) / 3), 7.787 * light + Float(16) / 116)
        func back(_ t: MLXArray) -> MLXArray { which(t .> 0.206897, t * t * t, (t - Float(16) / 116) / 7.787) }
        let x = back(level + ab[.ellipsis, 0 ..< 1] / 500) * 0.950456, z = back(level - ab[.ellipsis, 1 ..< 2] / 200) * 1.088754
        return concatenated([3.240479 * x - 1.537150 * light - 0.498535 * z,
                             -0.969256 * x + 1.875991 * light + 0.041556 * z,
                             0.055648 * x - 0.204043 * light + 1.057311 * z], axis: -1)
    }
}
