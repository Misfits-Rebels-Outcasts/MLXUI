import CoreGraphics
import Foundation
import MLX

nonisolated enum SCUNetError: LocalizedError, Equatable {
    case notInstalled
    case unreadable

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        }
    }
}

/// Takes the noise out of a photo, at its own size.
nonisolated enum SCUNetEngine {
    /// `[1, h, w, 3]` from 0 to 1 in, the same shape out.
    typealias Clean = (MLXArray) throws -> MLXArray

    /// A photo is cleaned in squares. The network sees only a little way past each point, so 16 pixels in from a square's edge
    /// neighbours agree to about 0.001. They overlap, and one fades into the next where both are good.
    static let side = 512
    static let overlap = 64
    static let fade = 32

    @concurrent
    static func denoise(_ image: CGImage, modelDirectory: URL, progress: @Sendable (Double) -> Void = { _ in }) async throws -> CGImage {
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        return try run(image, modelDirectory: modelDirectory, progress: progress)
    }

    private static func run(_ image: CGImage, modelDirectory: URL, progress: (Double) -> Void) throws -> CGImage {
        let file = modelDirectory.appendingPathComponent(SCUNetCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw SCUNetError.notInstalled }
        let network = SCUNetNetwork(weights: try loadArrays(url: file))
        return try clean(image, progress: progress) { try network($0) }
    }

    static func clean(_ image: CGImage, progress: (Double) -> Void = { _ in }, with network: Clean) throws -> CGImage {
        let width = image.width, height = image.height
        // See-through parts stay: their colours are already multiplied by how solid they are, and can't become brighter than that.
        var output = try RealESRGANEngine.pixels(image, width: width, height: height)
        let source = output
        let isClear = stride(from: 3, to: source.count, by: 4).contains { source[$0] < 255 }
        let across = starts(width), down = starts(height)
        let w = min(side, width), h = min(side, height)
        for (row, top) in down.enumerated() {
            var band = [Float](repeating: 0, count: width * h * 3)
            for (column, left) in across.enumerated() {
                try Task.checkCancellation()
                var bytes = [UInt8]()
                bytes.reserveCapacity(w * h * 4)
                for y in top ..< top + h { bytes += source[(y * width + left) * 4 ..< (y * width + left + w) * 4] }
                let square = MLXArray(bytes, [1, h, w, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 255
                let whole = padded(square, widths: [0, [0, missing(h)], [0, missing(w)], 0], mode: .edge)
                let result = clip(try network(whole)[0, 0 ..< h, 0 ..< w] * 255, min: 0, max: 255)
                let cleaned = try MLXErrorGuard.read(result.reshaped(-1), as: Float.self)
                let share = shares(column, across, w)
                for y in 0 ..< h {
                    for x in 0 ..< w where share[x] > 0 {
                        let to = (y * width + left + x) * 3, from = (y * w + x) * 3
                        for c in 0 ..< 3 { band[to + c] += (cleaned[from + c] - band[to + c]) * share[x] }
                    }
                }
                progress(Double(row * across.count + column + 1) / Double(across.count * down.count))
            }
            let share = shares(row, down, h)
            for y in 0 ..< h where share[y] > 0 {
                for x in 0 ..< width {
                    let to = ((top + y) * width + x) * 4, from = (y * width + x) * 3
                    let limit = isClear ? Float(source[to + 3]) : 255
                    for c in 0 ..< 3 {
                        let old = Float(output[to + c]), new = share[y] == 1 ? band[from + c] : old + (band[from + c] - old) * share[y]
                        output[to + c] = UInt8(min(new.rounded(), limit))
                    }
                }
            }
        }
        return try RealESRGANEngine.picture(Data(output), width: width, height: height, clear: isClear)
    }

    /// Where the squares begin along a side of `length`. The last one ends where the photo does.
    static func starts(_ length: Int) -> [Int] {
        guard length > side else { return [0] }
        return Array(stride(from: 0, to: length - side, by: side - overlap)) + [length - side]
    }

    /// How much of each pixel comes from square `index` and not from the one before: nothing at first, then all of it.
    static func shares(_ index: Int, _ starts: [Int], _ count: Int) -> [Float] {
        guard index > 0 else { return Array(repeating: 1, count: count) }
        let shared = starts[index - 1] + side - starts[index], first = (shared - fade) / 2
        return (0 ..< count).map { min(max((Float($0 - first) + 0.5) / Float(fade), 0), 1) }
    }

    private static func missing(_ length: Int) -> Int { (SCUNetNetwork.multiple - length % SCUNetNetwork.multiple) % SCUNetNetwork.multiple }
}
