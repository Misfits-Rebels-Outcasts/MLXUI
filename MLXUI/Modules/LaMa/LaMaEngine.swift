import CoreGraphics
import Foundation
import MLX

nonisolated enum LaMaError: LocalizedError, Equatable {
    case notInstalled
    case unreadable
    case nothingPainted

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        case .nothingPainted: "Paint over what you want to remove first."
        }
    }
}

/// Fills the painted part of a picture from what surrounds it. Every pixel outside the paint stays exactly as it was.
nonisolated enum LaMaEngine {
    /// The model looks at the paint and what's around it, no larger than this. It was trained on small pictures and loses the thread on
    /// larger ones, so a bigger area is filled small and enlarged.
    static let longest = 1_024

    @concurrent
    static func erase(_ image: CGImage, mask: CGImage, modelDirectory: URL,
                      progress: @Sendable (Double) -> Void = { _ in }) async throws -> CGImage {
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        return try fill(image, mask: mask, modelDirectory: modelDirectory, progress: progress)
    }

    private static func fill(_ image: CGImage, mask: CGImage, modelDirectory: URL, progress: @Sendable (Double) -> Void) throws -> CGImage {
        let width = image.width, height = image.height
        let paint = try RealESRGANEngine.pixels(mask, width: width, height: height)
        guard let area = lookedAt(paint, width: width, height: height) else { throw LaMaError.nothingPainted }
        let file = modelDirectory.appendingPathComponent(LaMaCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw LaMaError.notInstalled }
        let network = LaMaNetwork(weights: try loadArrays(url: file))

        let scale = min(1, Double(longest) / Double(max(area.width, area.height)))
        let w = max(8, Int((area.width * scale).rounded())), h = max(8, Int((area.height * scale).rounded()))
        guard let part = image.cropping(to: area), let partMask = mask.scaled(width: width, height: height)?.cropping(to: area) else {
            throw LaMaError.unreadable
        }
        let colours = try RealESRGANEngine.pixels(part, width: w, height: h, over: 1), holes = try RealESRGANEngine.pixels(partMask, width: w, height: h)
        // Sides are made up to multiples of 8 with a mirror image.
        let wide = (w + 7) / 8 * 8, high = (h + 7) / 8 * 8
        var input = [Float](repeating: 0, count: wide * high * 4)
        for y in 0 ..< high {
            for x in 0 ..< wide {
                let from = (mirror(y, h) * w + mirror(x, w)) * 4, to = (y * wide + x) * 4
                if holes[from] > 0 {
                    input[to + 3] = 1
                } else {
                    for c in 0 ..< 3 { input[to + c] = Float(colours[from + c]) / 255 }
                }
            }
        }
        try Task.checkCancellation()
        let output = try network(MLXArray(input, [1, high, wide, 4])) { done in
            try Task.checkCancellation()
            progress(done)
        }
        let values = try MLXErrorGuard.read((output[0, 0 ..< h, 0 ..< w] * 255).round().asType(.uint8).reshaped(-1), as: UInt8.self)
        var small = [UInt8](repeating: 255, count: w * h * 4)
        for pixel in 0 ..< w * h { for c in 0 ..< 3 { small[pixel * 4 + c] = values[pixel * 3 + c] } }

        let left = Int(area.minX), top = Int(area.minY), across = Int(area.width), down = Int(area.height)
        let filled = try RealESRGANEngine.pixels(RealESRGANEngine.picture(Data(small), width: w, height: h, clear: false), width: across, height: down)
        var result = try RealESRGANEngine.pixels(image, width: width, height: height, over: 1)
        for y in 0 ..< down {
            for x in 0 ..< across {
                let to = ((top + y) * width + left + x) * 4, from = (y * across + x) * 4
                let share = Int(paint[to])
                guard share > 0 else { continue }
                for c in 0 ..< 3 { result[to + c] = UInt8((Int(result[to + c]) * (255 - share) + Int(filled[from + c]) * share + 127) / 255) }
            }
        }
        progress(1)
        return try RealESRGANEngine.picture(Data(result), width: width, height: height, clear: false)
    }

    /// The painted part with half its size around it, at least 128 pixels, and no smaller than 512 where the picture allows.
    static func lookedAt(_ paint: [UInt8], width: Int, height: Int) -> CGRect? {
        var left = width, right = -1, top = height, bottom = -1
        for y in 0 ..< height {
            for x in 0 ..< width where paint[(y * width + x) * 4] > 0 {
                left = min(left, x); right = max(right, x); top = min(top, y); bottom = max(bottom, y)
            }
        }
        guard right >= 0 else { return nil }
        let around = max(128, max(right - left, bottom - top) / 2)
        func span(_ low: Int, _ high: Int, _ limit: Int) -> (Int, Int) {
            let extra = max(around, (512 - (high - low + 1) + 1) / 2)
            return (max(0, low - extra), min(limit, high + 1 + extra))
        }
        let across = span(left, right, width), down = span(top, bottom, height)
        return CGRect(x: across.0, y: down.0, width: across.1 - across.0, height: down.1 - down.0)
    }

    /// Where `index` falls in a row of `n` that is mirrored at both ends.
    static func mirror(_ index: Int, _ n: Int) -> Int {
        guard n > 1 else { return 0 }
        let period = 2 * (n - 1), at = ((index % period) + period) % period
        return at < n ? at : period - at
    }
}

private nonisolated extension CGImage {
    func scaled(width: Int, height: Int) -> CGImage? {
        if width == self.width, height == self.height { return self }
        return try? RealESRGANEngine.picture(Data(RealESRGANEngine.pixels(self, width: width, height: height)), width: width, height: height, clear: true)
    }
}
