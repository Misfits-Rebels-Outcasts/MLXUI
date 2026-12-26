import CoreGraphics
import Foundation
import MLX

nonisolated enum UVDocError: LocalizedError, Equatable {
    case notInstalled
    case unreadable
    case noPage

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .unreadable: "This picture couldn't be read."
        case .noPage: "The page couldn't be flattened. Use a photo that shows one whole page."
        }
    }
}

/// Turns a photo of a curved, folded or slanted page into a flat one.
nonisolated enum UVDocEngine {
    /// Where the flat page's points are in the photo: `rows * columns` points, across and down, from 0 to 1.
    struct Net: Sendable {
        let rows: Int
        let columns: Int
        let points: [Float]

        func point(_ row: Int, _ column: Int) -> (x: Float, y: Float) {
            let at = (row * columns + column) * 2
            return (points[at], points[at + 1])
        }
    }

    static let maxSide = 8_192
    /// This many rows of the flat page are filled at a time.
    static let band = 256

    @concurrent
    static func flatten(_ image: CGImage, modelDirectory: URL, progress: @Sendable (Double) -> Void = { _ in }) async throws -> CGImage {
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        return try run(image, modelDirectory: modelDirectory, progress: progress)
    }

    private static func run(_ image: CGImage, modelDirectory: URL, progress: (Double) -> Void) throws -> CGImage {
        let file = modelDirectory.appendingPathComponent(UVDocCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw UVDocError.notInstalled }
        let network = UVDocNetwork(weights: try loadArrays(url: file))
        let photo = MLXArray(try RealESRGANEngine.pixels(image, width: image.width, height: image.height, over: 1), [image.height * image.width, 4])
        progress(0.1)
        let net = try net(photo, width: image.width, height: image.height, network: network)
        progress(0.3)
        return try flat(photo, width: image.width, height: image.height, net: net) { progress(0.3 + 0.7 * $0) }
    }

    static func net(_ photo: MLXArray, width: Int, height: Int, network: UVDocNetwork) throws -> Net {
        let h = UVDocNetwork.height, w = UVDocNetwork.width
        let across = broadcast(MLXArray((0 ..< w).map { Float($0) / Float(w - 1) }, [1, w]), to: [h, w]).reshaped(-1)
        let down = broadcast(MLXArray((0 ..< h).map { Float($0) / Float(h - 1) }, [h, 1]), to: [h, w]).reshaped(-1)
        let small = sample(photo, width: width, height: height, across: across, down: down) / 255
        // The network was taught with blue first.
        let points = try network(take(small, MLXArray([2, 1, 0] as [Int32]), axis: 1).reshaped(1, h, w, 3))
        let values = try MLXErrorGuard.read(((points + 1) / 2).reshaped(-1), as: Float.self)
        guard values.allSatisfy(\.isFinite) else { throw UVDocError.noPage }
        return Net(rows: points.dim(1), columns: points.dim(2), points: values)
    }

    static func flat(_ photo: MLXArray, width: Int, height: Int, net: Net, progress: (Double) -> Void = { _ in }) throws -> CGImage {
        let size = try size(of: net, width: width, height: height), grid = MLXArray(net.points, [net.rows, net.columns, 2])
        let columns = steps(size.width, over: net.columns)
        var bytes = Data(capacity: size.width * size.height * 4)
        for top in stride(from: 0, to: size.height, by: band) {
            try Task.checkCancellation()
            let count = min(band, size.height - top), rows = steps(size.height, over: net.rows, from: top, count: count)
            let upper = take(grid, rows.low, axis: 0), lower = take(grid, rows.high, axis: 0)
            let lines = upper + (lower - upper) * rows.share.reshaped(count, 1, 1)
            let left = take(lines, columns.low, axis: 1), right = take(lines, columns.high, axis: 1)
            let places = (left + (right - left) * columns.share.reshaped(1, size.width, 1)).reshaped(-1, 2)
            let colours = clip(round(sample(photo, width: width, height: height, across: places[0..., 0], down: places[0..., 1])), min: 0, max: 255)
            let whole = concatenated([colours, MLXArray.full([count * size.width, 1], values: MLXArray(Float(255)))], axis: 1).asType(.uint8)
            bytes.append(contentsOf: try MLXErrorGuard.read(whole.reshaped(-1), as: UInt8.self))
            progress(Double(top + count) / Double(size.height))
        }
        return try RealESRGANEngine.picture(bytes, width: size.width, height: size.height, clear: false)
    }

    /// The flat page is as wide and as high as its edges are long in the photo; the model itself would stretch it to the photo's shape.
    static func size(of net: Net, width: Int, height: Int) throws -> (width: Int, height: Int) {
        func length(_ points: [(x: Float, y: Float)]) -> Double {
            zip(points, points.dropFirst()).reduce(0) {
                $0 + hypot(Double($1.1.x - $1.0.x) * Double(width), Double($1.1.y - $1.0.y) * Double(height))
            }
        }
        let rows = 0 ..< net.rows, columns = 0 ..< net.columns
        let wide = max(length(columns.map { net.point(0, $0) }), length(columns.map { net.point(net.rows - 1, $0) }))
        let high = max(length(rows.map { net.point($0, 0) }), length(rows.map { net.point($0, net.columns - 1) }))
        guard wide >= 16, high >= 16 else { throw UVDocError.noPage }
        let scale = min(1, Double(maxSide) / max(wide, high))
        return (Int((wide * scale).rounded()), Int((high * scale).rounded()))
    }

    /// For each of `count` lines of the page, the two lines of the net it lies between and how far it is from the first.
    private static func steps(_ length: Int, over lines: Int, from: Int = 0, count: Int? = nil) -> (low: MLXArray, high: MLXArray, share: MLXArray) {
        let at = (from ..< from + (count ?? length)).map { Float($0) * Float(lines - 1) / Float(max(length - 1, 1)) }
        let low = at.map { min(Int32($0), Int32(lines - 2)) }
        return (MLXArray(low), MLXArray(low.map { $0 + 1 }), MLXArray(zip(at, low).map { $0 - Float($1) }))
    }

    /// The photo's colours, `[points, 3]` from 0 to 255, at places from 0 to 1. Past an edge, the edge's own colour.
    static func sample(_ photo: MLXArray, width: Int, height: Int, across: MLXArray, down: MLXArray) -> MLXArray {
        let x = clip(across, min: 0, max: 1) * Float(width - 1), y = clip(down, min: 0, max: 1) * Float(height - 1)
        let left = floor(x), top = floor(y)
        let shareX = (x - left).expandedDimensions(axis: 1), shareY = (y - top).expandedDimensions(axis: 1)
        let l = left.asType(.int32), t = top.asType(.int32), r = minimum(l + 1, Int32(width - 1)), b = minimum(t + 1, Int32(height - 1))
        func colours(_ row: MLXArray, _ column: MLXArray) -> MLXArray {
            take(photo, row * Int32(width) + column, axis: 0)[0..., 0 ..< 3].asType(.float32)
        }
        let upper = colours(t, l) * (1 - shareX) + colours(t, r) * shareX
        let lower = colours(b, l) * (1 - shareX) + colours(b, r) * shareX
        return upper * (1 - shareY) + lower * shareY
    }
}
