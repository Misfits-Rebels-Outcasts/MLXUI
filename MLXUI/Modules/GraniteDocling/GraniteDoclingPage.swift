import CoreGraphics
import Foundation
import MLX

/// Cuts a page into 512-pixel tiles and builds the prompt around them, as the published image processor does.
nonisolated enum GraniteDoclingPage {
    struct Grid: Equatable { let rows: Int, columns: Int; var tiles: Int { rows * columns > 1 ? rows * columns + 1 : 1 } }

    // MARK: Grid

    /// The rows and columns whose shape is closest to the page's. Wide, detailed pages may use up to 54 tiles, others 32.
    static func grid(width: Int, height: Int) -> Grid {
        let normal = closest(width: width, height: height, most: 32)
        let shape = Double(width) / Double(height)
        guard shape > 1.2, shape <= 2.5, Double(normal.columns * GraniteDoclingShape.tile) / Double(width) < 0.75 else { return normal }
        return closest(width: width, height: height, most: 54)
    }

    private static func closest(width: Int, height: Int, most: Int) -> Grid {
        let sides = 1 ... min(16, most)
        let grids = sides.flatMap { columns in sides.map { Grid(rows: $0, columns: columns) } }.filter { $0.rows * $0.columns <= most }
            .enumerated().sorted { ($0.element.rows * $0.element.columns, $0.offset) < ($1.element.rows * $1.element.columns, $1.offset) }
        var best = Grid(rows: 1, columns: 1), distance = Double.infinity
        let shape = Double(width) / Double(height), tile = GraniteDoclingShape.tile * GraniteDoclingShape.tile
        for (_, grid) in grids {
            let off = abs(shape - Double(grid.columns) / Double(grid.rows))
            if off < distance || (off == distance && 2 * width * height > grid.rows * grid.columns * tile) { (best, distance) = (grid, off) }
        }
        return best
    }

    // MARK: Prompt

    static let image = 100_337, end = 100_257, documentEnd = 100_291

    /// The published chat format for "convert this page", with `perTile` picture tokens in each tile.
    static func prompt(_ grid: Grid, perTile: Int) -> [Int] {
        let marker = 100_328, firstTile = 100_867, whole = 100_333, newline = 198, twoNewlines = 271
        let picture = [Int](repeating: image, count: perTile)
        var ids = [100_264, 882, 100_265]                                                   // <|start_of_role|>user<|end_of_role|>
        for row in 0 ..< grid.rows {
            for column in 0 ..< grid.columns { ids += [marker, firstTile + row * 16 + column] + picture }
            ids.append(row == grid.rows - 1 && grid.tiles > 1 ? twoNewlines : newline)
        }
        if grid.tiles > 1 { ids += [marker, whole] + picture + [marker] }
        return ids + [100_326, end, newline, 100_264, 78_191, 100_265]                      // <doclang><|end_of_text|>\n…assistant…
    }

    // MARK: Pixels

    /// (tiles, 512, 512, 3): the tiles row by row, then the whole page at the size of one tile.
    static func tiles(_ page: CGImage, grid: Grid) throws -> MLXArray {
        let side = GraniteDoclingShape.tile
        let source = try pixels(page)
        func scaled(_ rows: Int, _ columns: Int) -> MLXArray {
            normalized(resized(source, width: columns * side, height: rows * side))
                .reshaped(rows, side, columns, side, 3).transposed(0, 2, 1, 3, 4).reshaped(rows * columns, side, side, 3)
        }
        let main = scaled(grid.rows, grid.columns)
        return grid.tiles > 1 ? concatenated([main, scaled(1, 1)]) : main
    }

    /// (height, width, 3), 0 to 255, on white where the picture is see-through.
    private static func pixels(_ page: CGImage) throws -> MLXArray {
        let (width, height) = (page.width, page.height)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.setFillColor(CGColor(gray: 1, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            context.draw(page, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw GraniteDoclingError.unreadable }
        return MLXArray(bytes, [height, width, 4])[0..., 0..., 0 ..< 3].asType(.float32)
    }

    /// Bicubic, averaging over the source pixels when it shrinks, the way Pillow does it.
    static func resized(_ x: MLXArray, width: Int, height: Int) -> MLXArray {
        let planes = x.transposed(2, 0, 1)
        let across = clip(round(matmul(planes, weights(from: x.dim(1), to: width).T)), min: 0, max: 255)
        return clip(round(matmul(weights(from: x.dim(0), to: height), across)), min: 0, max: 255).transposed(1, 2, 0)
    }

    /// (to, from): how much each source pixel adds to each new one.
    private static func weights(from: Int, to: Int) -> MLXArray {
        func cubic(_ distance: Double) -> Double {
            let x = abs(distance), a = -0.5
            if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
            return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0
        }
        let scale = Double(from) / Double(to), spread = max(scale, 1), reach = 2 * spread
        var table = [Float](repeating: 0, count: from * to)
        for index in 0 ..< to {
            let centre = (Double(index) + 0.5) * scale
            let first = max(0, Int(centre - reach + 0.5)), last = min(from, Int(centre + reach + 0.5))
            let row = (first ..< last).map { cubic((Double($0) + 0.5 - centre) / spread) }
            let sum = row.reduce(0, +)
            for (offset, value) in row.enumerated() { table[index * from + first + offset] = Float(value / sum) }
        }
        return MLXArray(table, [to, from])
    }

    private static func normalized(_ x: MLXArray) -> MLXArray {
        (x / 255 - MLXArray([0.48145466, 0.4578275, 0.40821073] as [Float])) / MLXArray([0.26862954, 0.26130258, 0.27577711] as [Float])
    }
}
