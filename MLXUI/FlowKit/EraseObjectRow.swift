import CoreGraphics
import CoreImage
import Foundation
import ImageIO

/// The `Erase Object` row (`[image, image] -> image`, SPEC-Q286): a photo and a black and white mask in, the photo with the white part
/// filled from what surrounds it out. LaMa is its only model.
nonisolated enum EraseObjectRow {
    static let refName = "engines.inpaint.erase_object"
    /// How far the white part grows on every side, as a share of the photo's longer side. A mask that ends exactly at the object leaves a
    /// rim of it behind, and LaMa then paints the object's colours back in (2026-12-26: 0, 0.5, 1 and 2 % on the kitten photo).
    static let margin = 0.02

    static func run(_ inputs: [Asset], model: ModelEntry, path: String, in blobDirectory: URL,
                    makeStage: () async throws -> any PipelineStage) async throws -> Asset {
        guard model.hfModelId == LaMaCheckpoint.repository else {
            throw FlowError.stageFailure(row: path, message: "\(model.displayName) can't erase an object; use \(LaMaCheckpoint.display).")
        }
        let items = inputs.flatMap(\.items)
        guard items.count == 2 else {
            throw FlowError.badInputCardinality(row: path, expected: "a photo, then its mask", got: items.count)
        }
        for item in items where item.kind != .image { throw FlowError.unsupportedKind(row: path, kind: item.kind) }
        guard let photoURL = items[0].path, let maskURL = items[1].path else { throw FlowError.fileReadFailed(row: path, path: "image item") }

        let stage = try await makeStage()
        guard let photo = try? TripoSplatImage.readImage(photoURL) else { throw LaMaError.unreadable }
        let madeByARow = maskURL.standardizedFileURL.path.hasPrefix(blobDirectory.standardizedFileURL.path + "/")
        let mask: CGImage
        do {
            mask = try whitePart(of: upright(maskURL, photoURL: photoURL, photo: photo, madeByARow: madeByARow), width: photo.width, height: photo.height)
        } catch let problem as MaskProblem {
            throw FlowError.stageFailure(row: path, message: problem.rawValue)
        }
        let output = try await LaMaMask.$current.withValue(ImageMedia(cgImage: mask)) {
            try await stage.run(.image(ImageMedia(cgImage: photo))) { _ in }
        }
        guard case let .image(result) = output else { throw StageError.kindMismatch(expected: .image, got: output.kind) }
        guard let png = PNGEncoder.pngData(from: result.cgImage) else {
            throw FlowError.stageFailure(row: path, message: "The picture couldn't be turned into a PNG.")
        }
        try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
        let erased = blobDirectory.appendingPathComponent("\(path).\(UUID().uuidString).png")
        try png.write(to: erased, options: .atomic)
        return Asset(items: [Item(kind: .image, value: nil, path: erased, sourceText: nil)])
    }

    enum MaskProblem: String, Error {
        case unreadable = "The mask couldn't be read."
        case otherShape = "The mask doesn't have the photo's shape. Use a mask made from this photo."
        case nothingWhite = "The mask has no white part, so there is nothing to erase. White marks what to remove."
        case allWhite = "The mask is white nearly everywhere, so nothing of the photo is left to fill from. White marks what to remove."
    }

    /// The mask the way the photo is shown. A phone stores a photo on its side with a note on how to turn it. `Segment` doesn't follow that
    /// note, so its mask is on its side too, while a mask drawn by a person is upright. The shape tells them apart, or else who made it.
    static func upright(_ maskURL: URL, photoURL: URL, photo: CGImage, madeByARow: Bool) throws -> CGImage {
        guard let mask = try? TripoSplatImage.readImage(maskURL) else { throw MaskProblem.unreadable }
        let note = orientation(photoURL)
        let asShown = sameShape(mask.width, mask.height, photo.width, photo.height)
        guard note != 1, orientation(maskURL) == 1 else {
            guard asShown else { throw MaskProblem.otherShape }
            return mask
        }
        let asStored = note >= 5 ? sameShape(mask.height, mask.width, photo.width, photo.height) : asShown
        if asShown, !(asStored && madeByARow) { return mask }
        guard asStored else { throw MaskProblem.otherShape }
        let turned = CIImage(cgImage: mask).oriented(forExifOrientation: Int32(note))
        guard let result = CIContext().createCGImage(turned, from: turned.extent) else { throw MaskProblem.unreadable }
        return result
    }

    private static func orientation(_ url: URL) -> Int {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let note = properties[kCGImagePropertyOrientation] as? Int, (1 ... 8).contains(note) else { return 1 }
        return note
    }

    /// Within 2 %, so a mask made at another size still fits.
    private static func sameShape(_ w: Int, _ h: Int, _ width: Int, _ height: Int) -> Bool {
        let one = Double(w) * Double(height), other = Double(h) * Double(width)
        return abs(one - other) <= 0.02 * max(one, other)
    }

    /// Pure black and white at the photo's size, with the white part grown by `margin`. A JPEG mask's black isn't quite black, and every
    /// pixel that isn't would be erased.
    static func whitePart(of mask: CGImage, width: Int, height: Int) throws -> CGImage {
        let count = width * height, reach = max(2, Int((Double(max(width, height)) * margin).rounded()))
        var marks = [UInt8](repeating: 0, count: count)   // clear parts stay black
        let drawn = marks.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(mask, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw MaskProblem.unreadable }
        guard marks.contains(where: { $0 >= 128 }) else { throw MaskProblem.nothingWhite }

        var across = [UInt8](repeating: 0, count: count), grown = across
        // Along the rows, then down the columns, once in each direction: white carries on for `reach` pixels.
        marks.withUnsafeBufferPointer { from in
            across.withUnsafeMutableBufferPointer { to in
                for row in stride(from: 0, to: count, by: width) {
                    var left = 0
                    for at in row ..< row + width {
                        if from[at] >= 128 { left = reach + 1 }
                        if left > 0 { to[at] = 255; left -= 1 }
                    }
                    left = 0
                    for at in (row ..< row + width).reversed() {
                        if from[at] >= 128 { left = reach + 1 }
                        if left > 0 { to[at] = 255; left -= 1 }
                    }
                }
            }
        }
        across.withUnsafeBufferPointer { from in
            grown.withUnsafeMutableBufferPointer { to in
                for upward in [false, true] {
                    var left = [Int](repeating: 0, count: width)
                    left.withUnsafeMutableBufferPointer { left in
                        for step in 0 ..< height {
                            let row = (upward ? height - 1 - step : step) * width
                            for x in 0 ..< width {
                                if from[row + x] > 0 { left[x] = reach + 1 }
                                if left[x] > 0 { to[row + x] = 255; left[x] -= 1 }
                            }
                        }
                    }
                }
            }
        }
        guard grown.contains(0) else { throw MaskProblem.allWhite }
        guard let provider = CGDataProvider(data: Data(grown) as CFData),
              let result = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                                   space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                                   decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { throw MaskProblem.unreadable }
        return result
    }
}
