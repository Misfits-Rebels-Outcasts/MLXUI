import CoreGraphics
import Foundation
import ImageIO
import MLX

/// TRELLIS.2's input preparation (AM4d), ported from mlx-spatial `trellis2_preprocess.py` and `prepare_dinov3_image_tensor`:
/// scale the longest side down to 1024 (Lanczos, premultiplied as PIL resamples RGBA), use the image's own alpha or —
/// for an opaque photo — TripoSplat's BiRefNet matte (the reference's RMBG-2.0 is non-commercial and never installed),
/// crop a square around the pixels with alpha above 0.8, composite onto black, and resize to 512² for DINOv3.
nonisolated enum Trellis2Image {
    nonisolated struct NoObject: LocalizedError {
        var errorDescription: String? {
            "No object was found in the image. Use a photo with one clear object, or a PNG with a transparent background."
        }
    }

    nonisolated struct Prepared: Sendable {
        /// The cropped, composited square (a pixel off square when the box centre falls on a half pixel), RGB bytes.
        var crop: [UInt8]
        var cropWidth: Int
        var cropHeight: Int
        /// `[1, 512, 512, 3]` in [0, 1], what `Trellis2DINOEncoder.encode` takes.
        var rgb: MLXArray
        var hadAlpha: Bool
    }

    /// Straight (unpremultiplied) RGBA bytes as PIL would decode them, and whether the file carries an alpha channel.
    static func pixels(_ url: URL) throws -> (width: Int, height: Int, rgba: [UInt8], hasAlphaChannel: Bool) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil), cg.width > 0, cg.height > 0 else {
            throw TripoSplatDecoder.InvalidInput(message: "Choose a readable image")
        }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = properties?[kCGImagePropertyOrientation] as? Int ?? 1
        // An EXIF rotation (which PIL would ignore) is drawn upright.
        return try pixels(orientation == 1 ? cg : TripoSplatImage.readImage(url))
    }

    /// Straight RGBA bytes of an upright image: the bytes themselves for an 8-bit `alphaLast` RGBA image, otherwise the
    /// image drawn into sRGB RGBA and unpremultiplied.
    static func pixels(_ cg: CGImage) throws -> (width: Int, height: Int, rgba: [UInt8], hasAlphaChannel: Bool) {
        let hasAlpha = ![.none, .noneSkipFirst, .noneSkipLast].contains(cg.alphaInfo)
        if cg.bitsPerComponent == 8, cg.bitsPerPixel == 32, cg.alphaInfo == .last,
           cg.bitmapInfo.intersection(.byteOrderMask).rawValue == 0 || cg.bitmapInfo.contains(.byteOrder32Big),
           let data = cg.dataProvider?.data, let bytes = CFDataGetBytePtr(data) {
            var rgba = [UInt8](repeating: 0, count: cg.width * cg.height * 4)
            for y in 0..<cg.height {
                memcpy(&rgba[y * cg.width * 4], bytes + y * cg.bytesPerRow, cg.width * 4)
            }
            return (cg.width, cg.height, rgba, true)
        }
        let image = cg
        let width = image.width, height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        try rgba.withUnsafeMutableBytes { buffer in
            guard let color = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: color,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                              | CGBitmapInfo.byteOrder32Big.rawValue) else {
                throw TripoSplatDecoder.InvalidInput(message: "Could not read the image pixels")
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return (width, height, unpremultiplied(rgba), hasAlpha)
    }

    static func prepare(_ url: URL, matteDirectory: URL? = nil) throws -> Prepared {
        try prepare(pixels(url), matteDirectory: matteDirectory)
    }

    static func prepare(_ image: CGImage, matteDirectory: URL? = nil) throws -> Prepared {
        try prepare(pixels(image), matteDirectory: matteDirectory)
    }

    private static func prepare(_ decoded: (width: Int, height: Int, rgba: [UInt8], hasAlphaChannel: Bool),
                                matteDirectory: URL?) throws -> Prepared {
        return try prepare(width: decoded.width, height: decoded.height, rgba: decoded.rgba,
                           hasAlphaChannel: decoded.hasAlphaChannel, matteDirectory: matteDirectory)
    }

    static func prepare(width inputWidth: Int, height inputHeight: Int, rgba input: [UInt8], hasAlphaChannel: Bool,
                        matteDirectory: URL?) throws -> Prepared {
        // `_has_useful_alpha`: an RGBA image with any alpha below 255.
        let hadAlpha = hasAlphaChannel && stride(from: 3, to: input.count, by: 4).contains { input[$0] != 255 }
        // `_resize_max_side(…, 1024)`.
        var width = inputWidth, height = inputHeight, rgba = input
        let scale = min(1.0, 1024.0 / Double(max(width, height)))
        if scale < 1 {
            let target = (Int(Double(width) * scale), Int(Double(height) * scale))
            guard target.0 > 0, target.1 > 0 else { throw TripoSplatDecoder.InvalidInput(message: "The image is too thin") }
            rgba = unpremultiplied(try TripoSplatImage.resize(premultiplied(rgba), from: (width, height), to: target))
            (width, height) = target
        }
        if !hadAlpha {
            guard let matteDirectory else {
                throw TripoSplatDecoder.InvalidInput(message: "An opaque image needs the installed BiRefNet background remover")
            }
            let rgb = MLXArray(rgba).reshaped(1, height, width, 4)[0..., 0..., 0..., 0..<3].asType(.float32) / 255
            let mask = try TripoSplatMatte(directory: matteDirectory).alpha(rgb: rgb)
            let alpha = try MLXErrorGuard.read((clip(mask, min: 0, max: 1) * 255).asType(.uint8), as: UInt8.self)
            for (index, a) in alpha.enumerated() { rgba[4 * index + 3] = a }
            Memory.clearCache()
        }
        let (crop, cropWidth, cropHeight) = try cropAndComposite(rgba, width: width, height: height)
        var square = [UInt8](repeating: 255, count: cropWidth * cropHeight * 4)
        for texel in 0..<(cropWidth * cropHeight) {
            square[4 * texel] = crop[3 * texel]
            square[4 * texel + 1] = crop[3 * texel + 1]
            square[4 * texel + 2] = crop[3 * texel + 2]
        }
        let small = try TripoSplatImage.resize(square, from: (cropWidth, cropHeight), to: (512, 512))
        let rgb = MLXArray(small).reshaped(1, 512, 512, 4)[0..., 0..., 0..., 0..<3].asType(.float32) / 255
        return Prepared(crop: crop, cropWidth: cropWidth, cropHeight: cropHeight, rgb: rgb, hadAlpha: hadAlpha)
    }

    /// `_crop_and_composite_alpha`: a square of side `max(bbox)` centred on the pixels with alpha > 0.8·255, cut as PIL
    /// crops (box rounded half to even, outside = transparent), RGB multiplied by alpha in float32 and truncated.
    static func cropAndComposite(_ rgba: [UInt8], width: Int, height: Int) throws
        -> (rgb: [UInt8], width: Int, height: Int) {
        var minX = Int.max, minY = Int.max, maxX = -1, maxY = -1
        for y in 0..<height {
            for x in 0..<width where Float(rgba[4 * (y * width + x) + 3]) > 0.8 * 255 {
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            }
        }
        guard maxX >= 0 else { throw NoObject() }
        let centerX = Double(minX + maxX) / 2, centerY = Double(minY + maxY) / 2
        let half = max(1, max(maxX - minX, maxY - minY)) / 2
        let left = Int((centerX - Double(half)).rounded(.toNearestOrEven))
        let top = Int((centerY - Double(half)).rounded(.toNearestOrEven))
        let right = Int((centerX + Double(half)).rounded(.toNearestOrEven))
        let bottom = Int((centerY + Double(half)).rounded(.toNearestOrEven))
        let cropWidth = right - left, cropHeight = bottom - top
        guard cropWidth > 0, cropHeight > 0 else { throw NoObject() }
        var rgb = [UInt8](repeating: 0, count: cropWidth * cropHeight * 3)
        for y in max(0, top)..<min(height, bottom) {
            for x in max(0, left)..<min(width, right) {
                let source = 4 * (y * width + x), target = 3 * ((y - top) * cropWidth + x - left)
                let alpha = Float(rgba[source + 3]) / 255
                for channel in 0..<3 {
                    rgb[target + channel] = UInt8(Float(rgba[source + channel]) / 255 * alpha * 255)
                }
            }
        }
        return (rgb, cropWidth, cropHeight)
    }

    /// Pillow's RGBA → RGBa: `MULDIV255(c, a)`.
    static func premultiplied(_ rgba: [UInt8]) -> [UInt8] {
        var out = rgba
        for pixel in stride(from: 0, to: rgba.count, by: 4) {
            let alpha = UInt32(rgba[pixel + 3])
            for channel in 0..<3 {
                let t = UInt32(rgba[pixel + channel]) * alpha + 128
                out[pixel + channel] = UInt8(((t >> 8) + t) >> 8)
            }
        }
        return out
    }

    /// Pillow's RGBa → RGBA: `CLIP8(255 · c / a)`, alpha 0 and 255 unchanged.
    static func unpremultiplied(_ rgba: [UInt8]) -> [UInt8] {
        var out = rgba
        for pixel in stride(from: 0, to: rgba.count, by: 4) {
            let alpha = Int(rgba[pixel + 3])
            guard alpha != 0, alpha != 255 else { continue }
            for channel in 0..<3 { out[pixel + channel] = UInt8(min(255, 255 * Int(rgba[pixel + channel]) / alpha)) }
        }
        return out
    }
}
