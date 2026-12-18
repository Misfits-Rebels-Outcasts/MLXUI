import CoreGraphics
import Foundation
import ImageIO
import MLX

nonisolated enum TripoSplatImage {
    private static let canvas = 1024

    /// Orient, resize, erode the foreground by one pixel, then center it on black.
    static func prepare(_ url: URL, matteDirectory: URL? = nil) throws -> MLXArray {
        try prepare(readImage(url), matteDirectory: matteDirectory)
    }

    static func readImage(_ url: URL) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let metadata = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = metadata[kCGImagePropertyPixelWidth] as? Int,
              let h = metadata[kCGImagePropertyPixelHeight] as? Int, min(w, h) > 0 else {
            throw TripoSplatDecoder.InvalidInput(message: "Choose a readable foreground image")
        }
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                        kCGImageSourceCreateThumbnailWithTransform: true,
                                        kCGImageSourceThumbnailMaxPixelSize: min(8192, max(w, h))]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw TripoSplatDecoder.InvalidInput(message: "Could not read the oriented image")
        }
        return cg
    }

    static func prepare(_ cg: CGImage, matteDirectory: URL? = nil) throws -> MLXArray {
        let factor = Double(canvas) / Double(min(cg.width, cg.height))
        let width = Int((Double(cg.width) * factor).rounded(.toNearestOrEven))
        let height = Int((Double(cg.height) * factor).rounded(.toNearestOrEven))
        guard width * height <= 16_777_216 else {
            throw TripoSplatDecoder.InvalidInput(message: "Crop the image closer to its foreground")
        }
        var original = [UInt8](repeating: 0, count: cg.width * cg.height * 4)
        try original.withUnsafeMutableBytes { bytes in
            guard let color = CGColorSpace(name: CGColorSpace.sRGB),
                  let ctx = CGContext(data: bytes.baseAddress, width: cg.width, height: cg.height,
                                      bitsPerComponent: 8, bytesPerRow: cg.width * 4, space: color,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue) else {
                throw TripoSplatDecoder.InvalidInput(message: "Could not read RGBA image pixels")
            }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: cg.width, height: cg.height))
        }
        var resampled = try resize(original, from: (cg.width, cg.height), to: (width, height))
        if !stride(from: 3, to: resampled.count, by: 4).contains(where: { resampled[$0] < 255 }) {
            guard let matteDirectory else {
                throw TripoSplatDecoder.InvalidInput(message: "An opaque image requires the installed BiRefNet checkpoint")
            }
            let rgba = MLXArray(resampled).reshaped(1, height, width, 4)
            let rgb = rgba[0..., 0..., 0..., 0..<3].asType(.float32) / 255
            let mask = try TripoSplatMatte(directory: matteDirectory).alpha(rgb: rgb)
            let alpha = try MLXErrorGuard.read((clip(mask, min: 0, max: 1) * 255).asType(.uint8), as: UInt8.self)
            for (index, a) in alpha.enumerated() {
                for c in 0..<3 {
                    let i = 4 * index + c
                    resampled[i] = UInt8((Int(resampled[i]) * Int(a) + 127) / 255)
                }
                resampled[4 * index + 3] = a
            }
            Memory.clearCache()
        }
        var eroded = [UInt8](repeating: 0, count: width * height)
        var minX = width, minY = height, maxX = -1, maxY = -1
        for y in 0..<height {
            try Task.checkCancellation()
            for x in 0..<width {
                let i = y * width + x
                var alpha = resampled[4 * i + 3]
                if alpha > 0 {
                    for yy in max(0, y - 1)...min(height - 1, y + 1) {
                        for xx in max(0, x - 1)...min(width - 1, x + 1) {
                            alpha = min(alpha, resampled[4 * (yy * width + xx) + 3])
                        }
                    }
                }
                eroded[i] = alpha
                if alpha > 0 {
                    minX = min(x, minX); maxX = max(x, maxX)
                    minY = min(y, minY); maxY = max(y, maxY)
                }
            }
        }
        guard maxX > minX, maxY > minY else {
            throw TripoSplatDecoder.InvalidInput(message: "The image has no visible foreground after edge erosion")
        }
        let cx = Double(minX + maxX) / 2, cy = Double(minY + maxY) / 2
        let half = Double(max(maxX - minX, maxY - minY)) * 0.6
        let left = Int(cx - half), top = Int(cy - half)
        let cropWidth = Int(cx + half) - left, cropHeight = Int(cy + half) - top
        guard cropWidth * cropHeight <= 24_000_000 else {
            throw TripoSplatDecoder.InvalidInput(message: "Crop closer to the object before reconstruction")
        }
        var crop = [UInt8](repeating: 0, count: cropWidth * cropHeight * 4)
        for y in max(0, top)..<min(height, top + cropHeight) {
            try Task.checkCancellation()
            for x in max(0, left)..<min(width, left + cropWidth) {
                let i = y * width + x
                let alpha = Int(eroded[i])
                guard alpha > 0 else { continue }
                let old = Int(resampled[4 * i + 3])
                let dst = 4 * ((y - top) * cropWidth + x - left)
                for channel in 0..<3 {
                    crop[dst + channel] = UInt8(clamping: (Int(resampled[4 * i + channel]) * alpha + old / 2) / old)
                }
                crop[dst + 3] = UInt8(alpha)
            }
        }
        let rgba = try resize(crop, from: (cropWidth, cropHeight), to: (canvas, canvas))
        let rgb = MLXArray(rgba).reshaped(1, canvas, canvas, 4)[0..., 0..., 0..., 0..<3]
        return rgb.asType(.float32) / 255
    }

    /// PIL's Lanczos (radius 3) on 4-channel bytes, per axis with 8-bit rounding between passes. TRELLIS.2 reuses it.
    static func resize(_ pixels: [UInt8], from input: (Int, Int), to output: (Int, Int)) throws -> [UInt8] {
        if input == output { return pixels }
        // The reference resamples each axis with a radius-three Lanczos kernel,
        // rounding to 8-bit after the horizontal pass. Its alpha bounding box
        // includes faint halo pixels, so a different kernel also shifts the crop.
        struct Taps {
            let first: Int
            let coefficients: [Int32]
        }
        func taps(from n: Int, to m: Int) -> [Taps] {
            let ratio = Double(n) / Double(m), filterScale = max(1, ratio)
            return (0..<m).map { index in
                let center = (Double(index) + 0.5) * ratio
                let left = max(0, Int(floor(center - 3 * filterScale + 0.5)))
                let right = min(n, Int(floor(center + 3 * filterScale + 0.5)))
                let weights: [Double] = (left..<right).map { k in
                    let d = (Double(k) + 0.5 - center) / filterScale
                    if abs(d) >= 3 { return 0 }
                    if abs(d) < 1e-14 { return 1 }
                    let a = Double.pi * d
                    return sin(a) * sin(a / 3) * 3 / (a * a)
                }
                let factor = Double(1 << 22) / weights.reduce(0, +)
                return Taps(first: left, coefficients: weights.map { Int32(($0 * factor).rounded()) })
            }
        }
        func pass(_ bytes: [UInt8], width: Int, height: Int, target: Int, horizontal: Bool) throws -> [UInt8] {
            let table = taps(from: horizontal ? width : height, to: target)
            let outW = horizontal ? target : width, outH = horizontal ? height : target
            let step = horizontal ? 4 : 4 * width
            var out = [UInt8](repeating: 0, count: outW * outH * 4)
            try bytes.withUnsafeBufferPointer { src in
                try out.withUnsafeMutableBufferPointer { dst in
                    for y in 0..<outH {
                        try Task.checkCancellation()
                        for x in 0..<outW {
                            let tap = table[horizontal ? x : y]
                            var i = horizontal ? (y * width + tap.first) * 4 : (tap.first * width + x) * 4
                            var total = SIMD4<Int32>(repeating: 1 << 21)
                            for coefficient in tap.coefficients {
                                let pixel = SIMD4<Int32>(Int32(src[i]), Int32(src[i+1]), Int32(src[i+2]), Int32(src[i+3]))
                                total = total &+ (pixel &* coefficient)
                                i += step
                            }
                            for channel in 0..<4 {
                                dst[(y * outW + x) * 4 + channel] = UInt8(clamping: total[channel] >> 22)
                            }
                        }
                    }
                }
            }
            return out
        }
        let rows = try input.0 == output.0 ? pixels : pass(pixels, width: input.0, height: input.1, target: output.0, horizontal: true)
        return try input.1 == output.1 ? rows : pass(rows, width: output.0, height: input.1, target: output.1, horizontal: false)
    }
}
