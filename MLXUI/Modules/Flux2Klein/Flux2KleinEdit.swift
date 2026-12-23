import CoreGraphics
import Foundation
import MLX

// FLUX.2 Klein image editing: a photo and words in, a picture out. Two ways, one for each flow row:
//   .instruct  "make the sky darker". The photo's latents ride along as reference tokens in every denoise step (diffusers 0.37.1 `Flux2KleinPipeline(image:)`).
//   .redraw    a description of the picture. The run starts from the photo's latents mixed with noise, part-way down the schedule (mflux 0.18.1 `Flux2Klein`,
//              `image_strength`); a higher strength keeps more of the photo.

nonisolated enum Flux2KleinEditMode: Sendable, Equatable {
    case instruct
    case redraw(strength: Double)

    /// The curated manifest's `strength` default.
    static let defaultStrength = 0.5

    /// The denoise step a run starts at: mflux `Config.init_time_step`. 0 strength ignores the photo; anything above it skips at least one step.
    func firstStep(of steps: Int) -> Int {
        guard case let .redraw(strength) = self, strength > 0 else { return 0 }
        return max(1, Int(Double(steps) * min(strength, 1)))
    }
}

nonisolated enum Flux2KleinEditError: Error, Equatable, LocalizedError, CustomStringConvertible {
    case missingPhoto
    case tooSmall(width: Int, height: Int)
    case tooLong(width: Int, height: Int)
    case badStrength(Double)
    case unreadablePhoto

    var errorDescription: String? {
        switch self {
        case .missingPhoto: return "FLUX.2 Klein got no photo to edit for this run."
        case let .tooSmall(w, h): return "This photo is \(w) \u{00D7} \(h) pixels. FLUX.2 Klein needs at least \(Flux2KleinPhoto.minimumSide) pixels on each side."
        case let .tooLong(w, h): return "This photo is \(w) \u{00D7} \(h) pixels. FLUX.2 Klein can't edit a photo more than \(Flux2KleinPhoto.maximumAspect) times as long as it is wide."
        case let .badStrength(value): return "strength must be a number from 0 to 1, not \(value)."
        case .unreadablePhoto: return "FLUX.2 Klein could not read this photo."
        }
    }
    var description: String { errorDescription ?? "FLUX.2 Klein can't edit this photo." }
}

/// The photo of the editing run in progress: run input, not a load setting, so it is neither in `StageConfig` nor in the engine-cache key (owner ruling 17 on
/// `AlignTranscript`, the same shape). Set around `stage.run` by the flow executor and the Run screen, read by `Flux2KleinStage.run`.
nonisolated enum Flux2KleinEditPhoto {
    @TaskLocal static var current: ImageMedia?
}

/// Size rules and pixels for the photo. The limits are diffusers' `Flux2ImageProcessor.check_image_input` and its 1024 x 1024 area cap.
nonisolated enum Flux2KleinPhoto {
    static let minimumSide = 64
    static let maximumAspect = 8
    static let maximumPixels = 1024 * 1024

    struct Size: Equatable, Sendable {
        var width: Int
        var height: Int
        var pixels: Int { width * height }
    }

    static func validate(width: Int, height: Int) throws {
        guard min(width, height) >= minimumSide else { throw Flux2KleinEditError.tooSmall(width: width, height: height) }
        guard max(width, height) <= maximumAspect * min(width, height) else { throw Flux2KleinEditError.tooLong(width: width, height: height) }
    }

    /// The photo at `url`, turned the way its orientation tag says (a phone photo is often stored sideways) and with transparency on white.
    static func read(_ url: URL) throws -> CGImage {
        guard let image = try? NuExtractPage.load(contentsOf: url) else { throw Flux2KleinEditError.unreadablePhoto }
        return image
    }

    /// The photo's shape within `maxPixels`, each side a multiple of 16 (rounded down): the size it is read at, and the size of the result when none is asked for.
    static func fitted(width: Int, height: Int, maxPixels: Int = maximumPixels) -> Size {
        let scale = shrink(width: width, height: height, maxPixels: maxPixels)
        let multiple = Flux2KleinLatents.sizeMultiple
        func side(_ value: Int) -> Int { max(multiple, Int(Double(value) * scale) / multiple * multiple) }
        return Size(width: side(width), height: side(height))
    }

    /// The result's size when neither the row nor the Run screen names one: the photo's shape, made smaller when this Mac can't run it at 1 megapixel.
    static func outputSize(width: Int, height: Int, mode: Flux2KleinEditMode, quantize: Int, budgetBytes: Int64) -> Size {
        var limit = maximumPixels
        var size = fitted(width: width, height: height, maxPixels: limit)
        while limit > minimumSide * minimumSide,
              !Flux2KleinMemoryPlan.fits(width: size.width, height: size.height, quantize: quantize, budgetBytes: budgetBytes, edit: mode) {
            limit = limit * 9 / 10
            size = fitted(width: width, height: height, maxPixels: limit)
        }
        return size
    }

    /// Where the reference photo is read: its own shape, never more pixels than the result has, so a run's memory follows from the result's size.
    static func referenceSize(width: Int, height: Int, output: Size) -> Size {
        fitted(width: width, height: height, maxPixels: min(maximumPixels, output.pixels))
    }

    /// `[1, 3, H, W]` in [-1, 1], float32. `fill` false: the photo at its fitted scale, the few extra edge pixels cropped evenly (diffusers). `fill` true: scaled to
    /// cover `size` and cropped evenly. mflux stretches instead, which distorts a photo whose shape differs. SPEC-Q281
    static func pixels(_ image: CGImage, size: Size, fill: Bool, maxPixels: Int = maximumPixels) throws -> MLXArray {
        let scale = fill ? max(Double(size.width) / Double(image.width), Double(size.height) / Double(image.height))
                         : shrink(width: image.width, height: image.height, maxPixels: maxPixels)
        let drawn = CGSize(width: Double(image.width) * scale, height: Double(image.height) * scale)
        var rgba = [UInt8](repeating: 255, count: size.pixels * 4)
        let done: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: raw.baseAddress, width: size.width, height: size.height, bitsPerComponent: 8, bytesPerRow: size.width * 4,
                                          space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            // A transparent photo is read on white; the image model has no alpha.
            context.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: size.width, height: size.height))
            let x = ((Double(size.width) - drawn.width) / 2).rounded(), y = ((Double(size.height) - drawn.height) / 2).rounded()
            context.draw(image, in: CGRect(origin: CGPoint(x: x, y: y), size: drawn))
            return true
        }
        guard done else { throw Flux2KleinEditError.unreadablePhoto }
        let bytes = MLXArray(rgba, [size.height, size.width, 4])[.ellipsis, 0 ..< 3]
        return (bytes.asType(.float32) / 127.5 - 1).transposed(2, 0, 1).expandedDimensions(axis: 0)
    }

    private static func shrink(width: Int, height: Int, maxPixels: Int) -> Double {
        min(1, (Double(maxPixels) / (Double(width) * Double(height))).squareRoot())
    }
}
