import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// Real-ESRGAN on the real file, through the Run screen's own model and leasing stage, on photos the app ships. Run with:
///
///     bash RSI/evals/model-smoke.sh run nanguoyu/realesrgan-mlx --suite RealESRGANSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(RealESRGANCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct RealESRGANSmokeTests {
    private static let row = "RE-1"
    private static let hfID = RealESRGANCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/7-UpscaleSmall/7-UpscaleSmall-small-photo.jpg")

    private func finished(_ name: String, _ url: URL, scale: Int, dir: URL) async throws -> RealESRGANRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let model = RealESRGANRunModel { scale in
            LeasingStage(model: entry, config: StageConfig(scale: scale), probe: RealESRGANStage(modelID: entry.id, scale: scale) {
                try await RealESRGANEngine.enlarge($0, scale: $1, modelDirectory: dir, progress: $2)
            }, perRun: true)
        }
        model.scale = scale
        await model.choose(url)?.value
        try await ModelSmoke.measure(name) { await model.start()?.value }
        return model
    }

    private func large(_ width: Int, _ height: Int) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("realesrgan-\(width).png")
        try autoreleasepool {
            let source = try TripoSplatImage.readImage(Self.bicycle)
            let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                                 space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
            let picture = try #require(context.makeImage())
            try #require(PNGEncoder.pngData(from: picture)).write(to: url)
        }
        return url
    }

    /// The published weights run in PyTorch 2.7 (2026-12-25) on the same 11 by 9 pattern.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let weights = try loadArrays(url: dir.appendingPathComponent(RealESRGANCheckpoint.weights))
        var pattern: [Float] = []
        for i in 0 ..< 9 { for j in 0 ..< 11 { pattern += [Float(i) / 8, Float(j) / 10, Float((i * j) % 7) / 6] } }
        let output = RealESRGANEngine.network(MLXArray(pattern, [1, 9, 11, 3]), weights)
        let values = try MLXErrorGuard.read(output.reshaped(-1), as: Float.self)
        var picked: [Float] = []
        for pixel in [0, 17 * 44 + 21, 35 * 44 + 43] { picked += values[pixel * 3 ..< pixel * 3 + 3] }
        let expected: [Float] = [0.018655, 0.02955, -0.00801, 0.411083, 0.564681, 0.832026, 1.037884, 1.02053, 0.432368]
        let worst = zip(picked, expected).map { abs($0 - $1) }.max() ?? 1
        let mean = values.reduce(0, +) / Float(values.count)
        ModelSmoke.check(Self.row, "reference", output.shape == [36, 44, 3] && worst < 1e-4 && abs(mean - 0.448974) < 1e-4, "worst \(worst), mean \(mean)")
    }

    /// The squares give the same picture as one pass over the whole photo.
    @Test func b_noSeams() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let photo = try TripoSplatImage.readImage(Self.bicycle)
        let tiled = try bytes(try await RealESRGANEngine.enlarge(photo, scale: 4, modelDirectory: dir))
        let input = try MLXArray(bytes(photo), [1, photo.height, photo.width, 4])[0..., 0..., 0..., 0 ..< 3].asType(.float32) / 255
        let weights = try loadArrays(url: dir.appendingPathComponent(RealESRGANCheckpoint.weights))
        let whole = try MLXErrorGuard.read((clip(RealESRGANEngine.network(input, weights), min: 0, max: 1) * 255).round().asType(.uint8).reshaped(-1), as: UInt8.self)
        var worst = 0
        for pixel in 0 ..< whole.count / 3 { for c in 0 ..< 3 { worst = max(worst, abs(Int(whole[pixel * 3 + c]) - Int(tiled[pixel * 4 + c]))) } }
        ModelSmoke.check(Self.row, "tiles.same-as-whole", worst <= 1, "largest difference \(worst) of 255")
    }

    @Test func c_photos() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, url, scale) in [("kittens", Self.kittens, 4), ("bicycle", Self.bicycle, 2)] {
            let model = try await finished(name, url, scale: scale, dir: dir)
            let result = try #require(model.enlarged, "\(model.errorText ?? "")"), photo = try #require(model.photo)
            ModelSmoke.check(Self.row, "\(name).size", result.width == photo.width * scale && result.height == photo.height * scale, "\(result.width) x \(result.height)")
            let before = try sharpness(photo, width: result.width, height: result.height), after = try sharpness(result, width: result.width, height: result.height)
            ModelSmoke.check(Self.row, "\(name).sharper", after > before * 1.1, String(format: "%.2f against %.2f stretched", after, before))
            let colour = zip(try average(photo), try average(result)).map { abs($0 - $1) }.max() ?? 255
            ModelSmoke.check(Self.row, "\(name).same-colours", colour < 3, String(format: "%.2f of 255", colour))
            try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(PNGEncoder.pngData(from: result)), judge: "Sharper than the original, and still natural?")
        }
    }

    /// The largest picture it takes. Memory is what this is for.
    @Test func d_theLargestPicture() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try large(4_096, 3_072)
        defer { try? FileManager.default.removeItem(at: url) }
        for scale in [4, 2] {
            let model = try await finished("largest-\(scale)x", url, scale: scale, dir: dir)
            ModelSmoke.check(Self.row, "largest-\(scale)x.size", model.enlarged?.width == 4_096 * scale && model.enlarged?.height == 3_072 * scale, model.errorText ?? "")
            if scale == 4 {
                try await ModelSmoke.measure("largest.save") { await model.prepareSave()?.value }
                ModelSmoke.check(Self.row, "largest.saves", model.document != nil, "\((model.document?.data.count ?? 0) / 1_000_000) MB")
            }
        }
    }

    @Test func e_stopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let photo = try TripoSplatImage.readImage(Self.bicycle)
        let first = try bytes(try await RealESRGANEngine.enlarge(photo, scale: 4, modelDirectory: dir))
        let second = try bytes(try await RealESRGANEngine.enlarge(photo, scale: 4, modelDirectory: dir))
        ModelSmoke.check(Self.row, "repeat.same-answer", first == second)
        let url = try large(3_000, 2_000)
        defer { try? FileManager.default.removeItem(at: url) }
        let picture = try TripoSplatImage.readImage(url)
        let task = Task { try await RealESRGANEngine.enlarge(picture, scale: 4, modelDirectory: dir) }
        try await Task.sleep(for: .milliseconds(700))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(1.5), "\(waited)")
        try await Task.sleep(for: .seconds(20))
        // Not the process's own size: after a large picture or file macOS leaves freed blocks with the app and takes them back only when
        // another app needs them (`vmmap` calls them "Malloc Large (empty)").
        let used = Int(mstats().bytes_used) >> 20
        ModelSmoke.check(Self.row, "memory.comes-back", used < 400 && Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(used) MiB in use, \(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func f_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let model = try await finished("screen", Self.kittens, scale: 4, dir: dir)
        let view = NSHostingView(rootView: RealESRGANRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 760, height: 720)
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(300))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        window.contentView = nil
        window.close()
        try ModelSmoke.artifact(Self.row, "screen.png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is it clear how to compare and save?")
    }

    // MARK: Measuring pictures

    private func bytes(_ image: CGImage, width: Int? = nil, height: Int? = nil) throws -> [UInt8] {
        let w = width ?? image.width, h = height ?? image.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        try bytes.withUnsafeMutableBytes { buffer in
            let context = try #require(CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                                 space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return bytes
    }

    /// Mean green step between neighbours across.
    private func sharpness(_ image: CGImage, width: Int, height: Int) throws -> Double {
        let values = try bytes(image, width: width, height: height)
        var sum = 0
        for y in 0 ..< height { for x in 1 ..< width { sum += abs(Int(values[(y * width + x) * 4 + 1]) - Int(values[(y * width + x - 1) * 4 + 1])) } }
        return Double(sum) / Double(height * (width - 1))
    }

    private func average(_ image: CGImage) throws -> [Double] {
        let values = try bytes(image)
        return (0 ..< 3).map { c in Double(stride(from: c, to: values.count, by: 4).reduce(0) { $0 + Int(values[$1]) }) / Double(values.count / 4) }
    }
}
