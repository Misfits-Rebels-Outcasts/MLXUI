import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// BiRefNet on the real file, through the Run screen's own model and leasing stage, on photos the app ships. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/BiRefNet-fp16 --suite BiRefNetSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(BiRefNetCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct BiRefNetSmokeTests {
    private static let row = "BR-1"
    private static let hfID = BiRefNetCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let cats = resources.appendingPathComponent("BasicGallery/6-CutOutSubject/6-CutOutSubject-photo.jpg")

    private func finished(_ name: String, _ url: URL, dir: URL) async throws -> BiRefNetRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let probe = BiRefNetStage(modelID: entry.id) { try await BiRefNetEngine.cutOut($0, modelDirectory: dir) }
        let model = BiRefNetRunModel()
        await model.choose(url)?.value
        try await ModelSmoke.measure(name) {
            await model.start(stage: LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true))?.value
        }
        return model
    }

    /// How see-through each pixel is, from the top left.
    private func alpha(_ image: CGImage) throws -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: image.width * image.height * 4)
        try bytes.withUnsafeMutableBytes { buffer in
            let context = try #require(CGContext(data: buffer.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                                                 bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                                 bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        return stride(from: 3, to: bytes.count, by: 4).map { bytes[$0] }
    }

    @Test func a_cutsOutABicycleAndCats() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, url, share) in [("bicycle", Self.bicycle, 0.03 ... 0.25), ("cats", Self.cats, 0.2 ... 0.5)] {
            let model = try await finished(name, url, dir: dir)
            let cut = try #require(model.cutOut, "\(model.errorText ?? "")"), photo = try #require(model.photo)
            ModelSmoke.check(Self.row, "\(name).size", cut.width == photo.width && cut.height == photo.height, "\(cut.width) x \(cut.height)")
            let values = try alpha(cut)
            let kept = Double(values.filter { $0 > 127 }.count) / Double(values.count)
            ModelSmoke.check(Self.row, "\(name).kept", share.contains(kept), String(format: "%.1f %% of the photo", kept * 100))
            let corners = [0, cut.width - 1, values.count - cut.width, values.count - 1].map { values[$0] }
            ModelSmoke.check(Self.row, "\(name).corners-clear", corners.allSatisfy { $0 < 8 }, "\(corners)")
            try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(PNGEncoder.pngData(from: cut)),
                                    judge: "Is the subject complete, with clean fine edges?")
        }
    }

    /// The largest photo it reads: 8,192 by 8,192. Memory is what this is for.
    @Test func b_theLargestPhoto() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("birefnet-largest.jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        try autoreleasepool {
            let context = try #require(CGContext(data: nil, width: 8_192, height: 8_192, bitsPerComponent: 8, bytesPerRow: 0,
                                                 space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.setFillColor(CGColor(gray: 0.8, alpha: 1)); context.fill(CGRect(x: 0, y: 0, width: 8_192, height: 8_192))
            context.setFillColor(CGColor(red: 0.7, green: 0.1, blue: 0.1, alpha: 1)); context.fillEllipse(in: CGRect(x: 2_600, y: 2_600, width: 3_000, height: 3_000))
            let image = try #require(context.makeImage())
            let data = try #require(NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [:]))
            try data.write(to: url)
        }
        let model = try await finished("largest", url, dir: dir)
        ModelSmoke.check(Self.row, "largest.size", model.cutOut?.width == 8_192 && model.cutOut?.height == 8_192, model.errorText ?? "")
    }

    @Test func c_sameAnswerTwiceAndStops() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let image = try TripoSplatImage.readImage(Self.bicycle)
        let first = try alpha(try await BiRefNetEngine.cutOut(image, modelDirectory: dir))
        let second = try alpha(try await BiRefNetEngine.cutOut(image, modelDirectory: dir))
        ModelSmoke.check(Self.row, "repeat.same-answer", first == second)
        let task = Task { try await BiRefNetEngine.cutOut(image, modelDirectory: dir) }
        try await Task.sleep(for: .milliseconds(700))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(1.5), "\(waited)")
    }

    /// The system takes freed graphics memory back late, so readings straight after a run swing by gigabytes. After a wait they
    /// don't: ten leaked copies of the weights alone would be 4 GB.
    @Test func e_memoryComesBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let image = try TripoSplatImage.readImage(Self.bicycle)
        for _ in 0 ..< 10 { _ = try await BiRefNetEngine.cutOut(image, modelDirectory: dir) }
        let atOnce = Int(ModelSmoke.physMiB())
        ModelSmoke.check(Self.row, "memory.nothing-held", Memory.activeMemory < 10_000_000, "\(Memory.activeMemory) bytes")
        try await Task.sleep(for: .seconds(20))
        let later = Int(ModelSmoke.physMiB())
        ModelSmoke.check(Self.row, "memory.comes-back", later < 1_500, "ten runs: \(atOnce) MiB at once, \(later) MiB 20 s later")
    }

    @Test func d_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let model = try await finished("screen", Self.bicycle, dir: dir)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let view = NSHostingView(rootView: BiRefNetRunView(entry: entry, stage: BiRefNetStage(modelID: entry.id), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 760, height: 620)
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
                                judge: "Is it clear what was cut out and how to save it?")
    }
}
