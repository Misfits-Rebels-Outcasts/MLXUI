import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// NAFNet on the real file, through the Run screen's own model and leasing stage, on photos the app ships with noise added the way a
/// camera's sensor adds it. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/NAFNet-SIDD-width64 --suite NAFNetSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(NAFNetCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct NAFNetSmokeTests {
    private static let row = "NN-1"
    private static let hfID = NAFNetCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/17-StoryFromPhoto/17-StoryFromPhoto-photo.jpg")

    private func stage(_ dir: URL) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        return LeasingStage(model: entry, config: StageConfig(), probe: NAFNetStage(modelID: entry.id) {
            try await NAFNetEngine.denoise($0, modelDirectory: dir, progress: $1)
        }, perRun: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    private func resized(_ image: CGImage, width: Int, height: Int) throws -> CGImage {
        try RealESRGANEngine.picture(Data(RealESRGANEngine.pixels(image, width: width, height: height)), width: width, height: height, clear: false)
    }

    /// A photo as a phone would take it in low light: each point of the sensor sees one colour, with noise, and the other two are filled
    /// in from its neighbours. With `amount` 0 only the filling in happens, which is what the cleaned photo is compared with.
    private func taken(_ image: CGImage, amount: Float) throws -> CGImage {
        let w = image.width, h = image.height
        let light = pow(MLXArray(try bytes(image), [h, w, 4])[0..., 0..., 0 ..< 3].asType(.float32) / 255, 2.2)
        let noise = MLXRandom.normal([h, w, 3], key: MLXRandom.key(7)) * sqrt(0.004 * light + 0.000016) * amount
        var filter: [Float] = []
        for y in 0 ..< h { for x in 0 ..< w { filter += y % 2 == 0 ? (x % 2 == 0 ? [1, 0, 0] : [0, 1, 0]) : (x % 2 == 0 ? [0, 1, 0] : [0, 0, 1]) } }
        let sensor = MLXArray(filter, [1, h, w, 3])
        let near = MLXArray([0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25] as [Float], [1, 3, 3, 1])
        let spread = concatenated([near, near, near], axis: 0)
        let filled = conv2d((light + noise)[.newAxis] * sensor, spread, padding: 1, groups: 3) / conv2d(sensor, spread, padding: 1, groups: 3)
        let colours = (pow(clip(filled, min: 0, max: 1), 1 / Float(2.2)) * 255).round().asType(.uint8)
        let solid = MLXArray.full([1, h, w, 1], values: MLXArray(UInt8(255)))
        let made = try MLXErrorGuard.read(concatenated([colours, solid], axis: -1).reshaped(-1), as: UInt8.self)
        return try RealESRGANEngine.picture(Data(made), width: w, height: h, clear: false)
    }

    /// How close two pictures are, in decibels: 3 more means half the error.
    private func closeness(_ one: CGImage, _ other: CGImage) throws -> Double {
        let a = try bytes(one), b = try bytes(other)
        var sum = 0
        for at in 0 ..< min(a.count, b.count) where at % 4 != 3 { sum += (Int(a[at]) - Int(b[at])) * (Int(a[at]) - Int(b[at])) }
        return 10 * log10(255 * 255 / max(Double(sum) / Double(a.count / 4 * 3), 1e-9))
    }

    private func save(_ image: CGImage, as name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nafnet-\(UUID().uuidString)-\(name).png")
        try #require(PNGEncoder.pngData(from: image)).write(to: url)
        return url
    }

    private func opened(_ url: URL) async -> NAFNetRunModel {
        let model = NAFNetRunModel()
        await model.choose(url)?.value
        return model
    }

    private func noisyBicycle() throws -> CGImage { try taken(resized(TripoSplatImage.readImage(Self.bicycle), width: 1_212, height: 812), amount: 1) }

    /// The published weights in PyTorch 2.7 (2026-12-26): a small pattern.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = NAFNetNetwork(weights: try loadArrays(url: dir.appendingPathComponent(NAFNetCheckpoint.weights)))
        var pattern: [Float] = []
        for i in 0 ..< 64 {
            for j in 0 ..< 96 {
                for c in 0 ..< 3 { pattern.append(Float(0.5 + 0.3 * sin(Double(i) / 9 + Double(c)) * cos(Double(j) / 7) + 0.05 * Double((i * 7 + j * 3 + c) % 5 - 2))) }
            }
        }
        let output = try MLXErrorGuard.read(try network(MLXArray(pattern, [1, 64, 96, 3])).reshaped(-1), as: Float.self)
        let expected: [Float] = [0.60604, 0.72821, 0.50822, 0.76154, 0.54313, 0.64091]
        let worst = zip([0, 1, 5_000, 9_001, 13_333, 18_431].map { output[$0] }, expected).map { abs($0 - $1) }.max() ?? 1
        let mean = output.reduce(0, +) / Float(output.count)
        ModelSmoke.check(Self.row, "reference", output.count == 18_432 && worst < 1e-3 && abs(mean - 0.525312) < 1e-4, "worst \(worst), mean \(mean)")
    }

    /// At twice their size, so that detail covers several pixels, as in a photo straight from a phone.
    @Test func b_photos() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, file) in [("bicycle", Self.bicycle), ("kittens", Self.kittens)] {
            let small = try TripoSplatImage.readImage(file), photo = try resized(small, width: small.width * 2, height: small.height * 2)
            let clean = try taken(photo, amount: 0)
            for (level, amount) in [("some", Float(1)), ("strong", 2.2)] {
                let noisy = try taken(photo, amount: amount), url = try save(noisy, as: name)
                defer { try? FileManager.default.removeItem(at: url) }
                let model = await opened(url), stage = try stage(dir)
                try await ModelSmoke.measure("\(name).\(level)") { await model.start(stage: stage)?.value }
                let result = try #require(model.cleaned, "\(model.errorText ?? "")")
                let before = try closeness(noisy, clean), after = try closeness(result, clean)
                ModelSmoke.check(Self.row, "\(name).\(level).cleaner", result.width == photo.width && result.height == photo.height && after > before + 2,
                                 String(format: "%.1f dB before, %.1f after, \(result.width) x \(result.height)", before, after))
                try ModelSmoke.artifact(Self.row, "\(name)-\(level)-before.png", data: #require(PNGEncoder.pngData(from: noisy)), judge: "The photo with noise added.")
                try ModelSmoke.artifact(Self.row, "\(name)-\(level).png", data: #require(PNGEncoder.pngData(from: result)), judge: "Is the noise gone and the detail still there?")
            }
            let kept = try closeness(try await NAFNetEngine.denoise(clean, modelDirectory: dir), clean)
            ModelSmoke.check(Self.row, "\(name).clean-photo-stays", kept > 33, String(format: "%.1f dB", kept))
        }
    }

    /// The largest photo the app opens. Memory is what this is for, so it runs three rows of squares and stops.
    @Test func c_theLargestPicture() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try save(try resized(TripoSplatImage.readImage(Self.bicycle), width: 8_192, height: 8_192), as: "large")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url), stage = try stage(dir), began = ContinuousClock.now
        try await ModelSmoke.measure("largest") {
            let task = model.start(stage: stage)
            while model.isRunning, model.progress < 0.15 { try await Task.sleep(for: .milliseconds(200)) }
            model.stop()
            await task?.value
        }
        ModelSmoke.check(Self.row, "largest", model.progress >= 0.15 && model.errorText == nil, "\(model.progress) in \(ContinuousClock.now - began) \(model.errorText ?? "")")
    }

    @Test func d_repeatsStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try noisyBicycle(), as: "repeat")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url), began = ContinuousClock.now
        await model.start(stage: stage)?.value
        let took = ContinuousClock.now - began
        let one = try bytes(try #require(model.cleaned))
        await model.start(stage: stage)?.value
        let same = try bytes(try #require(model.cleaned)) == one
        ModelSmoke.check(Self.row, "repeat.same-answer", same, "\(took) for 1,212 x 812")
        let task = model.start(stage: stage)
        try await Task.sleep(for: .milliseconds(600))
        let asked = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop", model.cleaned == nil && model.errorText == nil && ContinuousClock.now - asked < .seconds(3), "\(ContinuousClock.now - asked)")
        try await Task.sleep(for: .seconds(2))
        ModelSmoke.check(Self.row, "memory.comes-back", Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func e_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try noisyBicycle(), as: "screen")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url)
        await model.start(stage: stage)?.value
        let view = NSHostingView(rootView: NAFNetRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), stage: stage, model: model)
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
                                judge: "Is it clear what the model does and doesn't do?")
    }

    /// Read Image, `Denoise Photo`, Save Image, through the executor.
    @Test func f_theDenoisePhotoRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("denoise-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        let photo = try noisyBicycle()
        try #require(PNGEncoder.pngData(from: photo)).write(to: flow.appendingPathComponent("photo.png"))
        let real = RealExecutor(workspace: workspace, flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, config in
            LeasingStage(model: model, config: config, probe: NAFNetStage(modelID: model.id) {
                try await NAFNetEngine.denoise($0, modelDirectory: dir, progress: $1)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.png\n2. Denoise Photo   NAFNet\n3. Save Image   clean.png\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let after = try TripoSplatImage.readImage(flow.appendingPathComponent("clean.png"))
        let same = try bytes(after) == bytes(try await NAFNetEngine.denoise(photo, modelDirectory: dir))
        ModelSmoke.check(Self.row, "row.same-as-run-screen", same, "\(after.width) x \(after.height)")
    }
}
