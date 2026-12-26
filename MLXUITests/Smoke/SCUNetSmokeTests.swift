import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// SCUNet on the real file, through the Run screen's own model and leasing stage, on photos the app ships with noise added the way a
/// camera's sensor adds it. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/SCUNet-color-real-psnr-fp32 --suite SCUNetSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(SCUNetCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct SCUNetSmokeTests {
    private static let row = "SU-1"
    private static let hfID = SCUNetCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/17-StoryFromPhoto/17-StoryFromPhoto-photo.jpg")

    private func stage(_ dir: URL) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        return LeasingStage(model: entry, config: StageConfig(), probe: SCUNetStage(modelID: entry.id) {
            try await SCUNetEngine.denoise($0, modelDirectory: dir, progress: $1)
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
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("scunet-\(UUID().uuidString)-\(name).png")
        try #require(PNGEncoder.pngData(from: image)).write(to: url)
        return url
    }

    private func opened(_ url: URL) async -> SCUNetRunModel {
        let model = SCUNetRunModel()
        await model.choose(url)?.value
        return model
    }

    private func noisyBicycle() throws -> CGImage { try taken(resized(TripoSplatImage.readImage(Self.bicycle), width: 1_212, height: 812), amount: 1) }

    /// The published weights in PyTorch 2.7 (2026-12-26): a small pattern.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = SCUNetNetwork(weights: try loadArrays(url: dir.appendingPathComponent(SCUNetCheckpoint.weights)))
        var pattern: [Float] = []
        for i in 0 ..< 64 {
            for j in 0 ..< 128 {
                for c in 0 ..< 3 { pattern.append(Float(0.5 + 0.3 * sin(Double(i) / 9 + Double(c)) * cos(Double(j) / 7) + 0.05 * Double((i * 7 + j * 3 + c) % 5 - 2))) }
            }
        }
        let output = try MLXErrorGuard.read(try network(MLXArray(pattern, [1, 64, 128, 3])).reshaped(-1), as: Float.self)
        let expected: [Float] = [0.49707, 0.75263, 0.38222, 0.51538, 0.23433, 0.62701]
        let worst = zip([0, 1, 5_000, 9_001, 13_333, 24_575].map { output[$0] }, expected).map { abs($0 - $1) }.max() ?? 1
        let mean = output.reduce(0, +) / Float(output.count)
        ModelSmoke.check(Self.row, "reference", output.count == 24_576 && worst < 1e-3 && abs(mean - 0.505145) < 1e-4, "worst \(worst), mean \(mean)")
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
            let kept = try closeness(try await SCUNetEngine.denoise(clean, modelDirectory: dir), clean)
            ModelSmoke.check(Self.row, "\(name).clean-photo-stays", kept > 33, String(format: "%.1f dB", kept))
        }
    }

    /// Real photos from a camera, the same scene with much and with little noise (Natural Image Noise Dataset, CC BY 4.0), from the
    /// folder `MLXUI_TEST_NOISE_DIR` names. The numbers are for the middle 512 x 512, brightness matched, as measured in PyTorch.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXUI_TEST_NOISE_DIR"] != nil, "needs MLXUI_TEST_NOISE_DIR"))
    func b2_realPhotos() async throws {
        let folder = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["MLXUI_TEST_NOISE_DIR"]))
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let expected = [("sevenbicycles", "1600", 31.96, 35.14), ("sevenbicycles", "6400", 27.29, 33.76), ("gnome", "6400", 23.52, 25.77),
                        ("books", "1600", 34.33, 36.86), ("books", "6400", 29.32, 35.88)]
        for (scene, iso, before, after) in expected {
            let calm = try middle(TripoSplatImage.readImage(folder.appendingPathComponent("\(scene)-ISO200.jpg")))
            let model = await opened(folder.appendingPathComponent("\(scene)-ISO\(iso).jpg")), began = ContinuousClock.now
            try await ModelSmoke.measure("\(scene).\(iso)") { await model.start(stage: stage)?.value }
            let took = ContinuousClock.now - began
            let photo = try #require(model.photo), result = try #require(model.cleaned, "\(model.errorText ?? "")")
            let was = try matched(middle(photo), calm), now = try matched(middle(result), calm)
            ModelSmoke.check(Self.row, "\(scene).\(iso).real", abs(was - before) < 0.3 && abs(now - after) < 0.5 && result.width == photo.width,
                             String(format: "%.2f dB before, %.2f after (PyTorch %.2f), ", was, now, after) + "\(result.width) x \(result.height) in \(took)")
            try ModelSmoke.artifact(Self.row, "\(scene)-\(iso).png", data: #require(PNGEncoder.pngData(from: middle(result))), judge: "Is the noise gone and the detail still there?")
        }
    }

    private func middle(_ image: CGImage) throws -> CGImage {
        try #require(image.cropping(to: CGRect(x: image.width / 2 - 256, y: image.height / 2 - 256, width: 512, height: 512)))
    }

    /// `closeness`, after giving each colour of `one` the brightness and contrast of `other`.
    private func matched(_ one: CGImage, _ other: CGImage) throws -> Double {
        let a = try bytes(one), b = try bytes(other), count = Double(a.count / 4)
        var sum = 0.0
        for c in 0 ..< 3 {
            var x = 0.0, y = 0.0, xx = 0.0, xy = 0.0, yy = 0.0
            for at in stride(from: c, to: a.count, by: 4) {
                let p = Double(a[at]), q = Double(b[at])
                x += p; y += q; xx += p * p; xy += p * q; yy += q * q
            }
            let spread = xx - x * x / count, shared = xy - x * y / count
            sum += (yy - y * y / count) - shared * shared / max(spread, 1e-9)
        }
        return 10 * log10(255 * 255 / (sum / (count * 3)))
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
        let view = NSHostingView(rootView: SCUNetRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), stage: stage, model: model)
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
            LeasingStage(model: model, config: config, probe: SCUNetStage(modelID: model.id) {
                try await SCUNetEngine.denoise($0, modelDirectory: dir, progress: $1)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.png\n2. Denoise Photo   SCUNet\n3. Save Image   clean.png\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let after = try TripoSplatImage.readImage(flow.appendingPathComponent("clean.png"))
        let same = try bytes(after) == bytes(try await SCUNetEngine.denoise(photo, modelDirectory: dir))
        ModelSmoke.check(Self.row, "row.same-as-run-screen", same, "\(after.width) x \(after.height)")
    }
}
