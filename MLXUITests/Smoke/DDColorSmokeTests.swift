import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// DDColor on the real file, through the Run screen's own model and leasing stage, on gray versions of photos the app ships. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/DDColor-modelscope-fp16 --suite DDColorSmokeTests
///
/// `TEST_RUNNER_MLXUI_TEST_DDCOLOR_PHOTOS` may name a folder of old photos to colour as well.
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(DDColorCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct DDColorSmokeTests {
    private static let row = "DC-1"
    private static let hfID = DDColorCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/17-StoryFromPhoto/17-StoryFromPhoto-photo.jpg")

    private func stage(_ dir: URL) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        return LeasingStage(model: entry, config: StageConfig(), probe: DDColorStage(modelID: entry.id) {
            try await DDColorEngine.colorize($0, modelDirectory: dir, progress: $1)
        }, perRun: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    /// The photo without its colours.
    private func gray(_ url: URL) throws -> CGImage {
        try DDColorEngine.paint(TripoSplatImage.readImage(url), MLXArray.zeros([1, 1, 2]))
    }

    private func save(_ image: CGImage, as name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ddcolor-\(UUID().uuidString)-\(name).png")
        try #require(PNGEncoder.pngData(from: image)).write(to: url)
        return url
    }

    private func opened(_ url: URL) async -> DDColorRunModel {
        let model = DDColorRunModel()
        await model.choose(url)?.value
        return model
    }

    /// The published weights in PyTorch 2.7 (2026-12-26): a small pattern.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = DDColorNetwork(weights: try loadArrays(url: dir.appendingPathComponent(DDColorCheckpoint.weights)).mapValues { $0.asType(.float32) })
        var pattern: [Float] = []
        for i in 0 ..< 64 { for j in 0 ..< 64 { pattern.append(Float((i * 5 + j * 3) % 64) / 63) } }
        let output = try MLXErrorGuard.read(try network(MLXArray(pattern, [1, 64, 64, 1])).reshaped(-1), as: Float.self)
        var picked: [Float] = []
        for pixel in [0, 20 * 64 + 41, 63 * 64 + 63] { picked += output[pixel * 2 ..< pixel * 2 + 2] }
        let expected: [Float] = [-0.1885, 0.9315, -0.6449, -0.4118, 0.3987, 1.6101]
        let worst = zip(picked, expected).map { abs($0 - $1) }.max() ?? 1
        let mean = output.reduce(0, +) / Float(output.count)
        ModelSmoke.check(Self.row, "reference", output.count == 8_192 && worst < 2e-3 && abs(mean + 0.302874) < 1e-3, "worst \(worst), mean \(mean)")
    }

    /// The bicycle coloured by PyTorch: average colours of 15 parts of the photo.
    @Test func b_sameColoursAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let result = try await DDColorEngine.colorize(TripoSplatImage.readImage(Self.bicycle), modelDirectory: dir)
        let small = try RealESRGANEngine.pixels(result, width: 640, height: 426)
        let expected: [[Double]] =
            [[234.46, 213.19, 191.03], [224.95, 204.81, 184.47], [224.32, 207.0, 189.83], [217.61, 200.45, 183.51], [228.58, 212.31, 195.82],
             [223.15, 215.41, 187.53], [174.56, 156.3, 126.33], [185.22, 158.15, 136.84], [186.57, 161.33, 141.94], [212.88, 206.39, 183.8],
             [198.9, 191.43, 170.27], [166.48, 164.09, 142.61], [176.33, 171.21, 151.82], [198.7, 192.63, 170.31], [204.1, 198.92, 172.75]]
        var worst = 0.0
        for (cell, colours) in expected.enumerated() {
            for c in 0 ..< 3 {
                var sum = 0
                for y in cell / 5 * 142 ..< cell / 5 * 142 + 142 { for x in cell % 5 * 128 ..< cell % 5 * 128 + 128 { sum += Int(small[(y * 640 + x) * 4 + c]) } }
                worst = max(worst, abs(Double(sum) / 18_176 - colours[c]))
            }
        }
        ModelSmoke.check(Self.row, "bicycle.same-as-pytorch", worst < 5, String(format: "largest difference %.2f of 255", worst))
    }

    @Test func c_photos() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        var photos = [(name: "bicycle", image: try gray(Self.bicycle)), (name: "kittens", image: try gray(Self.kittens))]
        if let folder = ProcessInfo.processInfo.environment["MLXUI_TEST_DDCOLOR_PHOTOS"] {
            let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: folder), includingPropertiesForKeys: nil)
            for (index, file) in files.sorted(by: { $0.path < $1.path }).enumerated() where ["jpg", "jpeg", "png"].contains(file.pathExtension.lowercased()) {
                photos.append((name: "old-\(index + 1)", image: try TripoSplatImage.readImage(file)))
            }
        }
        for (name, image) in photos {
            let url = try save(image, as: name)
            defer { try? FileManager.default.removeItem(at: url) }
            let model = await opened(url)
            let stage = try stage(dir)
            try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
            let result = try #require(model.colored, "\(model.errorText ?? "")")
            ModelSmoke.check(Self.row, "\(name).size", result.width == image.width && result.height == image.height, "\(result.width) x \(result.height)")
            // Its light and dark stay: compared after taking the colours out again.
            let old = try bytes(try DDColorEngine.paint(image, MLXArray.zeros([1, 1, 2]))), new = try bytes(try DDColorEngine.paint(result, MLXArray.zeros([1, 1, 2])))
            var off = 0
            for at in stride(from: 0, to: old.count, by: 4) { off += abs(Int(old[at]) - Int(new[at])) }
            off = off * 4 / old.count
            ModelSmoke.check(Self.row, "\(name).same-light", off <= 3, "\(off) of 255 on average")
            try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(PNGEncoder.pngData(from: result)), judge: "Are the colours believable?")
        }
    }

    /// The largest photo the app opens. Memory is what this is for.
    @Test func d_theLargestPicture() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try autoreleasepool {
            let context = try #require(CGContext(data: nil, width: 8_192, height: 8_192, bitsPerComponent: 8, bytesPerRow: 0,
                                                 space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.draw(try gray(Self.bicycle), in: CGRect(x: 0, y: 0, width: 8_192, height: 8_192))
            return try save(try #require(context.makeImage()), as: "large")
        }
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url), stage = try stage(dir)
        try await ModelSmoke.measure("largest") { await model.start(stage: stage)?.value }
        ModelSmoke.check(Self.row, "largest", model.colored?.width == 8_192, model.errorText ?? "")
    }

    @Test func e_repeatsStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let model = await opened(Self.bicycle)
        await model.start(stage: stage)?.value
        let one = try bytes(try #require(model.colored))
        await model.start(stage: stage)?.value
        let same = try bytes(try #require(model.colored)) == one
        ModelSmoke.check(Self.row, "repeat.same-answer", same)
        let task = model.start(stage: stage)
        try await Task.sleep(for: .milliseconds(150))
        let asked = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop", model.colored == nil && model.errorText == nil && ContinuousClock.now - asked < .seconds(1.5), "\(ContinuousClock.now - asked)")
        try await Task.sleep(for: .seconds(2))
        ModelSmoke.check(Self.row, "memory.comes-back", Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func f_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try gray(Self.bicycle), as: "screen")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url)
        await model.start(stage: stage)?.value
        let view = NSHostingView(rootView: DDColorRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), stage: stage, model: model)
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
                                judge: "Is it clear that the colours are guesses?")
    }

    /// Read Image, `Colorize Image`, Save Image, through the executor.
    @Test func g_theColorizeImageRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("colorize-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        let photo = try gray(Self.bicycle)
        try #require(PNGEncoder.pngData(from: photo)).write(to: flow.appendingPathComponent("photo.png"))
        let real = RealExecutor(workspace: workspace, flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, config in
            LeasingStage(model: model, config: config, probe: DDColorStage(modelID: model.id) {
                try await DDColorEngine.colorize($0, modelDirectory: dir, progress: $1)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.png\n2. Colorize Image   DDColor\n3. Save Image   color.png\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let after = try TripoSplatImage.readImage(flow.appendingPathComponent("color.png"))
        let same = try bytes(after) == bytes(try await DDColorEngine.colorize(photo, modelDirectory: dir))
        ModelSmoke.check(Self.row, "row.same-as-run-screen", same, "\(after.width) x \(after.height)")
    }
}
