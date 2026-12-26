import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// Florence-2 on the real files, through the Run screen's own model and leasing stage, on photos the app ships. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/Florence-2-base-ft-bf16 --suite Florence2SmokeTests
///
/// `TEST_RUNNER_MLXUI_SMOKE_PHOTOS` names a folder with more photos to look at; their boxes are only drawn, not checked.
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(Florence2Checkpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct Florence2SmokeTests {
    private static let row = "FL-1"
    private static let hfID = Florence2Checkpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/17-StoryFromPhoto/17-StoryFromPhoto-photo.jpg")

    private func stage(_ dir: URL) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        return LeasingStage(model: entry, config: StageConfig(), probe: Florence2Stage(modelID: entry.id) {
            try await Florence2Engine.detect($0, modelDirectory: dir, progress: $1)
        }, perRun: true)
    }

    private func resized(_ image: CGImage, width: Int, height: Int) throws -> CGImage {
        try RealESRGANEngine.picture(Data(RealESRGANEngine.pixels(image, width: width, height: height)), width: width, height: height, clear: false)
    }

    private func save(_ image: CGImage, as name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("smoke-\(UUID().uuidString)-\(name).png")
        try #require(PNGEncoder.pngData(from: image)).write(to: url)
        return url
    }

    private func opened(_ url: URL) async -> Florence2RunModel {
        let model = Florence2RunModel()
        await model.choose(url)?.value
        return model
    }

    private func pattern(height: Int, width: Int) -> [Float] {
        var values: [Float] = []
        for i in 0 ..< height {
            for j in 0 ..< width {
                for c in 0 ..< 3 {
                    let wave = sin(Double(i) / 19 + Double(c)) * cos(Double(j) / 13)
                    let step = Double((i * 7 + j * 3 + c) % 5 - 2)
                    values.append(Float(0.5 + 0.3 * wave + 0.05 * step))
                }
            }
        }
        return values
    }

    /// The published weights in PyTorch 2.7 (2026-12-26): a pattern in place of a photo, then what the photo and the question say together.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = Florence2Network(weights: try loadArrays(url: dir.appendingPathComponent(Florence2Checkpoint.weights)).mapValues { $0.asType(.float32) })
        let seen = try network.see(MLXArray(pattern(height: 768, width: 768), [1, 768, 768, 3]) * 2 - 1)
        let read = try network.read(picture: seen, question: Florence2Engine.question)
        let a = try MLXErrorGuard.read(seen.reshaped(-1), as: Float.self), b = try MLXErrorGuard.read(read.reshaped(-1), as: Float.self)
        func worst(_ values: [Float], _ places: [(Int, Int)], _ expected: [Float]) -> Float {
            zip(places.map { values[$0.0 * 768 + $0.1] }, expected).map { abs($0 - $1) }.max() ?? 1
        }
        let one = worst(a, [(0, 0), (1, 5), (300, 100), (576, 767)], [-0.8191, -0.5455, 0.0455, -1.0294])
        let two = worst(b, [(0, 0), (300, 9), (589, 767)], [0.1554, 0.0627, 1.6016])
        ModelSmoke.check(Self.row, "reference", a.count == 577 * 768 && b.count == 590 * 768 && one < 2e-3 && two < 5e-3, "worst \(one) and \(two)")
        let words = try Florence2Words(contentsOf: dir.appendingPathComponent(Florence2Checkpoint.tokenizer)).text(Array(Florence2Engine.question.dropFirst().dropLast()))
        ModelSmoke.check(Self.row, "question", words == "Locate the objects with category name in the image.", words)
    }

    /// The boxes PyTorch finds with the same weights.
    @Test func b_photos() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let expected: [(String, URL, [DetectedObject])] = [
            ("kittens", Self.kittens, [DetectedObject(label: "cat", left: 235, top: 91, right: 634, bottom: 316), DetectedObject(label: "cat", left: 28, top: 56, right: 261, bottom: 387),
                                       DetectedObject(label: "picnic basket", left: 191, top: 200, right: 640, bottom: 394)]),
            ("bicycle", Self.bicycle, [DetectedObject(label: "bicycle", left: 96, top: 83, right: 526, bottom: 353)]),
        ]
        for (name, file, objects) in expected {
            let model = await opened(file), stage = try stage(dir)
            try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
            let found = model.objects ?? []
            let isClose = found.map(\.label) == objects.map(\.label) && zip(found, objects).allSatisfy {
                max(abs($0.left - $1.left), abs($0.top - $1.top), abs($0.right - $1.right), abs($0.bottom - $1.bottom)) <= 4
            }
            ModelSmoke.check(Self.row, "\(name).same-boxes", isClose, "\(model.errorText ?? "") \(DetectedObjects.csv(found).replacingOccurrences(of: "\n", with: " / "))")
        }
        guard let folder = ModelSmoke.value("MLXUI_SMOKE_PHOTOS") else { return }
        for file in try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: folder), includingPropertiesForKeys: nil) where file.pathExtension == "jpg" {
            let model = await opened(file), stage = try stage(dir), name = file.deletingPathExtension().lastPathComponent
            await model.start(stage: stage)?.value
            ModelSmoke.info(Self.row, name, "\(model.errorText ?? "") \(DetectedObjects.summary(model.objects ?? []))")
            try await picture(of: model, stage: stage, name: name)
        }
    }

    @Test func c_oddPictures() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let gray = try RealESRGANEngine.picture(Data([UInt8](repeating: 128, count: 300 * 200 * 4)), width: 300, height: 200, clear: false)
        let cat = try TripoSplatImage.readImage(Self.kittens)
        for (name, image) in [("gray", gray), ("tiny", try resized(cat, width: 2, height: 2)), ("strip", try resized(cat, width: 4_000, height: 20)), ("largest", try resized(cat, width: 8_192, height: 8_192))] {
            let url = try save(image, as: name)
            defer { try? FileManager.default.removeItem(at: url) }
            let model = await opened(url), stage = try stage(dir)
            try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
            let inside = (model.objects ?? []).allSatisfy { $0.left >= 0 && $0.top >= 0 && $0.right <= image.width && $0.bottom <= image.height }
            ModelSmoke.check(Self.row, "\(name).answers", model.objects != nil && inside, "\(model.errorText ?? "") \(DetectedObjects.summary(model.objects ?? []))")
        }
    }

    @Test func d_repeatsStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try TripoSplatImage.readImage(Self.kittens), as: "repeat")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url), began = ContinuousClock.now
        await model.start(stage: stage)?.value
        let took = ContinuousClock.now - began
        let one = try #require(model.objects)
        await model.start(stage: stage)?.value
        let same = try #require(model.objects) == one
        ModelSmoke.check(Self.row, "repeat.same-answer", same, "\(took) for a photo")
        let task = model.start(stage: stage)
        try await Task.sleep(for: .milliseconds(300))
        let asked = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop", model.objects == nil && model.errorText == nil && ContinuousClock.now - asked < .seconds(3), "\(ContinuousClock.now - asked)")
        try await Task.sleep(for: .seconds(2))
        ModelSmoke.check(Self.row, "memory.comes-back", Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func e_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir), model = await opened(Self.kittens)
        await model.start(stage: stage)?.value
        try await picture(of: model, stage: stage, name: "screen")
    }

    private func picture(of model: Florence2RunModel, stage: any PipelineStage, name: String) async throws {
        let view = NSHostingView(rootView: Florence2RunView(entry: try ModelSmoke.catalogEntry(Self.hfID), stage: stage, model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 760, height: 640)
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(300))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        window.contentView = nil
        window.close()
        try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Do the boxes sit on the things they name?")
    }

    /// Read Image, `Detect Objects`, Table to Text, Save Text, through the executor.
    @Test func f_theDetectObjectsRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("detect-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: Self.kittens, to: flow.appendingPathComponent("photo.jpg"))
        let real = RealExecutor(workspace: workspace, flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, config in
            LeasingStage(model: model, config: config, probe: Florence2Stage(modelID: model.id) {
                try await Florence2Engine.detect($0, modelDirectory: dir, progress: $1)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Detect Objects   Florence-2 Base\n3. Table to Text   format=csv\n4. Save Text   list.csv\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let list = try String(contentsOf: flow.appendingPathComponent("list.csv"), encoding: .utf8)
        ModelSmoke.check(Self.row, "row.list", list.hasPrefix("object,left,top,right,bottom") && list.contains("picnic basket,"), list.replacingOccurrences(of: "\n", with: " / "))
    }
}
