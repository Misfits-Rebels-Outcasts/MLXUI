import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
import WebKit
@testable import MLXUIKit

/// Unlimited-SVG on the real files, through the Run screen's own model and leasing stage. A diagram is drawn here; more pictures come from
/// `MLXUI_SMOKE_PICTURES`, a folder of PNG files (names starting with `cat` are run as photos). Run with:
///
///     bash RSI/evals/model-smoke.sh run dennny123/Unlimited-SVG-mlx-8bit --suite SVGSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(SVGCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct SVGSmokeTests {
    private static let row = "SV-1"
    private static let hfID = SVGCheckpoint.repository

    private func finished(_ name: String, _ url: URL, kind: SVGRunModel.Picture = .drawing, dir: URL) async throws -> SVGRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let model = SVGRunModel { variety in
            LeasingStage(model: entry, config: StageConfig(), probe: SVGStage(modelID: entry.id, variety: variety) {
                try await SVGEngine.draw($0, variety: $1, modelDirectory: dir, progress: $2)
            }, perRun: true)
        }
        model.kind = kind
        await model.choose(url)?.value
        try await ModelSmoke.measure(name) { await model.start()?.value }
        return model
    }

    /// Three boxes with a word in each and arrows between them.
    private func diagram() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("svg-diagram.png")
        let view = HStack(spacing: 24) {
            ForEach(Array(["Read", "Check", "Save"].enumerated()), id: \.offset) { index, word in
                if index > 0 { Image(systemName: "arrow.right").font(.system(size: 40, weight: .bold)) }
                Text(word).font(.system(size: 34, weight: .medium)).frame(width: 150, height: 90)
                    .background([Color.yellow, .green, .orange][index]).border(.black, width: 3)
            }
        }
        .foregroundStyle(.black).padding(40).background(.white)
        let image = try #require(ImageRenderer(content: view).cgImage)
        try #require(PNGEncoder.pngData(from: image)).write(to: url)
        return url
    }

    /// What the Run screen's page shows.
    private func rendered(_ svg: String, width: Int, height: Int) async throws -> Data {
        let view = SVGPicture.makeView()
        view.frame = NSRect(x: 0, y: 0, width: width, height: height)
        view.loadHTMLString(SVGPicture.page(svg), baseURL: nil)
        try await Task.sleep(for: .seconds(1))
        let image = try await view.takeSnapshot(configuration: nil)
        let tiff = try #require(image.tiffRepresentation), bitmap = try #require(NSBitmapImageRep(data: tiff))
        return try #require(bitmap.representation(using: .png, properties: [:]))
    }

    /// mlx-vlm's own picture encoder with the same weights in 32-bit floats (2026-12-25), on a made-up pattern.
    @Test func a0_seesLikeTheOriginal() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = try SVGNetwork(weights: loadArrays(url: dir.appendingPathComponent(SVGCheckpoint.weights)))
        let places = MLXArray(0 ..< SVGNetwork.side).asType(.float32), down = cos(places * 0.013).reshaped(-1, 1)
        let pattern = stacked((1 ... 3).map { sin(places * 0.01 * Float($0)).reshaped(1, -1) * down }, axis: -1)[.newAxis]
        let features = try network.features(pattern).asType(.float32)
        #expect(features.shape == [SVGNetwork.imageTokens, 1_280])
        let expected: [(row: Int, norm: Float, values: [Float])] = [
            (0, 10.2644, [-0.0439, -0.3389, -0.2007, -0.2174]), (31, 9.0351, [0.3013, -0.0805, -0.3459, -0.2377]),
            (500, 6.157, [0.0345, -0.1893, -0.0456, 0.1511]), (1_023, 5.2731, [0.1669, -0.1451, 0.165, -0.0812]),
        ]
        var worst: Float = 0, worstNorm: Float = 0
        for (row, norm, values) in expected {
            // Every 32 there is a line end in between.
            let found = try MLXErrorGuard.read(features[row + row / 32], as: Float.self)
            for (column, value) in zip([0, 100, 640, 1_279], values) { worst = max(worst, abs(found[column] - value)) }
            worstNorm = max(worstNorm, abs(found.map { $0 * $0 }.reduce(0, +).squareRoot() / norm - 1))
        }
        // The app and the publisher use 16-bit floats, which move these by a few hundredths.
        ModelSmoke.check(Self.row, "reference", worst < 0.06 && worstNorm < 0.03, "worst \(worst), length \(worstNorm)")
        if let path = ProcessInfo.processInfo.environment["MLXUI_SVG_DUMP"] {
            try MLXErrorGuard.read(features.reshaped(-1), as: Float.self).withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
        }
    }

    @Test func a_aDiagram() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try diagram()
        defer { try? FileManager.default.removeItem(at: url) }
        let model = try await finished("diagram", url, dir: dir)
        let svg = try #require(model.svg, "\(model.errorText ?? "")")
        try ModelSmoke.artifact(Self.row, "diagram.svg", data: Data(svg.utf8), judge: "Editable shapes and words?")
        try ModelSmoke.artifact(Self.row, "diagram-original.png", data: Data(contentsOf: url), judge: "The original.")
        try ModelSmoke.artifact(Self.row, "diagram.png", data: try await rendered(svg, width: 800, height: 300), judge: "The same as the original?")
        for word in ["Read", "Check", "Save"] { ModelSmoke.check(Self.row, "diagram.\(word)", svg.contains(word)) }
        let again = try await finished("diagram.again", url, dir: dir)
        ModelSmoke.check(Self.row, "repeat.same-answer", again.svg == svg)
    }

    @Test func b_pictures() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let folder = try #require(ProcessInfo.processInfo.environment["MLXUI_SMOKE_PICTURES"], "set MLXUI_SMOKE_PICTURES")
        let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: folder), includingPropertiesForKeys: nil)
        for url in files.filter({ $0.pathExtension == "png" }).sorted(by: { $0.path < $1.path }) {
            let name = url.deletingPathExtension().lastPathComponent
            let model = try await finished(name, url, kind: name.hasPrefix("cat") ? .photo : .drawing, dir: dir)
            ModelSmoke.check(Self.row, "\(name).finished", model.svg != nil, model.errorText ?? "\(model.svg?.count ?? 0) characters")
            guard let svg = model.svg, let photo = model.photo else { continue }
            try ModelSmoke.artifact(Self.row, "\(name).svg", data: Data(svg.utf8), judge: "Opens in a drawing app?")
            try ModelSmoke.artifact(Self.row, "\(name).png", data: try await rendered(svg, width: photo.width, height: photo.height), judge: "Like the original?")
        }
    }

    @Test func c_stopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try diagram()
        defer { try? FileManager.default.removeItem(at: url) }
        let picture = try TripoSplatImage.readImage(url)
        await #expect(throws: SVGError.unfinished) { try await SVGEngine.draw(picture, variety: 0, modelDirectory: dir, maxTokens: 40) }
        let task = Task { try await SVGEngine.draw(picture, variety: 0, modelDirectory: dir) }
        try await Task.sleep(for: .seconds(4))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(10), "\(waited)")
        try await Task.sleep(for: .seconds(15))
        // Not the process's own size: after a large picture or file macOS leaves freed blocks with the app and takes them back only when
        // another app needs them (`vmmap` calls them "Malloc Large (empty)").
        // Nor macOS's own cache of drawn pictures, which it empties by itself.
        var pictures = malloc_statistics_t()
        malloc_zone_statistics(malloc_default_purgeable_zone(), &pictures)
        let used = (Int(mstats().bytes_used) - Int(pictures.size_in_use)) >> 20
        ModelSmoke.check(Self.row, "memory.comes-back", used < 400 && Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(used) MiB in use, \(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func d_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = try diagram()
        defer { try? FileManager.default.removeItem(at: url) }
        let model = try await finished("screen", url, dir: dir)
        let view = NSHostingView(rootView: SVGRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 860, height: 640)
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .seconds(1))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        window.contentView = nil
        window.close()
        try ModelSmoke.artifact(Self.row, "screen.png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is it clear how to compare and save?")
    }

    /// Read Image, `Vectorize Image`, Save File, through the executor, against what the Run screen makes of the same diagram.
    @Test func e_theVectorizeImageRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("vectorize-smoke-\(UUID().uuidString)")
        let url = try diagram()
        defer { for file in [url, base] { try? FileManager.default.removeItem(at: file) } }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "diagram")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: url, to: flow.appendingPathComponent("diagram.png"))
        let real = RealExecutor(workspace: workspace, flowID: "diagram", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, _ in
            SVGStage(modelID: model.id, variety: 0) { try await SVGEngine.draw($0, variety: $1, modelDirectory: dir, progress: $2) }
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   diagram.png\n2. Vectorize Image   Unlimited-SVG (8-bit)\n3. Save File   to=\"diagram.svg\"\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let saved = try String(contentsOf: flow.appendingPathComponent("diagram.svg"), encoding: .utf8)
        let screen = try await finished("row-screen", url, dir: dir)
        ModelSmoke.check(Self.row, "row.same-as-screen", saved == screen.svg, "\(saved.count) and \(screen.svg?.count ?? 0) characters")
        for word in ["Read", "Check", "Save"] { ModelSmoke.check(Self.row, "row.\(word)", saved.contains(word)) }
        try ModelSmoke.artifact(Self.row, "row.svg", data: Data(saved.utf8), judge: "Editable shapes and words?")
        try ModelSmoke.artifact(Self.row, "row.png", data: try await rendered(saved, width: 800, height: 300), judge: "The same as the original?")
    }
}
