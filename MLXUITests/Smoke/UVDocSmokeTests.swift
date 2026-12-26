import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
import Vision
@testable import MLXUIKit

/// UVDoc on the real file, through the Run screen's own model and leasing stage, on pages of text that are bent here. Run with:
///
///     bash RSI/evals/model-smoke.sh run plaincompute/ppocr-mlx --suite UVDocSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(UVDocCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct UVDocSmokeTests {
    private static let row = "UV-1"
    private static let hfID = UVDocCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/17-StoryFromPhoto/17-StoryFromPhoto-photo.jpg")

    private func stage(_ dir: URL) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        return LeasingStage(model: entry, config: StageConfig(), probe: UVDocStage(modelID: entry.id) {
            try await UVDocEngine.flatten($0, modelDirectory: dir, progress: $1)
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

    private func opened(_ url: URL) async -> UVDocRunModel {
        let model = UVDocRunModel()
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

    private static let texts = [
        "en": "The morning train to the coast was late again, so the passengers waited under the glass roof and talked about the weather. A woman with a green suitcase read aloud from an old newspaper, and two children counted the pigeons on the platform. When the engine finally arrived at 10:42, the conductor apologised and promised that everybody would still reach the ferry in time.",
        "de": "Der Vertrag beginnt am 1. März 2027 und läuft über zwölf Monate. Die monatliche Miete beträgt 845,50 Euro und ist jeweils bis zum dritten Werktag zu zahlen. Der Mieter übernimmt kleinere Reparaturen in der Wohnung selbst, größere Schäden meldet er unverzüglich der Hausverwaltung. Haustiere sind nur nach schriftlicher Zustimmung erlaubt.",
        "fr": "La bibliothèque ouvre ses portes tous les jours de neuf heures à dix-huit heures, sauf le lundi. Les lecteurs peuvent emprunter jusqu'à six livres pour une durée de trois semaines. Les journaux et les revues se lisent sur place, dans la grande salle du premier étage.",
    ]

    /// A printed page.
    private func page(_ text: String) throws -> CGImage {
        let w = 1_240, h = 1_754
        let bitmap = try #require(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                                                   isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: w * 4, bitsPerPixel: 32))
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        NSColor(white: 0.97, alpha: 1).setFill()
        NSRect(x: 0, y: 0, width: w, height: h).fill()
        let lines = NSMutableParagraphStyle()
        lines.lineSpacing = 10
        ("\(text)\n\n\(text)" as NSString).draw(in: NSRect(x: 110, y: 110, width: w - 220, height: h - 220),
            withAttributes: [.font: NSFont(name: "Times New Roman", size: 34) ?? NSFont.systemFont(ofSize: 34), .paragraphStyle: lines, .foregroundColor: NSColor.black])
        NSGraphicsContext.restoreGraphicsState()
        return try #require(bitmap.cgImage)
    }

    /// The page as a camera would see it on a brown table: bent as near the spine of a thick book, or in waves.
    private func bent(_ image: CGImage, waves: Bool) throws -> CGImage {
        let w = image.width * 5 / 4, h = image.height * 5 / 4
        let x = broadcast(MLXArray((0 ..< w).map { Float($0) / Float(w - 1) * 2.5 - 1.25 }, [1, w]), to: [h, w])
        let y = broadcast(MLXArray((0 ..< h).map { Float($0) / Float(h - 1) * 2.5 - 1.25 }, [h, 1]), to: [h, w])
        let across: MLXArray, down: MLXArray
        if waves {
            across = x + 0.05 * sin(3 * y)
            down = y + 0.10 * sin(3.6 * x + 0.8) * (1 + 0.3 * y)
        } else {
            let from = maximum(x + 1, -0.2)
            across = x + 0.22 * exp(-3 * from)
            down = y + 0.30 * exp(-2.2 * from) * (1 - 0.3 * y) - 0.05
        }
        let photo = MLXArray(try RealESRGANEngine.pixels(image, width: image.width, height: image.height), [image.width * image.height, 4])
        let colours = UVDocEngine.sample(photo, width: image.width, height: image.height, across: ((across + 1) / 2).reshaped(-1), down: ((down + 1) / 2).reshaped(-1))
        let shade = (0.6 + 0.4 * sigmoid(4 * (x + 0.6))).reshaped(-1, 1)
        let isPage = ((abs(across) .<= 1) .&& (abs(down) .<= 1)).reshaped(-1, 1)
        let seen = which(isPage, colours * shade, MLXArray([89, 64, 46] as [Float]))
        let whole = concatenated([seen, MLXArray.full([w * h, 1], values: MLXArray(Float(255)))], axis: 1).round().asType(.uint8)
        return try RealESRGANEngine.picture(Data(try MLXErrorGuard.read(whole.reshaped(-1), as: UInt8.self)), width: w, height: h, clear: false)
    }

    /// How many of the page's words macOS's own text recognition gets wrong, in percent.
    private func wrong(_ image: CGImage, _ text: String) throws -> Double {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US", "de-DE", "fr-FR"]
        try VNImageRequestHandler(cgImage: image).perform([request])
        return missed(in: (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " "), text)
    }

    private func missed(in reading: String, _ text: String) -> Double {
        func words(_ text: String) -> [String] { text.lowercased().components(separatedBy: .alphanumerics.inverted).filter { !$0.isEmpty } }
        let wanted = words(text + " " + text), read = words(reading)
        var line = Array(0 ... read.count)
        for (i, word) in wanted.enumerated() {
            var next = [i + 1]
            for j in read.indices { next.append(min(line[j] + (word == read[j] ? 0 : 1), line[j + 1] + 1, next[j] + 1)) }
            line = next
        }
        return 100 * Double(line[read.count]) / Double(wanted.count)
    }

    /// The published weights in PyTorch 2.7 (2026-12-26): a pattern in place of a photo.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = UVDocNetwork(weights: try loadArrays(url: dir.appendingPathComponent(UVDocCheckpoint.weights)))
        let net = try network(MLXArray(pattern(height: 712, width: 488), [1, 712, 488, 3]))
        let values = try MLXErrorGuard.read(net.reshaped(-1), as: Float.self)
        let places = [(0, 0, 0), (0, 0, 1), (10, 20, 0), (30, 7, 1), (44, 30, 0), (44, 30, 1)], expected: [Float] = [-0.68514, -0.82429, 0.16995, 0.26827, 0.47845, 0.8816]
        let worst = zip(places.map { values[($0.0 * 31 + $0.1) * 2 + $0.2] }, expected).map { abs($0 - $1) }.max() ?? 1
        ModelSmoke.check(Self.row, "reference", net.shape == [1, 45, 31, 2] && worst < 1e-3, "worst \(worst), \(net.shape)")
    }

    /// What the model is for: fewer wrong words on a bent page, and none on a flat one.
    @Test func b_textIsReadBetter() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (language, text) in Self.texts.sorted(by: { $0.key < $1.key }) {
            let flat = try page(text)
            for (shape, photo) in [("flat", flat), ("book", try bent(flat, waves: false)), ("waves", try bent(flat, waves: true))] {
                let name = "\(language)-\(shape)", url = try save(photo, as: name)
                defer { try? FileManager.default.removeItem(at: url) }
                let model = await opened(url), stage = try stage(dir)
                try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
                let result = try #require(model.flattened, "\(model.errorText ?? "")")
                let before = try wrong(photo, text), after = try wrong(result, text)
                ModelSmoke.check(Self.row, "\(name).words", shape == "flat" ? after <= before + 1 : after < max(before * 0.8, 1),
                                 String(format: "%.1f%% wrong before, %.1f%% after, \(result.width) x \(result.height)", before, after))
                try ModelSmoke.artifact(Self.row, "\(name)-before.png", data: #require(PNGEncoder.pngData(from: photo)), judge: "The bent page.")
                try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(PNGEncoder.pngData(from: result)), judge: "Is the page flat, whole and in its own shape?")
            }
        }
    }

    /// The same with GLM-OCR, the `OCR` row's first model, called as that row calls it. `TEST_RUNNER_MLXUI_SMOKE_GLMOCR` names its folder.
    @Test func g_theAppsOwnOCRReadsBetter() async throws {
        guard let folder = ModelSmoke.value("MLXUI_SMOKE_GLMOCR") else { return }
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), pool = ModelContainerPool(budgetBytes: 8 << 30) { try await VLMEngine.loadContainer(directory: $0, architecture: $1) }
        func read(_ image: CGImage, _ text: String) async throws -> Double {
            missed(in: try await VLMEngine.generate(prompt: OCRSDK.ocrPrompt, image: image, modelDir: URL(fileURLWithPath: folder), maxTokens: OCRSDK.ocrMaxTokens,
                                                    sampling: OCRSDK.Sampling.settings, pool: pool), text)
        }
        var sums = (before: 0.0, after: 0.0)
        for (language, text) in Self.texts.sorted(by: { $0.key < $1.key }) {
            for (shape, waves) in [("book", false), ("waves", true)] {
                let photo = try bent(try page(text), waves: waves)
                let before = try await read(photo, text), after = try await read(try await UVDocEngine.flatten(photo, modelDirectory: dir), text)
                sums = (sums.before + before, sums.after + after)
                ModelSmoke.info(Self.row, "ocr.\(language)-\(shape)", String(format: "%.1f%% wrong before, %.1f%% after", before, after))
            }
        }
        ModelSmoke.check(Self.row, "ocr.reads-better", sums.after < sums.before, String(format: "%.1f%% wrong before, %.1f%% after, on average", sums.before / 6, sums.after / 6))
    }

    @Test func c_oddPictures() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), photo = try TripoSplatImage.readImage(Self.bicycle)
        let gray = try RealESRGANEngine.picture(Data([UInt8](repeating: 128, count: 300 * 200 * 4)), width: 300, height: 200, clear: false)
        for (name, image) in [("bicycle", photo), ("gray", gray), ("strip", try resized(photo, width: 4_000, height: 20)), ("largest", try resized(photo, width: 8_192, height: 8_192))] {
            let url = try save(image, as: name)
            defer { try? FileManager.default.removeItem(at: url) }
            let model = await opened(url), stage = try stage(dir), began = ContinuousClock.now
            try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
            // There is no page here. A picture or a plain refusal are both fine; stopping the app is not.
            let isPlain = model.flattened.map { max($0.width, $0.height) <= 8_192 } ?? (model.errorText == UVDocError.noPage.errorDescription)
            ModelSmoke.check(Self.row, "\(name).ends", isPlain, "\(model.errorText ?? "") \(model.flattened.map { "\($0.width) x \($0.height)" } ?? "") in \(ContinuousClock.now - began)")
        }
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }
    private func bentPage() throws -> CGImage { try bent(try page(Self.texts["de"] ?? ""), waves: true) }

    @Test func d_repeatsStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try bentPage(), as: "repeat")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url), began = ContinuousClock.now
        await model.start(stage: stage)?.value
        let took = ContinuousClock.now - began
        let one = try bytes(try #require(model.flattened))
        await model.start(stage: stage)?.value
        let same = try bytes(try #require(model.flattened)) == one
        ModelSmoke.check(Self.row, "repeat.same-answer", same, "\(took) for 1,550 x 2,192")
        // A page takes less than a tenth of a second, so this stops the largest photo.
        let large = try save(try resized(try bentPage(), width: 5_800, height: 8_192), as: "large")
        defer { try? FileManager.default.removeItem(at: large) }
        await model.choose(large)?.value
        let task = model.start(stage: stage)
        try await Task.sleep(for: .milliseconds(150))
        let asked = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop", model.flattened == nil && model.errorText == nil && ContinuousClock.now - asked < .seconds(3), "\(ContinuousClock.now - asked)")
        try await Task.sleep(for: .seconds(2))
        ModelSmoke.check(Self.row, "memory.comes-back", Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func e_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), stage = try stage(dir)
        let url = try save(try bentPage(), as: "screen")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = await opened(url)
        await model.start(stage: stage)?.value
        let view = NSHostingView(rootView: UVDocRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), stage: stage, model: model)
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

    /// Read Image, `Flatten Page`, Save Image, through the executor.
    @Test func f_theFlattenPageRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("flatten-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        let photo = try bentPage()
        try #require(PNGEncoder.pngData(from: photo)).write(to: flow.appendingPathComponent("photo.png"))
        let real = RealExecutor(workspace: workspace, flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, config in
            LeasingStage(model: model, config: config, probe: UVDocStage(modelID: model.id) {
                try await UVDocEngine.flatten($0, modelDirectory: dir, progress: $1)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.png\n2. Flatten Page   UVDoc\n3. Save Image   flat.png\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let after = try TripoSplatImage.readImage(flow.appendingPathComponent("flat.png"))
        let same = try bytes(after) == bytes(try await UVDocEngine.flatten(photo, modelDirectory: dir))
        ModelSmoke.check(Self.row, "row.same-as-run-screen", same, "\(after.width) x \(after.height)")
    }
}
