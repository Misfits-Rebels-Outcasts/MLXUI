import AppKit
import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// Granite Docling on the real files, through the Run screen's own model and leasing stage. The page is drawn here, so every word on it is
/// known. Run with:
///
///     bash RSI/evals/model-smoke.sh run ibm-granite/granite-docling-v2-500m-mlx --suite GraniteDoclingSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(GraniteDoclingCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct GraniteDoclingSmokeTests {
    private static let row = "GD-1"
    nonisolated private static let hfID = GraniteDoclingCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")

    private static let english = "Traffic through the northern gate rose by 14.2 percent in the third quarter. Two storms closed the outer channel for a total of 31 hours."
    private static let german = "Zwei Stürme schlossen die äußere Fahrrinne für insgesamt 31 Stunden. Die Gebühren bleiben bis März unverändert."
    private static let french = "Le trafic a augmenté et la passe extérieure a été fermée pendant 31 heures à cause de deux tempêtes."

    /// `scale` 1 is an A4 page at 150 dots an inch.
    private func page(scale: Double = 1, _ draw: (_ text: (String, Double, Double, Double, Double) -> Void, _ box: (Double, Double, Double, Double) -> Void) -> Void) throws -> CGImage {
        let width = 1_240.0, height = 1_754.0
        let context = try #require(CGContext(data: nil, width: Int(width * scale), height: Int(height * scale), bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.scaleBy(x: scale, y: scale)
        context.setFillColor(.white); context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
        draw({ string, x, y, size, wide in
            let text = NSAttributedString(string: string, attributes: [.font: NSFont.systemFont(ofSize: size), .foregroundColor: NSColor.black])
            let box = text.boundingRect(with: NSSize(width: wide, height: 2_000), options: [.usesLineFragmentOrigin])
            text.draw(with: NSRect(x: x, y: height - y - box.height, width: wide, height: box.height), options: [.usesLineFragmentOrigin])
        }, { x, y, wide, tall in
            NSColor.black.setStroke()
            NSBezierPath(rect: NSRect(x: x, y: height - y - tall, width: wide, height: tall)).stroke()
        })
        return try #require(context.makeImage())
    }

    private func report(scale: Double = 1) throws -> CGImage {
        try page(scale: scale) { text, box in
            text("Tide and Traffic Report", 80, 80, 40, 1_000)
            text(Self.english, 80, 200, 21, 510)
            text(Self.german, 640, 200, 21, 510)
            text(Self.french, 80, 400, 21, 510)
            for (r, cells) in [["Ship type", "July", "August"], ["Cargo", "112", "109"], ["Ferry", "248", "246"], ["Fishing", "73", "75"]].enumerated() {
                for (c, cell) in cells.enumerated() {
                    box(80 + Double(c) * 300, 560 + Double(r) * 44, 300, 44)
                    text(cell, 92 + Double(c) * 300, 570 + Double(r) * 44, 20, 280)
                }
            }
            for (index, step) in ["Close the outer gate", "Check the pressure", "Sign the log"].enumerated() {
                text("\(index + 1).  \(step)", 110, 800 + Double(index) * 36, 21, 800)
            }
        }
    }

    private func read(_ name: String, _ image: CGImage, dir: URL) async throws -> (text: String?, error: String?) {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let probe = GraniteDoclingStage(modelID: entry.id) { image, progress in
            try await GraniteDoclingEngine.read(image, modelDirectory: dir, maxTokens: GraniteDoclingStage.maxTokens, progress: progress)
        }
        let stage = LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true)
        let model = OCRRunModel()
        let clock = ContinuousClock(), start = clock.now
        try await ModelSmoke.measure(name) {
            model.start(image: image, stage: stage)
            while model.isRunning { try await Task.sleep(for: .milliseconds(20)) }
        }
        ModelSmoke.info(Self.row, "\(name).time", "\(clock.now - start) for \(model.text?.count ?? 0) characters")
        return (model.text, model.errorText)
    }

    private func errors(_ expected: String, in text: String) -> Double {
        // The text is one paragraph of the answer: the one that shares most words with it.
        text.components(separatedBy: "\n\n").map { ModelSmoke.wordErrorRate(reference: expected, hypothesis: $0) }.min() ?? 1
    }

    @Test func a_readsAPageInThreeLanguages() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let result = try await read("report", report(), dir: dir)
        let text = try #require(result.text, "\(result.error ?? "")")
        for (name, expected) in [("english", Self.english), ("german", Self.german), ("french", Self.french)] {
            let rate = errors(expected, in: text)
            // One word may be wrong: it reads the French "trafic" as "traffic" on this page.
            ModelSmoke.check(Self.row, "report.\(name)", rate * Double(ModelSmoke.words(expected).count) < 1.5, String(format: "%.1f %% of words wrong", rate * 100))
        }
        ModelSmoke.check(Self.row, "report.title", text.contains("# Tide and Traffic Report"))
        ModelSmoke.check(Self.row, "report.table", ["| Ship type | July | August |", "| Cargo | 112 | 109 |", "| Ferry | 248 | 246 |", "| Fishing | 73 | 75 |"]
            .allSatisfy(text.contains))
        ModelSmoke.check(Self.row, "report.list", text.contains("1. Close the outer gate\n2. Check the pressure\n3. Sign the log"))
        ModelSmoke.check(Self.row, "report.no-markup", !text.contains("<location") && !text.contains("<doclang"))
        try ModelSmoke.artifact(Self.row, "report.md", text: text)
    }

    @Test func b_readsTheAppsSampleAndAnEmptyPage() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let sample = try TripoSplatImage.readImage(Self.resources.appendingPathComponent("Samples/PersonalBudget.png"))
        let result = try await read("sample", sample, dir: dir)
        let text = try #require(result.text, "\(result.error ?? "")")
        ModelSmoke.check(Self.row, "sample.has-a-table", text.contains("| --- |"), "\(text.count) characters")
        try ModelSmoke.artifact(Self.row, "sample.md", text: text, judge: "Are the sample budget's rows and amounts right?")
        let empty = try await read("empty", page { _, _ in }, dir: dir)
        ModelSmoke.check(Self.row, "empty.says-little", (empty.text?.count ?? 0) < 40, empty.text ?? empty.error ?? "")
    }

    /// A page at 600 dots an inch gives the most tiles; memory is what this is for.
    @Test func c_theLargestPage() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let image = try report(scale: 4)
        let grid = GraniteDoclingPage.grid(width: image.width, height: image.height)
        let text = try await read("largest", image, dir: dir).text ?? ""
        ModelSmoke.check(Self.row, "largest.english", errors(Self.english, in: text) <= 0.05, "\(grid.rows) x \(grid.columns) tiles")
        // A wide sheet is cut into 54 tiles, the most there can be, read as closely as the model can.
        let sheet = try #require(CGContext(data: nil, width: 6_600, height: 4_400, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                           bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        sheet.setFillColor(.white); sheet.fill(CGRect(x: 0, y: 0, width: 6_600, height: 4_400))
        sheet.draw(try report(scale: 2), in: CGRect(x: 0, y: 800, width: 2_480, height: 3_508))
        sheet.draw(try report(scale: 2), in: CGRect(x: 3_300, y: 800, width: 2_480, height: 3_508))
        let wide = try #require(sheet.makeImage()), shape = GraniteDoclingPage.grid(width: 6_600, height: 4_400)
        let fine = try await ModelSmoke.measure("widest-fine") {
            try await GraniteDoclingEngine.read(wide, modelDirectory: dir, maxTokens: GraniteDoclingStage.maxTokens, fine: true)
        }
        let answer = DocLangMarkdown.convert(fine.markup)
        ModelSmoke.check(Self.row, "widest-fine.english", errors(Self.english, in: answer) <= 0.05, "\(shape.rows) x \(shape.columns) tiles, \(fine.tokens) tokens")
        try ModelSmoke.artifact(Self.row, "widest.md", text: answer)
    }

    @Test func d_sameAnswerTwiceStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let image = try report()
        func answer() async throws -> String { try await GraniteDoclingEngine.read(image, modelDirectory: dir, maxTokens: 120).markup }
        let first = try await answer(), second = try await answer()
        ModelSmoke.check(Self.row, "repeat.same-answer", first == second)
        let task = Task { try await GraniteDoclingEngine.read(image, modelDirectory: dir, maxTokens: GraniteDoclingStage.maxTokens) }
        try await Task.sleep(for: .seconds(2))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result, waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(1), "\(waited)")
        var held: [Int] = [Memory.activeMemory]
        for _ in 0 ..< 10 { _ = try await answer(); held.append(Memory.activeMemory) }
        ModelSmoke.check(Self.row, "memory.nothing-held", held.allSatisfy { $0 < 10_000_000 }, "after a stop and ten reads: \(held) bytes")
        try await Task.sleep(for: .seconds(20))
        ModelSmoke.check(Self.row, "memory.comes-back", ModelSmoke.physMiB() < 1_500, "\(Int(ModelSmoke.physMiB())) MiB after 20 s")
    }

    /// An `OCR` row in a parsed flow, through the app's own executor.
    @Test func e_theWorkflowRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("docling-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "f")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try #require(PNGEncoder.pngData(from: report())).write(to: flow.appendingPathComponent("page.png"))
        let executor = RealExecutor(workspace: workspace, flowID: "f", blobDirectory: base.appendingPathComponent("blobs"), makeModelStage: { model, _ in
            guard model.hfModelId == Self.hfID else { throw StageError.unsupportedModel(id: model.id, kind: model.runnerKind) }
            return GraniteDoclingStage(modelID: model.id) { image, progress in
                try await GraniteDoclingEngine.read(image, modelDirectory: dir, maxTokens: GraniteDoclingStage.maxTokens, progress: progress)
            }
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   page.png\n2. OCR   Granite Docling V2 500M\n3. Save Text   page.md\n")
        let events = try await FlowInterpreter.run(doc, executor: executor)
        let failed = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        let saved = (try? String(contentsOf: flow.appendingPathComponent("page.md"), encoding: .utf8)) ?? ""
        ModelSmoke.check(Self.row, "workflow.row", failed.isEmpty && saved.contains("| Cargo | 112 | 109 |") && errors(Self.german, in: saved) == 0,
                         "\(saved.count) characters \(failed.joined(separator: "; "))")
    }
}
