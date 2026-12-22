import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing
@testable import MLXUIKit

/// Real-weights tests for NuExtract3, skipped unless `TEST_RUNNER_MLXUI_TEST_NUEXTRACT_DIR` names a folder holding one of
/// the two MLX builds. The host must be able to read that folder (an unsandboxed build).
@Suite(.serialized, .enabled(if: NuExtractSamples.canRun))
struct NuExtractRealLoadTests {

    private func directory() throws -> URL { try #require(NuExtractSamples.directory) }

    /// Runs one request under a 20 ms `phys_footprint` sampler and reports it.
    private func measured(_ label: String, _ request: NuExtractEngine.Request) async throws -> NuExtractEngine.Outcome {
        let dir = try directory()
        let tracker = FootprintTracker()
        let sampler = Task.detached {
            while !Task.isCancelled { tracker.note(FootprintTracker.phys()); try? await Task.sleep(for: .milliseconds(20)) }
        }
        defer { sampler.cancel() }
        let start = ContinuousClock.now
        defer {
            tracker.note(FootprintTracker.phys())
            NuExtractSamples.report(String(format: "NUEXTRACT %@ finished or failed: peakGB=%.3f", label, Double(tracker.runPeak) / 1e9))
        }
        let outcome = try await NuExtractEngine.extract(request, modelDirectory: dir)
        let seconds = (ContinuousClock.now - start) / .seconds(1)
        tracker.note(FootprintTracker.phys())
        NuExtractSamples.report(String(format: "NUEXTRACT %@ build=%@ wall=%.2fs prompt=%d generated=%d peakGB=%.3f",
                                       label, dir.lastPathComponent, seconds, outcome.promptTokens, outcome.generatedTokens,
                                       Double(tracker.runPeak) / 1e9))
        return outcome
    }

    /// The repo's own files, without the flat config the app writes, don't load: the reason the normaliser exists.
    @Test func aAFolderWithoutTheFlatImageConfigDoesNotLoad() async throws {
        let source = try directory()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-raw-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for file in try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
        where file.lastPathComponent != "preprocessor_config.json" {
            try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(file.lastPathComponent),
                                                       withDestinationURL: file)
        }
        do {
            _ = try await VLMModelFactory.shared.loadContainer(from: folder, using: HFTokenizerLoader())
            Issue.record("the raw folder loaded: the flat config may no longer be needed")
        } catch {
            NuExtractSamples.report("NUEXTRACT raw-load error: \(error)")
            #expect("\(error)".contains("image_mean"))
        }
    }

    @Test func bInvoiceTextIntoFields() async throws {
        let request = NuExtractEngine.Request(text: NuExtractSamples.invoiceText, template: NuExtractSamples.template)
        let cold = try await measured("text(load+run)", request)
        let warm = try await measured("text(warm)", request)
        let wrong = NuExtractSamples.wrongFields(in: cold.json)
        NuExtractSamples.report("NUEXTRACT text wrong=\(wrong) json=\(cold.json)")
        #expect(wrong.isEmpty)
        #expect(warm.json == cold.json, "greedy decoding repeats itself")
    }

    @Test func cInvoicePageImageIntoFields() async throws {
        let page = try #require(NuExtractSamples.invoicePage())
        let request = NuExtractEngine.Request(image: page, template: NuExtractSamples.template)
        let first = try await measured("image", request)
        let warm = try await measured("image(warm)", request)
        let wrong = NuExtractSamples.wrongFields(in: first.json)
        NuExtractSamples.report("NUEXTRACT image wrong=\(wrong) json=\(first.json)")
        #expect(wrong.isEmpty)
        #expect(warm.json == first.json)
    }

    /// 7 pt print on an A4 page that is scaled down to the pixel budget.
    @Test func dSmallPrintOnThePageIsRead() async throws {
        let page = try #require(NuExtractSamples.invoicePage())
        let outcome = try await measured("small-print", .init(
            image: page, template: #"{"customer_reference": "verbatim-string", "iban": "verbatim-string"}"#))
        NuExtractSamples.report("NUEXTRACT small print json=\(outcome.json)")
        #expect(outcome.json.contains("LM-88213-K"))
    }

    // MARK: - The row, on the real executor

    /// One `Extract Structured` row on the real executor, with the stage the app builds, pointed at the test folder.
    @MainActor private func row(_ columns: String, input: Item) async throws -> (columns: [String], rows: [[String]]) {
        let dir = try directory()
        let state = AppState()
        state.loadBrowserData()
        let catalog = try #require(state.browserData).domains.flatMap { $0.allModels }
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-real-\(UUID().uuidString)")
        let executor = RealExecutor(
            workspace: FlowWorkspace(root: temp), flowID: "nx", blobDirectory: temp.appendingPathComponent("blobs"),
            makeModelStage: { entry, config in
                #expect(entry.runnerKind == .extract)
                return NuExtractStage(modelDirectory: dir, id: entry.id, name: entry.displayName,
                                      template: config.extractionTemplate, instructions: config.extractionInstructions)
            },
            installedModelIDs: Set(catalog.map(\.id)), catalog: catalog)
        let result = try await executor.execute(
            path: "2", row: Row(task: "Extract Structured", model: "NuExtract3", settings: "\"\(columns)\""),
            inputs: [Asset(items: [input])], transcript: nil, context: nil, usedFlowContent: nil)
        let table = try TableTool.readTable(from: try #require(result.items.first?.path))
        let rows = table.rows.map { $0.map { TableTool.cellText($0) } }
        NuExtractSamples.report("NUEXTRACT row [\(columns)] -> \(rows)")
        return (table.columns, rows)
    }

    private func pageItem() throws -> Item {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-\(UUID().uuidString).png")
        let drawn = try #require(NuExtractSamples.invoicePage())
        try #require(PNGEncoder.pngData(from: drawn)).write(to: url)
        return Item(kind: .image, value: nil, path: url, sourceText: nil)
    }

    private let lineItems = [["Oak desk, 140 cm", "2", "389.00", "778.00"], ["Task chair, grey", "4", "142.50", "570.00"],
                             ["LED desk lamp", "6", "31.75", "190.50"], ["Cable tray", "6", "12.40", "74.40"],
                             ["Delivery and assembly", "1", "95.00", "95.00"]]

    @Test func eTextRowGivesOneTableRowPerLineItem() async throws {
        let table = try await row("description, quantity, unit_price, amount",
                                  input: Item(kind: .text, value: NuExtractSamples.invoiceText, path: nil, sourceText: nil))
        #expect(table.columns == ["description", "quantity", "unit_price", "amount"])
        #expect(table.rows == lineItems)
    }

    @Test func fImageRowGivesOneTableRowPerLineItem() async throws {
        #expect(try await row("description, quantity, unit_price, amount", input: try pageItem()).rows == lineItems)
    }

    /// A field the document doesn't have is an empty cell, not a guess.
    @Test func gAMissingFieldIsAnEmptyCell() async throws {
        for input in [Item(kind: .text, value: NuExtractSamples.invoiceText, path: nil, sourceText: nil), try pageItem()] {
            let table = try await row("invoice_number, purchase_order_number, total", input: input)
            #expect(table.rows.count == 1)
            let cells = try #require(table.rows.first)
            #expect(cells[0] == "HOS-2026-00417")
            #expect(cells[1] == "")
            #expect(cells[2].contains("2,032.40"))
        }
    }

    // MARK: - Stop, the main actor, memory

    /// Stop ends the run quickly, keeps nothing, and the next run works.
    @Test func hStopEndsTheRun() async throws {
        let dir = try directory()
        let request = NuExtractEngine.Request(text: NuExtractSamples.invoiceText, template: NuExtractSamples.template)
        let (stream, continuation) = AsyncStream.makeStream(of: Int.self)
        let task = Task {
            try await NuExtractEngine.extract(request, modelDirectory: dir, onToken: { continuation.yield($0) })
        }
        var seen = 0
        for await _ in stream { seen += 1; if seen == 5 { break } }
        let stopped = ContinuousClock.now
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        let seconds = (ContinuousClock.now - stopped) / .seconds(1)
        NuExtractSamples.report(String(format: "NUEXTRACT stop after 5 tokens: %.3fs", seconds))
        #expect(seconds < 2)
        #expect(NuExtractSamples.wrongFields(in: try await NuExtractEngine.extract(request, modelDirectory: dir).json).isEmpty)
    }

    /// A reply that hits the cap is an error, never part of an answer.
    @Test func iACutOffReplyIsAnError() async throws {
        let request = NuExtractEngine.Request(text: NuExtractSamples.invoiceText, template: NuExtractSamples.template)
        await #expect(throws: NuExtractError.replyCutOff(limit: 20)) {
            _ = try await NuExtractEngine.extract(request, modelDirectory: try directory(), maxOutputTokens: 20)
        }
    }

    /// The Extract screen's model on real weights, with a 10 ms main-actor heartbeat beside it.
    @MainActor @Test func jTheScreenNeverBlocksTheMainActor() async throws {
        let dir = try directory()
        let url = try #require(try pageItem().path)
        let model = NuExtractRunModel()
        model.choose(url)
        await model.settle()
        model.template = NuExtractSamples.template
        var worst = 0.0
        let heartbeat = Task { @MainActor in
            var last = ContinuousClock.now
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(10))
                let now = ContinuousClock.now
                worst = max(worst, (now - last) / .seconds(1))
                last = now
            }
        }
        model.start { config in
            NuExtractStage(modelDirectory: dir, id: "nx", name: "nx", template: config.extractionTemplate,
                           instructions: config.extractionInstructions)
        }
        await model.settle()
        heartbeat.cancel()
        NuExtractSamples.report(String(format: "NUEXTRACT longest main-actor gap: %.3fs", worst))
        #expect(model.errorText == nil)
        #expect(NuExtractSamples.wrongFields(in: model.result ?? "").isEmpty)
        #expect(worst < 0.25)
    }

    /// The most the Extract screen allows: a document just under the prompt limit that fills the reply up to its cap.
    @Test func kFootprintAtTheLargestInput() async throws {
        var lines: [String] = []
        for index in 0 ..< 585 { lines.append("Item \(index): part P-\(10_000 + index * 7), quantity \(index % 9 + 1), price \(index).50") }
        let template = #"{"items": [{"part": "verbatim-string", "quantity": "verbatim-string", "price": "verbatim-string"}]}"#
        do {
            let outcome = try await measured("largest text", .init(text: lines.joined(separator: "\n"), template: template))
            NuExtractSamples.report("NUEXTRACT largest text finished: \(outcome.generatedTokens) tokens")
        } catch NuExtractError.replyCutOff(let limit) {
            NuExtractSamples.report("NUEXTRACT largest text: the reply filled its \(limit)-token cap")
            #expect(limit == NuExtractEngine.maxOutputTokens)
        }
    }
}
