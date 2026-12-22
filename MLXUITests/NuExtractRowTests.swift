import CoreGraphics
import Foundation
import Synchronization
import Testing
@testable import MLXUIKit

/// The `Extract Structured` row with NuExtract3, the image refusal for every other model, and the Extract screen's model.
/// No weights: the engine is replaced at its seam.
@MainActor
struct NuExtractRowTests {
    private func catalog() throws -> [ModelEntry] {
        let state = AppState()
        state.loadBrowserData()
        return try #require(state.browserData).domains.flatMap { $0.allModels }
    }

    private func text(_ value: String) -> Asset { Asset(items: [Item(kind: .text, value: value, path: nil, sourceText: nil)]) }

    private func page() throws -> Asset {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-page-\(UUID().uuidString).png")
        let drawn = try #require(NuExtractSamples.invoicePage())
        try #require(PNGEncoder.pngData(from: drawn)).write(to: url)
        return Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)])
    }

    /// Runs one row through the real executor with `reply` as the model's answer. Returns the table and what the engine got.
    private func run(_ columns: String, inputs: [Asset], reply: String, model: String = "NuExtract3")
        async throws -> (columns: [String], rows: [[Any?]], requests: [NuExtractEngine.Request]) {
        let entries = try catalog()
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-row-\(UUID().uuidString)")
        let box = RequestLog()
        let executor = RealExecutor(
            workspace: FlowWorkspace(root: temp), flowID: "nx", blobDirectory: temp.appendingPathComponent("blobs"),
            makeModelStage: { entry, config in
                NuExtractStage(id: entry.id, name: entry.displayName, template: config.extractionTemplate,
                               instructions: config.extractionInstructions) { request in
                    box.add(request)
                    return .init(json: reply, promptTokens: 1, generatedTokens: 1)
                }
            },
            installedModelIDs: Set(entries.map(\.id)), catalog: entries)
        let result = try await executor.execute(path: "2", row: Row(task: "Extract Structured", model: model, settings: columns),
                                                inputs: inputs, transcript: nil, context: nil, usedFlowContent: nil)
        let url = try #require(result.items.first?.path)
        #expect(result.items.first?.kind == .table)
        let table = try TableTool.readTable(from: url)
        return (table.columns, table.rows, box.all)
    }

    // MARK: - The template

    @Test func templateKeepsOrderAndEscapesNames() throws {
        #expect(ExtractRow.template(columns: ["total", "date"])
                == #"{"records": [{"total": "verbatim-string", "date": "verbatim-string"}]}"#)
        let odd = ExtractRow.template(columns: ["a \"b\"", "c\\d", "Fälligkeitsdatum", "x/y", "a \"b\""])
        #expect(odd == #"{"records": [{"a \"b\"": "verbatim-string", "c\\d": "verbatim-string", "Fälligkeitsdatum": "verbatim-string", "x/y": "verbatim-string"}]}"#)
        try NuExtractJSON.validateTemplate(odd)
    }

    // MARK: - The reply

    @Test func repliesBecomeRows() throws {
        let columns = ["no", "date", "no"]
        #expect(try ExtractRow.rows(from: #"{"records": [{"date": null, "no": "A-1", "extra": "x"}, {"no": "A-2"}]}"#, columns: columns)
                == [["A-1", "", "A-1"], ["A-2", "", "A-2"]])
        #expect(try ExtractRow.rows(from: #"{"records": [{"no": 12.40, "date": 12345678901234567890}, {"no": -1.5e3, "date": true}]}"#,
                                    columns: ["no", "date"]) == [["12.40", "12345678901234567890"], ["-1.5e3", "true"]])
        #expect(try ExtractRow.rows(from: #"{"records": [{"no": ["a", null, "b 7"], "date": "1, \"2\""}]}"#, columns: ["no", "date"])
                == [["a, b 7", "1, \"2\""]])
        #expect(try ExtractRow.rows(from: #"{"records": [{"no": null}, null]}"#, columns: ["no"]).isEmpty)
        #expect(try ExtractRow.rows(from: #"{"records": null}"#, columns: ["no"]).isEmpty)
        #expect(try ExtractRow.rows(from: "{}", columns: ["no"]).isEmpty)
        for bad in ["[]", #"{"records": "none"}"#, #"{"records": ["x"]}"#, #"{"records": [{"no": "A"}"#, ""] {
            #expect(throws: NuExtractError.replyNotJSON) { try ExtractRow.rows(from: bad, columns: ["no"]) }
        }
    }

    @Test func aFencedReplyIsAcceptedAndNothingElseIsRepaired() throws {
        #expect(try NuExtractJSON.validatedReply("```json\n{\"a\": 1}\n```") == "{\"a\": 1}")
        #expect(try NuExtractJSON.validatedReply(" {\"a\": null} \n") == "{\"a\": null}")
        for bad in ["", "{\"a\": 1", "Here it is: {\"a\": 1}", "{\"a\": 1} {\"a\": 2}", "``````"] {
            #expect(throws: NuExtractError.replyNotJSON) { try NuExtractJSON.validatedReply(bad) }
        }
    }

    // MARK: - The row

    @Test func textBecomesATableInOneCall() async throws {
        let out = try await run("\"vendor, total\"", inputs: [text("ACME 12.40"), text("page 2")],
                                reply: #"{"records": [{"total": "12.40", "vendor": "ACME"}]}"#)
        #expect(out.columns == ["vendor", "total"])
        #expect(out.rows.map { $0.map { $0 as? String } } == [["ACME", "12.40"]])
        #expect(out.requests.count == 1)
        #expect(out.requests.first?.text == "ACME 12.40\npage 2")
        #expect(out.requests.first?.image == nil)
        #expect(out.requests.first?.template == ExtractRow.template(columns: ["vendor", "total"]))
    }

    @Test func aPageImageBecomesATable() async throws {
        let out = try await run("\"vendor\"", inputs: [try page()], reply: #"{"records": [{"vendor": "ACME"}]}"#)
        #expect(out.rows.count == 1)
        #expect(out.requests.first?.image?.width == 1240)
        #expect(out.requests.first?.text == nil)
    }

    @Test func twoPagesOrAMixAreRefused() async throws {
        for inputs in [[try page(), try page()], [try page(), text("x")]] {
            let message = await failure { try await self.run("\"vendor\"", inputs: inputs, reply: "{}") }
            #expect(message.contains("one page image at a time"), "\(message)")
        }
        #expect(await failure { try await self.run("\"vendor\"", inputs: [], reply: "{}") }.contains("needs a text or a page image"))
    }

    /// Any other model: refused before a stage is built, so before any weights load.
    @Test func anotherModelRefusesAnImageBeforeLoading() async throws {
        let entries = try catalog(), builds = RequestLog(), image = try page()
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-refuse-\(UUID().uuidString)")
        let executor = RealExecutor(workspace: FlowWorkspace(root: temp), flowID: "nx", blobDirectory: temp,
                                    makeModelStage: { entry, _ in
                                        builds.add(.init(template: ""))
                                        throw StageError.modelNotInstalled(id: entry.id)
                                    },
                                    installedModelIDs: Set(entries.map(\.id)), catalog: entries)
        let message = await failure {
            try await executor.execute(path: "2", row: Row(task: "Extract Structured", model: "Ministral 3B", settings: "\"vendor\""),
                                       inputs: [image], transcript: nil, context: nil, usedFlowContent: nil)
        }
        #expect(message.contains("Ministral 3B can't read an image. Use NuExtract3 for this row, or add an OCR row before it."))
        #expect(builds.all.isEmpty)
    }

    private func failure<T>(_ body: () async throws -> T) async -> String {
        do { _ = try await body(); return "no error" } catch { return "\(error)" }
    }

    // MARK: - Check time

    private func issues(_ rows: String) throws -> [FlowIssue] {
        FlowValidator.checkFlow(try CatParser.parseForValidation("catflow 0.8\n" + rows), registry: CuratedManifest.installedFlowRegistry())
    }

    @Test func checkRefusesAnImageForATextModel() throws {
        let sentence = "Qwen3 8B can't read an image. Use NuExtract3 for this row, or add an OCR row before it."
        for flow in ["1. Read Image  a.png\n2. Extract Structured  Qwen3 8B; \"vendor\"\n",
                     "1. Read Image  a.png\n2. Extract Structured  (1)  Qwen3 8B; \"vendor\"\n",
                     "1. Read Images  in/\n2. <each one>\n    1. Extract Structured  (input:1)  Qwen3 8B; \"vendor\"\n",
                     "1. Read Images  in/\n2. <each one>\n    1. Extract Structured  Qwen3 8B; \"vendor\"\n",
                     "1. Read Images  in/\n2. <each one>  (1)\n    1. Extract Structured  (input:1)  Qwen3 8B; \"vendor\"\n"] {
            let found = try issues(flow)
            #expect(found.filter { $0.message == sentence && $0.code == "E202" }.count == 1, "\(flow) \(found)")
        }
    }

    @Test func checkAcceptsWhatNuExtract3Reads() throws {
        for flow in ["1. Read Image  a.png\n2. Extract Structured  NuExtract3; \"vendor\"\n",
                     "1. Read Image  a.png\n2. Extract Structured  (1)  NuExtract3; \"vendor\"\n",
                     "1. Read Text  a.txt\n2. Extract Structured  (1)  NuExtract3; \"vendor\"\n",
                     "1. Read Images  in/\n2. <each one>\n    1. Extract Structured  (input:1)  NuExtract3; \"vendor\"\n",
                     "1. Read Images  in/\n2. <each one>\n    1. Extract Structured  NuExtract3; \"vendor\"\n",
                     "1. Read Text  a.txt\n2. Extract Structured  (1)  Qwen3 8B; \"vendor\"\n"] {
            let found = try issues(flow)
            #expect(found.isEmpty, "\(flow) \(found)")
        }
        let list = try issues("1. Read Images  in/\n2. Extract Structured  (1)  NuExtract3; \"vendor\"\n")
        #expect(list.map(\.code) == ["E206"], "a list of pages is told to use <each>")
        let audio = try issues("1. Read Audio  a.wav\n2. Extract Structured  (1)  NuExtract3; \"vendor\"\n")
        #expect(audio.map(\.code) == ["E202"])
    }

    /// The narrowing is exact: a text model's row keeps the shape it always had, inside and outside `<each>`.
    @Test func textModelsKeepTheirShape() {
        #expect(ExtractRow.accepts(model: "Ministral 3B") == .single(.text))
        #expect(ExtractRow.accepts(model: nil) == .single(.text))
        #expect(ExtractRow.accepts(model: "NuExtract3") == .unionOf([.text, .image]))
        #expect(ExtractRow.accepts(model: NuExtractCheckpoint.repository) == .unionOf([.text, .image]))
        #expect(ExtractRow.liftedForEach(.unionOf([.text, .image]), task: "Extract Structured", model: "Qwen3 8B") == .listOf(.text))
        #expect(ExtractRow.liftedForEach(.unionOf([.audio, .video]), task: "Trim", model: nil) == .unionOf([.audio, .video]))
    }

    // MARK: - The stage and the screen

    @Test func aStageWithoutATemplateRefuses() async throws {
        let entry = try #require(try catalog().first { $0.family == "nuextract" })
        let stage = try NuExtractSDK().makeStage(for: entry, config: .default)
        await #expect(throws: NuExtractError.missingTemplate) { try await stage.run(.text("x")) { _ in } }
    }

    private func stage(_ box: RequestLog, _ config: StageConfig, delay: Duration? = nil) -> any PipelineStage {
        NuExtractStage(id: "s", name: "s", template: config.extractionTemplate, instructions: config.extractionInstructions) { request in
            box.add(request)
            if let delay { try await Task.sleep(for: delay) }
            return .init(json: "{\"ok\": true}", promptTokens: 1, generatedTokens: 1)
        }
    }

    @Test func theScreenRunsWithItsTemplateAndInstructions() async throws {
        try NuExtractJSON.validateTemplate(NuExtractRunModel.exampleTemplate)
        let model = NuExtractRunModel(), box = RequestLog()
        #expect(!model.canRun)
        model.source = .text
        model.text = "Rechnung 7"
        model.instructions = " Beträge ohne Währung "
        model.start { self.stage(box, $0) }
        #expect(model.isRunning)
        await model.settle()
        #expect(model.result == "{\"ok\": true}")
        #expect(model.document?.text == model.result)
        #expect(box.all.first?.instructions == "Beträge ohne Währung")
        #expect(box.all.first?.template == NuExtractRunModel.exampleTemplate)
    }

    @Test func aBrokenTemplateIsRefusedBeforeTheRun() {
        let model = NuExtractRunModel()
        model.source = .text
        model.text = "x"
        for template in ["{\"a\": }", "[]", "{}", "\"a\"", "  "] {
            model.template = template
            var built = false
            model.start { config in built = true; return self.stage(RequestLog(), config) }
            #expect(!built, "\(template)")
            #expect(!model.isRunning)
            #expect(model.errorText?.isEmpty == false)
        }
    }

    @Test func stopKeepsNothing() async throws {
        let model = NuExtractRunModel()
        model.source = .text
        model.text = "x"
        model.start { self.stage(RequestLog(), $0, delay: .seconds(30)) }
        model.stop()
        #expect(!model.isRunning && model.didStop)
        await model.settle()
        #expect(model.result == nil && model.errorText == nil)
    }

    @Test func theScreenOpensAPage() async throws {
        let model = NuExtractRunModel()
        let url = try #require(try page().items.first?.path)
        model.choose(url)
        await model.settle()
        #expect(model.page?.width == 1240 && model.canRun)
        #expect(model.exportName == url.deletingPathExtension().lastPathComponent + ".json")
        let bad = FileManager.default.temporaryDirectory.appendingPathComponent("not-an-image-\(UUID().uuidString).png")
        try Data("x".utf8).write(to: bad)
        model.choose(bad)
        await model.settle()
        #expect(model.page == nil && model.errorText == NuExtractError.unreadableImage.description)
    }

    /// Transparent paper becomes white, so black print on a transparent PNG stays readable.
    @Test func transparencyIsPutOnWhite() throws {
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(CGContext(data: nil, width: 4, height: 4, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let flat = NuExtractPage.onWhite(try #require(context.makeImage()))
        let bytes = try #require(flat.dataProvider?.data as Data?)
        #expect(Array(bytes.prefix(3)) == [255, 255, 255])
    }
}

private final class RequestLog: Sendable {
    private let requests = Mutex<[NuExtractEngine.Request]>([])
    func add(_ request: NuExtractEngine.Request) { requests.withLock { $0.append(request) } }
    var all: [NuExtractEngine.Request] { requests.withLock { $0 } }
}
