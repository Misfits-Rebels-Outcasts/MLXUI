import Testing
import Foundation
import CoreGraphics
@testable import MLXUIKit

/// Returns a fixed result for any input, so a row's whole dispatch runs without weights.
nonisolated private struct AS3Stub: PipelineStage {
    let id = "as3"
    let name = "as3"
    let accepts: MediaKind = .text
    let result: Media
    var produces: MediaKind { result.kind }
    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media { result }
}

/// AS-3 (`RSI/DelegateAddSettingContracts.md`) — a model row offers the keys its model's path reads (AS-R3): the
/// curated manifest's settings where the path reads them, plus what the path reads outside the manifest.
@MainActor
struct CatFlowModelRowSettingKeysTests {

    static let apple = "apple-foundation @ system"
    private static let deciders: Set<String> = ["Decide", "Classify", "Gate", "Score", "Judge", "Think"]
    private static let framed: Set<String> = ["Summarize", "Translate", "Answer", "Rewrite", "Draft", "Ask", "Title",
                                              "Critique", "Verify", "Revise", "Merge"]
    /// The local language models whose curated manifest declares `max_tokens` and `temperature`.
    private static let tunedLLMs: Set<String> = ["Qwen3 8B", "Qwen3.5 9B", "Qwen3.8 27B 3-bit", "Qwen3.8 27B",
                                                 "MiMo V2.6 9B", "Gemma 4 E4B"]

    /// The rule, written out by name, independently of `RowSettingKeys`.
    private static func expected(_ display: String, _ task: String) -> [String] {
        if display == apple { return task == "Translate" ? ["to"] : [] }
        if display.contains(" @ ") { return task == "Think" ? [] : ["max_tokens"] }
        if deciders.contains(task) { return [] }
        if task == "Text to Table" { return ["expected"] }
        if display == "TranslateGemma 4B" { return ["to", "max_tokens", "temperature"] }
        let llm = tunedLLMs.contains(display) ? ["max_tokens", "temperature"] : []
        if task == "Translate" { return llm.isEmpty ? ["to"] : llm }
        if framed.contains(task) || task == "Generate" { return llm }
        switch task {
        case "Transcribe": return ["lang"]
        case "Rerank": return ["query", "top_k"]
        case "Speak" where display == "OmniVoice": return ["voice", "seed"]
        case "Speak": return display == "Kokoro 82M" ? ["voice", "speed", "trim_silence", "seed"] : []
        case "Align": return display == "Qwen3 Aligner 0.6B" ? ["lang"] : []
        case "Redact": return display == "Privacy Filter" ? ["only"] : []
        case "Forecast": return display == "Chronos-2" ? ["target", "horizon", "time", "quantiles"] : []
        case "Reconstruct Mesh": return display == "TRELLIS.2" ? ["seed", "texture_size", "face_target"] : []
        default: break
        }
        switch display {
        case "ACE-Step 1.5", "MusicGen": return ["seed", "steps"]
        case "FLUX.2 Klein 4B", "Z-Image Turbo (4-bit)":
            return ["seed", "width", "height", "steps"] + (task == "Edit Image" ? ["strength"] : []) + ["quantize"]
        case "SeedVR2 3B": return ["seed", "scale"]
        case "Real-ESRGAN General": return ["scale"]
        default: return []
        }
    }

    private struct ReadyChecker: AppleFoundationAvailabilityChecking {
        let readiness: Readiness
    }

    /// Puts Apple's system slot in the pool, as on a Mac with Apple Intelligence. The override is process-global, so
    /// only synchronous tests use it: on the main actor nothing runs between the set and the reset.
    func withAppleReady<T>(_ body: () throws -> T) rethrows -> T {
        let before = AppleFoundationAvailability.checkerOverride
        AppleFoundationAvailability.checkerOverride = ReadyChecker(readiness: .ready)
        defer { AppleFoundationAvailability.checkerOverride = before }
        return try body()
    }

    // MARK: - Fixtures

    static func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private static func registry() -> ModelRegistry {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        return registry
    }

    private static func claimable(_ catalog: [ModelEntry]) -> Set<String> {
        let registry = registry()
        return Set(catalog.filter { registry.bestModule(for: $0) != nil }.map(\.id))
    }

    struct Pair: Hashable { let display: String; let task: String }

    /// Every (model, task) a row can name: each bridge entry and provider/system manifest with each task its manifest
    /// serves, plus everything the Model menu offers.
    static func pairs(_ catalog: [ModelEntry]) -> [Pair] {
        var pairs: Set<Pair> = []
        func add(_ display: String, _ tasks: [String]) {
            for task in TaskCatalog.expandTaskNames(tasks) where TaskCatalog.get(task)?.taskClass == .model {
                pairs.insert(Pair(display: display, task: task))
            }
        }
        for entry in CatalogBridge.entries {
            add(entry.display, CuratedManifest.load(manifestFile: entry.manifestFile)?.tasks ?? [])
        }
        for manifest in CuratedManifest.installedManifests() where manifest.kind == "provider" || manifest.kind == "system" {
            add(manifest.display, manifest.tasks ?? [])
        }
        let claimable = claimable(catalog)
        for task in TaskCatalog.allTasks().map(\.name) {
            for slot in FlowEditorModel.candidateModels(for: task, catalog: catalog, claimableModelIDs: claimable) {
                add(slot.displayName, [task])
            }
        }
        return pairs.sorted { ($0.display, $0.task) < ($1.display, $1.task) }
    }

    private func menu(_ display: String?, _ task: String, _ catalog: [ModelEntry]) -> [String] {
        FlowRowInspectorView.knownSettingKeys(for: Row(task: task, model: display), catalog: catalog)
    }

    private func resolves(_ display: String, _ catalog: [ModelEntry]) -> Bool {
        if case .runnable = CatalogBridge.resolve(display, catalog: catalog) { return true }
        return false
    }

    // MARK: - Offered keys equal the rule

    @Test func everyModelAndTaskOffersExactlyTheRule() throws {
        let catalog = try Self.catalog()
        withAppleReady {
            let pairs = Self.pairs(catalog)
            #expect(pairs.count > 150, "the enumeration looks too small: \(pairs.count)")
            for pair in pairs {
                #expect(resolves(pair.display, catalog), "\(pair.display) doesn't resolve")
                #expect(menu(pair.display, pair.task, catalog) == Self.expected(pair.display, pair.task),
                        "\(pair.display) / \(pair.task)")
            }
        }
    }

    /// Apple's system slot reads a row's settings only through the frame (`runAppleFoundationFrame`): each key it
    /// offers renders.
    @Test func everyKeyOfferedForAppleIsAcceptedByItsFrame() throws {
        let catalog = try Self.catalog()
        try withAppleReady {
            var offering: [String] = []
            for pair in Self.pairs(catalog) where pair.display == Self.apple {
                let keys = menu(pair.display, pair.task, catalog)
                guard !keys.isEmpty else { continue }
                offering.append(pair.task)
                let desc = try #require(TaskCatalog.get(pair.task))
                let frame = try FrameRenderer.loadFrame(named: FramePreview.frameFileName(refName: desc.refName))
                let asset = Asset(items: [Item(kind: .text, value: "Guten Tag", path: nil, sourceText: nil)])
                let prompt = try FrameRenderer.render(frameText: frame, settings: "to=fr", assets: [asset])
                #expect(keys == ["to"] && prompt.contains("Target language: fr"), "\(pair.task)")
            }
            #expect(offering == ["Translate"])
        }
    }

    @Test func keysNoCodeReadsAreNotOffered() throws {
        let catalog = try Self.catalog()
        for display in ["olmOCR-2 7B", "dots.ocr", "GLM-OCR", "PaddleOCR-VL-1.5", "Granite Docling V2 500M"] {
            #expect(menu(display, "OCR", catalog) == [], "\(display)")
        }
        let klein = menu("FLUX.2 Klein 4B", "Generate Image", catalog)
        for key in ["guidance", "negative", "lora", "controlnet", "preview"] { #expect(!klein.contains(key), "\(key)") }
    }

    @Test func generateSoundNeverOffersASizeAndSpeakNeverOffersALanguage() throws {
        let catalog = try Self.catalog()
        let pairs = Self.pairs(catalog)
        for pair in pairs where pair.task == "Generate Sound" {
            let keys = menu(pair.display, pair.task, catalog)
            #expect(!keys.contains("width") && !keys.contains("height"), "\(pair.display)")
        }
        for pair in pairs where pair.task == "Speak" {
            #expect(!menu(pair.display, pair.task, catalog).contains("lang"), "\(pair.display)")
        }
        #expect(menu("ACE-Step 1.5", "Generate Sound", catalog) == ["seed", "steps"])   // SM-AS-5
    }

    @Test func aFramedTaskReadsOnlyTheFramePlaceholdersTheListNames() throws {
        let placeholder = try NSRegularExpression(pattern: #"\{settings\.([A-Za-z_][A-Za-z0-9_]*)\}"#)
        var framesChecked = 0
        for desc in TaskCatalog.allTasks() where desc.refKind == .frame {
            let name = FramePreview.frameFileName(refName: desc.refName)
            guard let text = try? FrameRenderer.loadFrame(named: name) else { continue }
            framesChecked += 1
            let ns = text as NSString
            let found = placeholder.matches(in: text, range: NSRange(location: 0, length: ns.length))
                .map { ns.substring(with: $0.range(at: 1)) }
            #expect(found == FrameRenderer.settingKeys(forFrame: desc.refName), "\(desc.name)")
        }
        #expect(framesChecked >= 14)
    }

    // MARK: - No model, unresolved model

    @Test func aModelRowWithNoModelAsksForOne() throws {
        let catalog = try Self.catalog()
        #expect(RowSettingKeys.chooseModelMessage == "Choose a model first")
        for desc in TaskCatalog.allTasks() where desc.taskClass == .model && desc.name != "Text to Table" {
            #expect(RowSettingKeys.needsModelChoice(for: Row(task: desc.name)), "\(desc.name)")
            #expect(menu(nil, desc.name, catalog) == [], "\(desc.name)")
        }
        #expect(!RowSettingKeys.needsModelChoice(for: Row(task: "Text to Table")))
        #expect(menu(nil, "Text to Table", catalog) == ["expected"])
        #expect(!RowSettingKeys.needsModelChoice(for: Row(task: "Sort")))
        #expect(!RowSettingKeys.needsModelChoice(for: Row(task: "Summarize", model: "Qwen3 8B")))
    }

    @Test func aNameThatDoesNotResolveOffersNothing() throws {
        let catalog = try Self.catalog()
        for (display, task) in [("Kein Modell", "Summarize"), ("Kein Modell", "Transcribe"),
                                ("Kein Modell", "Text to Table"), ("unbekannt @ nirgends", "Generate")] {
            #expect(menu(display, task, catalog) == [], "\(display) / \(task)")
            #expect(!RowSettingKeys.needsModelChoice(for: Row(task: task, model: display)))
        }
    }

    // MARK: - SM-AS-3, SM-AS-4, SM-AS-6 at model level

    func editor(_ catalog: [ModelEntry]) throws -> FlowEditorModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-as3-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = FlowEditorModel(name: "AS3", document: FlowDocument(version: "0.8", rows: []),
                                    workspace: FlowWorkspace(root: root), sampleSourceDir: nil)
        model.modelCatalog = catalog
        model.claimableModelIDs = Self.claimable(catalog)
        return model
    }

    @Test func newRedactAndAlignRowsGetAModelAndOfferTheirOneKey() throws {
        let catalog = try Self.catalog()
        for (task, key) in [("Redact", "only"), ("Align", "lang")] {
            let model = try editor(catalog)
            model.add(task: task)
            let row = try #require(model.document.rows.last)
            #expect(row.model != nil, "\(task)")
            #expect(FlowRowInspectorView.knownSettingKeys(for: row, catalog: catalog) == [key], "\(task)")
        }
    }

    @Test func choosingAModelOnASummarizeRowBringsItsKeys() throws {
        let catalog = try Self.catalog()
        let model = try editor(catalog)
        model.add(task: "Summarize")
        let id = try #require(model.document.rows.last?.id)
        model.setModel(nil, for: id)
        #expect(RowSettingKeys.needsModelChoice(for: try #require(model.row(withID: id))))
        model.setModel("Qwen3 8B", for: id)
        let row = try #require(model.row(withID: id))
        #expect(!RowSettingKeys.needsModelChoice(for: row))
        #expect(FlowRowInspectorView.knownSettingKeys(for: row, catalog: catalog) == ["max_tokens", "temperature"])
    }

    // MARK: - Changing the model drops what the new one doesn't offer

    private func translateRow(_ catalog: [ModelEntry]) throws -> (FlowEditorModel, UUID) {
        let model = try editor(catalog)
        model.add(task: "Translate")
        let id = try #require(model.document.rows.last?.id)
        model.setModel("TranslateGemma 4B", for: id)
        model.selectedRowID = id
        return (model, id)
    }

    @Test func aModelChangeDropsPendingFieldsTheNewModelDoesNotOffer() throws {
        let catalog = try Self.catalog()
        let (model, id) = try translateRow(catalog)
        model.chooseSetting("to", for: id)
        model.chooseSetting("temperature", for: id)

        model.setModel("Qwen3 8B", for: id)

        #expect(model.settingFieldKeys(for: id) == ["temperature"])
        // The dropped field's text field may still report as it is torn down.
        model.editSettingField("to", text: "", for: id)
        #expect(model.settingFieldKeys(for: id) == ["temperature"])
        #expect(model.row(withID: id)?.settings == nil)

        model.setModel(nil, for: id)
        #expect(model.settingFieldKeys(for: id) == [])
    }

    @Test func aModelChangeKeepsWrittenSettings() throws {
        let catalog = try Self.catalog()
        let (model, id) = try translateRow(catalog)
        model.chooseSetting("to", for: id)
        model.editSettingField("to", text: "fr", for: id)

        model.setModel("Qwen3 8B", for: id)

        #expect(model.row(withID: id)?.settings == "to=fr")
        #expect(model.settingFieldKeys(for: id) == ["to"])
    }

    @Test func undoingAModelChangeAlsoDropsWhatTheRestoredModelDoesNotOffer() throws {
        let catalog = try Self.catalog()
        let (model, id) = try translateRow(catalog)
        model.setModel("Qwen3 8B", for: id)
        model.setModel("Ministral 3B", for: id)
        model.chooseSetting("to", for: id)
        #expect(model.settingFieldKeys(for: id) == ["to"])

        model.undo()   // back to Qwen3 8B, which refuses `to=`

        #expect(model.row(withID: id)?.model == "Qwen3 8B")
        #expect(model.settingFieldKeys(for: id) == [])
    }

    @Test func anEditThatLeavesTheModelAloneKeepsPendingFields() throws {
        let catalog = try Self.catalog()
        let (model, id) = try translateRow(catalog)
        model.chooseSetting("to", for: id)
        model.chooseSetting("temperature", for: id)
        model.editSettingField("temperature", text: "0.2", for: id)
        #expect(model.settingFieldKeys(for: id) == ["to", "temperature"])
    }

    // MARK: - No offered key is refused by its own row

    /// A legal value, taken from the manifest's enum or range where it has one.
    func legalValue(_ key: String, _ display: String, _ task: String) throws -> String {
        let samples = ["seed": "7", "strength": "0.5", "width": "512", "height": "512", "steps": "4", "scale": "2", "quantize": "8",
                       "top_k": "3", "max_tokens": "256", "temperature": "0.3", "speed": "1.2", "trim_silence": "true",
                       "query": "\"Rechnung\"", "expected": "\"Name, Datum\"", "to": "fr", "only": "email", "lang": "de",
                       "voice": display == "OmniVoice" ? "\"female, low pitch\"" : "af_heart", "texture_size": "512", "face_target": "50000",
                       "target": "sales", "horizon": "2", "time": "month", "quantiles": "0.1,0.5,0.9"]
        let sample = try #require(samples[key], "no sample value for \(key) (\(display) / \(task))")
        let manifest = CatalogBridge.entry(for: display).flatMap { CuratedManifest.load(manifestFile: $0.manifestFile) }
        guard let spec = manifest?.settings[key] else { return sample }
        switch spec.type {
        case "enum":
            let values = spec.values ?? []
            return values.contains(sample) ? sample : try #require(values.first)
        case "number":
            let wanted = try #require(Double(sample))
            let value = min(max(wanted, spec.min ?? wanted), spec.max ?? wanted)
            return value == wanted ? sample : String(Int(value))
        default:
            return sample
        }
    }

    private func settingsVariants(_ keys: [String], _ display: String, _ task: String) throws -> [String] {
        let tokens = try keys.map { "\($0)=\(try legalValue($0, display, task))" }
        // The keys a row can't run without go along with every other key.
        let needed = display == "TranslateGemma 4B" ? ["to="]
            : ["Rerank": ["query="], "Forecast": ["target=", "horizon="]][task] ?? []
        let required = tokens.filter { token in needed.contains { token.hasPrefix($0) } }
        return tokens.map { token in (required.filter { $0 != token } + [token]).joined(separator: "; ") }
            + [tokens.joined(separator: "; ")]
    }

    func inputs(for desc: TaskDescriptor, in dir: URL) throws -> [Asset] {
        func text(_ values: [String]) -> Asset {
            Asset(items: values.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
        }
        switch desc.refName {
        case "engines.asr.transcribe", "engines.asr.align":
            let url = dir.appendingPathComponent("ton.wav")
            try AudioWriter.writeWAV(AudioBuffer(samples: [Float](repeating: 0, count: 1600), sampleRate: 16_000), to: url)
            let audio = Asset(items: [Item(kind: .audio, value: nil, path: url, sourceText: nil)])
            return desc.refName == "engines.asr.align" ? [audio, text(["Guten Tag"])] : [audio]
        case "engines.diffusion.upscale":
            let url = dir.appendingPathComponent("bild.png")
            let image = try Self.pixel()
            try #require(PNGEncoder.pngData(from: image)).write(to: url)
            return [Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)])]
        case PhotoEditRow.refName:
            let url = dir.appendingPathComponent("foto.png")
            try Klein3hReal.writePNG(KleinEdit.photo(96, 64), to: url)
            return [Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)]), text(["Mach das Fahrrad blau."])]
        case "engines.forecast.forecast":
            let rows: [[Any?]] = [["2025-01", 10], ["2025-02", 12], ["2025-03", 14]]
            return [Asset(items: [try TableTool.tableItem(columns: ["month", "sales"], rows: rows, in: dir)])]
        case "engines.rerank.rerank":
            return [text(["Rechnung für Müller", "Wetterbericht"])]
        case "frames/Revise.frame.txt", "frames/Verify.frame.txt":       // both read a second input
            return [text(["Guten Tag, Herr Müller."]), text(["Kürzer."])]
        default:
            return [text(["Guten Tag, Herr Müller."])]
        }
    }

    private static func pixel() throws -> CGImage {
        let context = try #require(CGContext(data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        return try #require(context.makeImage())
    }

    private func cannedResult(for desc: TaskDescriptor) throws -> Media {
        switch desc.refName {
        case "engines.tts.speak", "engines.diffusion.generate_sound":
            return .audio(AudioBuffer(samples: [0, 0], sampleRate: 16_000))
        case "engines.diffusion.generate_image", "engines.diffusion.upscale", PhotoEditRow.refName:
            return .image(ImageMedia(cgImage: try Self.pixel()))
        case "engines.asr.align": return .text("text,start,end\nGuten,0.000,0.500\n")
        case "engines.rerank.rerank": return .text("0.5")
        default: return .text("no")
        }
    }

    /// Served by the executor, but with no stage that turns a stub's result into their own asset kind: checked at the
    /// settings reader and the module's `makeStage`.
    private static let readerOnly: Set<String> = ["Init Latent", "Encode Latent", "Decode Latent"]

    /// Local models: the whole `RealExecutor.execute` dispatch, with the module's real `makeStage` (which builds a stage
    /// from the settings and loads nothing) and a stub for the run. Provider: `providerMaxTokens` and the frame. System:
    /// the frame. No weights, no network.
    @Test func everyOfferedKeyIsAcceptedByItsOwnRow() async throws {
        let catalog = try Self.catalog()
        let registry = Self.registry()
        let sdks: [String: any ModelSDK] = Dictionary(uniqueKeysWithValues: catalog.compactMap { model in
            registry.bestModule(for: model).map { (model.id, $0.sdk) }
        })
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-as3-run-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var checked = 0

        for pair in Self.pairs(catalog) {
            let keys = menu(pair.display, pair.task, catalog)
            guard !keys.isEmpty else { continue }
            let desc = try #require(TaskCatalog.get(pair.task))
            for settings in try settingsVariants(keys, pair.display, pair.task) {
                let row = Row(task: pair.task, model: pair.display, settings: settings)
                let label: Comment = "\(pair.display) / \(pair.task) / \(settings)"
                guard case .runnable(let slot, _, _) = CatalogBridge.resolve(pair.display, catalog: catalog) else { continue }
                checked += 1
                do {
                    switch slot {
                    case .system:
                        let prompt = try FramePreview.render(task: pair.task, refName: desc.refName, settings: settings,
                                                             assets: try inputs(for: desc, in: dir), tags: [])
                        #expect(prompt.contains("fr"), label)
                    case .provider(let ref):
                        _ = try RealExecutor.providerMaxTokens(ref, row: row, path: "2")
                    case .cataloged(let entry):
                        let result = try cannedResult(for: desc)
                        let executor = RealExecutor(
                            workspace: FlowWorkspace(root: dir), flowID: "as3", blobDirectory: dir,
                            makeModelStage: { model, config in
                                if let sdk = sdks[model.id] {
                                    try await MainActor.run { _ = try sdk.makeStage(for: model, config: config) }
                                }
                                return AS3Stub(result: result)
                            },
                            installedModelIDs: Set(catalog.map(\.id)), catalog: catalog,
                            detectLanguage: { _ in "de" },
                            forecast: { _, request in
                                let levels = ForecastRequest.modelQuantileLevels
                                return Chronos2Forecast(
                                    history: request.values,
                                    quantiles: Array(repeating: levels, count: request.horizon),
                                    horizon: request.horizon, quantileLevels: levels, droppedPointCount: 0)
                            })
                        if Self.readerOnly.contains(pair.task) {
                            let config = try executor.stageConfig(for: desc, row: row, path: "2", model: entry)
                            _ = try sdks[entry.id]?.makeStage(for: entry, config: config)
                        } else {
                            _ = try await executor.execute(path: "2", row: row, inputs: try inputs(for: desc, in: dir),
                                                           transcript: nil, context: nil, usedFlowContent: nil)
                        }
                    }
                } catch {
                    Issue.record("refused: \(label.rawValue) — \(error)")
                }
            }
        }
        #expect(checked > 100, "too few rows were checked: \(checked)")
    }

    // MARK: - Translate `to=`

    /// `to=` is offered exactly where the row's real readers take it.
    @Test func translateOffersToExactlyWhereTheRowAcceptsIt() throws {
        let catalog = try Self.catalog()
        let executor = RealExecutor(workspace: FlowWorkspace(root: FileManager.default.temporaryDirectory), flowID: "as3",
                                    blobDirectory: FileManager.default.temporaryDirectory,
                                    makeModelStage: { _, _ in AS3Stub(result: .text("")) },
                                    installedModelIDs: [], catalog: catalog)
        var takes: [String] = [], refuses: [String] = []
        withAppleReady {
            // Every model a Translate row is offered, plus each provider: no provider manifest lists Translate, but a
            // `.cat` can still name one there.
            let providers = CuratedManifest.installedManifests().filter { $0.kind == "provider" }.map(\.display)
            #expect(!providers.isEmpty)
            let named = Self.pairs(catalog).filter { $0.task == "Translate" }.map(\.display) + providers.sorted()
            for display in named {
                guard case .runnable(let slot, _, _) = CatalogBridge.resolve(display, catalog: catalog) else {
                    Issue.record("\(display) doesn't resolve")
                    continue
                }
                let row = Row(task: "Translate", model: display, settings: "to=fr")
                let accepted: Bool
                do {
                    switch slot {
                    case .system:
                        let desc = try #require(TaskCatalog.get("Translate"))
                        let frame = try FrameRenderer.loadFrame(named: FramePreview.frameFileName(refName: desc.refName))
                        let asset = Asset(items: [Item(kind: .text, value: "Guten Tag", path: nil, sourceText: nil)])
                        let prompt = try FrameRenderer.render(frameText: frame, settings: row.settings, assets: [asset])
                        #expect(prompt.contains("Target language: fr"))   // the only reader; it checks no setting
                    case .provider(let ref):
                        _ = try RealExecutor.providerMaxTokens(ref, row: row, path: "2")
                    case .cataloged(let entry):
                        if entry.runnerKind == .translate {
                            _ = try TranslateRowRequest.resolve(settings: row.settings, inputText: "Guten Tag") { _ in "de" }
                            _ = try executor.llmRunConfig(.default, model: row.model,
                                                          rowSettings: TranslateRowRequest.engineSettings(row.settings), path: "2")
                        } else {
                            _ = try executor.llmRunConfig(.default, model: row.model, rowSettings: row.settings, path: "2")
                        }
                    }
                    accepted = true
                } catch {
                    accepted = false
                }
                #expect(menu(display, "Translate", catalog).contains("to") == accepted, "\(display)")
                if accepted { takes.append(display) } else { refuses.append(display) }
            }
        }
        print("AS-3 Translate to= taken by: \(takes.joined(separator: " | "))")
        print("AS-3 Translate to= refused by: \(refuses.joined(separator: " | "))")
        #expect(takes.contains("TranslateGemma 4B") && takes.contains(Self.apple))
        #expect(refuses.contains("Qwen3 8B") && refuses.contains("claude-sonnet @ anthropic"))
    }
}
