import Testing
import Foundation
import CoreGraphics
@testable import MLXUIKit

/// SH-4 (`RSI/DelegateSettingHelpContracts.md`) — help for the model rows: every key *Add a setting…* offers on any
/// (task, model) has it, its numbers come from the row's manifest or the code that decides them, every sample is taken
/// by the row's own reader, and each sentence about behaviour is held to the reader. No weights, no network.
@MainActor
struct CatFlowSettingHelpModelRowsTests {

    // MARK: - fixtures

    private struct Written {
        let row: Row
        let key: String
        let help: SettingHelp
        let reading: ModelRowReading
        var task: String { row.task ?? "" }
        var name: String { "\(row.model ?? "-") / \(row.task ?? "") / \(key)" }
    }

    private func catalog() throws -> [ModelEntry] { try CatFlowModelRowSettingKeysTests.catalog() }

    private func registry() -> ModelRegistry {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        return registry
    }

    private func withApple<T>(_ body: () throws -> T) rethrows -> T {
        try CatFlowModelRowSettingKeysTests().withAppleReady(body)
    }

    private var modelTasks: [String] {
        TaskCatalog.allTasks().filter { $0.taskClass == .model }.map(\.name).sorted()
    }

    /// Every model task with every model any row can name, with no model, and with a name that doesn't resolve.
    private func everyRow(_ catalog: [ModelEntry]) -> [Row] {
        let displays = Set(CatFlowModelRowSettingKeysTests.pairs(catalog).map(\.display)).sorted()
        return modelTasks.flatMap { task in
            (displays.map { Optional($0) } + [nil, "No Such Model"]).map { Row(task: task, model: $0) }
        }
    }

    /// The pairs the app serves or offers: AS-3's list, and `Text to Table` without a model.
    private func offeredRows(_ catalog: [ModelEntry]) -> [Row] {
        CatFlowModelRowSettingKeysTests.pairs(catalog).map { Row(task: $0.task, model: $0.display) }
            + [Row(task: "Text to Table")]
    }

    private func written(_ rows: [Row], _ catalog: [ModelEntry]) throws -> [Written] {
        var out: [Written] = []
        for row in rows {
            for key in RowSettingKeys.menu(for: row, catalog: catalog) {
                let name: Comment = "\(row.model ?? "-") / \(row.task ?? "") / \(key)"
                let help = try #require(SettingHelpCatalog.help(for: row, key: key, catalog: catalog), name)
                let reading = try #require(RowSettingKeys.modelReading(for: row, catalog: catalog), name)
                out.append(Written(row: row, key: key, help: help, reading: reading))
            }
        }
        return out
    }

    private func entries() throws -> [Written] {
        let catalog = try catalog()
        let out = try withApple { try written(offeredRows(catalog), catalog) }
        #expect(out.count > 200, "the enumeration looks too small: \(out.count)")
        return out
    }

    private func entry(_ model: String?, _ task: String, _ key: String) throws -> SettingHelp {
        let catalog = try catalog()
        return try withApple {
            try #require(SettingHelpCatalog.help(for: Row(task: task, model: model), key: key, catalog: catalog),
                         "\(model ?? "-") / \(task) / \(key)")
        }
    }

    private func model(_ display: String) throws -> ModelEntry {
        let catalog = try catalog()
        guard case .runnable(.cataloged(let entry), _, _) = CatalogBridge.resolve(display, catalog: catalog) else {
            throw FlowError.stageFailure(row: display, message: "\(display) isn't a catalog model")
        }
        return entry
    }

    private func provider(_ display: String) throws -> ProviderModelRef {
        let catalog = try catalog()
        guard case .runnable(.provider(let ref), _, _) = CatalogBridge.resolve(display, catalog: catalog) else {
            throw FlowError.stageFailure(row: display, message: "\(display) isn't a provider model")
        }
        return ref
    }

    private func manifest(_ display: String) throws -> CuratedManifest {
        let entry = try #require(CatalogBridge.entry(for: display), "\(display)")
        return try #require(CuratedManifest.load(manifestFile: entry.manifestFile), "\(display)")
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-sh4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func executor() throws -> RealExecutor {
        let dir = try temporaryDirectory()
        return RealExecutor(workspace: FlowWorkspace(root: dir), flowID: "sh4", blobDirectory: dir,
                            makeModelStage: { _, _ in throw FlowError.stageFailure(row: "sh4", message: "no stage") },
                            installedModelIDs: [], catalog: try catalog())
    }

    private func config(_ display: String, _ task: String, _ settings: String?) throws -> StageConfig {
        let desc = try #require(TaskCatalog.get(task))
        return try executor().stageConfig(for: desc, row: Row(task: task, model: display, settings: settings),
                                          path: "2", model: try model(display))
    }

    private func stage(_ display: String, _ task: String, _ settings: String?) throws -> any PipelineStage {
        let model = try model(display)
        let sdk = try #require(registry().bestModule(for: model)?.sdk, "\(display)")
        return try sdk.makeStage(for: model, config: try config(display, task, settings))
    }

    private func llm(_ display: String, _ settings: String?) throws -> StageConfig {
        try executor().llmRunConfig(.default, model: display, rowSettings: settings, path: "2")
    }

    private func translatePrompt(_ settings: String?) throws -> String {
        let desc = try #require(TaskCatalog.get("Translate"))
        let asset = Asset(items: [Item(kind: .text, value: "Guten Tag", path: nil, sourceText: nil)])
        return try FramePreview.render(task: "Translate", refName: desc.refName, settings: settings,
                                       assets: [asset], tags: [])
    }

    private func appDirectory() -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI")
    }

    private func source(_ path: String) throws -> String {
        try String(contentsOf: appDirectory().appendingPathComponent(path), encoding: .utf8)
    }

    private func quoted(_ key: String, _ value: String) -> String { "\(key)=\"\(value)\"" }

    private func number(_ value: Double) -> String {
        value == value.rounded() ? String(Int(value)) : String(value)
    }

    // MARK: - 5: coverage

    @Test func theTodoListIsEmpty() {
        #expect(SettingHelpCatalog.todo.isEmpty)
        #expect(SettingHelpCatalog.todo.count == 0)
    }

    /// Every model task with every model: help for each offered key, and for none of the keys offered elsewhere.
    @Test func helpExistsForEveryOfferedKeyAndForNoOther() throws {
        let catalog = try catalog()
        withApple {
            let rows = everyRow(catalog)
            let menus = rows.map { RowSettingKeys.menu(for: $0, catalog: catalog) }
            let every = Set(menus.flatMap { $0 })
            #expect(every == ["expected", "face_target", "height", "horizon", "lang", "max_tokens", "only", "quantiles",
                              "quantize", "query", "scale", "seed", "speed", "steps", "strength", "target", "temperature",
                              "texture_size", "time", "to", "top_k", "trim_silence", "voice", "width"])
            var offering = 0
            for (row, menu) in zip(rows, menus) {
                if !menu.isEmpty { offering += 1 }
                for key in every {
                    let help = SettingHelpCatalog.help(for: row, key: key, catalog: catalog)
                    let name: Comment = "\(row.model ?? "-") / \(row.task ?? "") / \(key)"
                    #expect((help != nil) == menu.contains(key), name)
                    if let help { #expect(help.key == key, name) }
                }
            }
            #expect(offering > 600, "too few rows offer a key: \(offering)")
        }
    }

    /// `modelReading` and `menu` are the same branches: a path wherever there are keys, with only that path's keys.
    @Test func thePathLookupAgreesWithTheMenuForEveryTaskAndModel() throws {
        let catalog = try catalog()
        let allowed: [ModelRowReading.Path: Set<String>] = [
            .textToTable: ["expected"], .system: ["to"], .provider: ["to", "max_tokens"], .align: ["lang"],
            .translate: ["to", "max_tokens", "temperature"], .redact: ["only"],
            .frame: ["to", "max_tokens", "temperature"], .rerank: ["query", "top_k"],
            .speak: ["voice", "speed", "trim_silence", "seed"], .transcribe: ["lang"],
            .generate: ["max_tokens", "temperature"],
            .diffusion: ["seed", "width", "height", "steps", "scale", "quantize"],
            .photoEdit: ["seed", "width", "height", "steps", "strength", "quantize"],
            .mesh: ["seed", "texture_size", "face_target"],
            .forecast: ["target", "horizon", "time", "quantiles"],
        ]
        withApple {
            for row in everyRow(catalog) {
                let name: Comment = "\(row.model ?? "-") / \(row.task ?? "")"
                let menu = RowSettingKeys.menu(for: row, catalog: catalog)
                guard let reading = RowSettingKeys.modelReading(for: row, catalog: catalog) else {
                    #expect(menu.isEmpty, name)
                    continue
                }
                #expect(Set(menu).isSubset(of: allowed[reading.path] ?? []), name)
                #expect((reading.provider != nil) == (reading.path == .provider), name)
                guard let display = row.model else {
                    #expect(reading.path == .textToTable && reading.model == nil, name)
                    continue
                }
                guard case .runnable(let slot, _, _) = CatalogBridge.resolve(display, catalog: catalog) else {
                    Issue.record("a path for a name that doesn't resolve: \(name.rawValue)")
                    continue
                }
                switch slot {
                case .system: #expect(reading.path == .system && reading.model == nil, name)
                case .provider(let ref): #expect(reading.provider == ref && reading.manifest == ref.manifest, name)
                case .cataloged(let model): #expect(reading.model?.id == model.id, name)
                }
            }
        }
        let tool = Row(task: "Split")
        #expect(RowSettingKeys.modelReading(for: tool, catalog: catalog) == nil)
    }

    @Test(arguments: [
        ("apple-foundation @ system", "Translate", ModelRowReading.Path.system),
        ("claude-sonnet @ anthropic", "Generate", .provider),
        ("TranslateGemma 4B", "Translate", .translate),
        ("Privacy Filter", "Redact", .redact),
        ("Qwen3 Aligner 0.6B", "Align", .align),
        ("Qwen3 8B", "Summarize", .frame),
        ("Qwen3 8B", "Generate", .generate),
        ("Qwen3 8B", "Text to Table", .textToTable),
        ("Kokoro 82M", "Speak", .speak),
        ("OmniVoice", "Speak", .speak),
        ("Whisper Small", "Transcribe", .transcribe),
        ("FLUX.2 Klein 4B", "Generate Image", .diffusion),
        ("FLUX.2 Klein 4B", "Edit Image", .photoEdit),
        ("FLUX.2 Klein 4B", "Instruct Edit", .photoEdit),
        ("Chronos-2", "Forecast", .forecast),
    ])
    func theRowTakesThePathTheExecutorTakes(display: String, task: String, path: ModelRowReading.Path) throws {
        let catalog = try catalog()
        withApple {
            let row = Row(task: task, model: display)
            #expect(RowSettingKeys.modelReading(for: row, catalog: catalog)?.path == path)
        }
    }

    // MARK: - shape, markdown, citations

    @Test func everyEntryIsComplete() throws {
        for entry in try entries() {
            let help = entry.help
            let name: Comment = "\(entry.name)"
            #expect(!help.summary.isEmpty && help.summary.hasSuffix("."), name)
            #expect(help.summary.split(whereSeparator: \.isNewline).count == 1, name)
            #expect(!help.howTheRowUsesIt.isEmpty && !help.format.isEmpty && !help.defaultValue.text.isEmpty, name)
            #expect((1...3).contains(help.examples.count), name)
            #expect(help.examples.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }, name)
            #expect(Set(help.examples).count == help.examples.count, name)
            #expect(!help.readAt.isEmpty, name)
        }
    }

    @Test func theProseSurvivesItsMarkdown() throws {
        let prose = Set(try entries().flatMap { entry in
            [entry.help.summary, entry.help.howTheRowUsesIt, entry.help.format, entry.help.defaultValue.text]
                + entry.help.knownIssues
        })
        for line in prose {
            #expect(String(SettingHelpText.markdown(line).characters) == line.replacingOccurrences(of: "`", with: ""),
                    "\(line)")
        }
    }

    @Test func everyCitationPointsAtTheLineItNames() throws {
        var files: [String: [String]] = [:]
        let helpSource = try source("FlowKit/SettingHelp.swift")
        func count(_ needle: String) -> Int { helpSource.components(separatedBy: needle).count - 1 }
        let constants = [
            "TranslateGemmaLanguages.maxOutputTokens": "\(TranslateGemmaLanguages.maxOutputTokens) tokens, whatever "
                + "is set.",
            "KokoroEngine.defaultVoice": "`\(KokoroEngine.defaultVoice)`",
            "RealExecutor.defaultSpeakSpeed": "1, normal speed",
            "RealExecutor.defaultTranscribeLanguage": "`\(RealExecutor.defaultTranscribeLanguage)`, English",
            "Flux2KleinRunSettings.defaultSize": "\(Flux2KleinRunSettings.defaultSize) pixels",
            "Flux2KleinRunSettings.defaultSteps": "\(Flux2KleinRunSettings.defaultSteps) steps",
            "Flux2KleinRunSettings.defaultQuantize": "`\(Flux2KleinRunSettings.defaultQuantize)`",
            "Flux2KleinEditMode.defaultStrength": "`\(Flux2KleinEditMode.defaultStrength)`",
            "AceStepSamplerConfig().steps": "\(AceStepSamplerConfig().steps) steps",
            "SeedVR2SDK.defaultScale": "\(SeedVR2SDK.defaultScale) times",
            "PrivacyFilterCategory.allCases": "All 8 kinds: `person`, `email`, `phone`, `url`, `address`, `date`, "
                + "`account`, `secret`.",
            "ForcedAlignerEngine.defaultLanguageCode": "`\(ForcedAlignerEngine.defaultLanguageCode)`, English",
            "Trellis2Engine.Settings().textureSize": "\(Trellis2Engine.Settings().textureSize) pixels",
            "Trellis2Engine.Settings().faceTarget": "\(Trellis2Engine.Settings().faceTarget) triangles",
            "ForecastRequest.defaultQuantileLevels": "`0.1,0.5,0.9`",
        ]
        var named: Set<String> = []
        for entry in try entries() {
            for site in entry.help.readAt {
                let lines = try files[site.file] ?? source(site.file).components(separatedBy: "\n")
                files[site.file] = lines
                let found = try #require(lines.indices.contains(site.line - 1) ? lines[site.line - 1] : nil,
                                         "\(site.file):\(site.line) doesn't exist")
                #expect(found.contains(site.token), "\(entry.name): \(site.file):\(site.line) has no \(site.token)")
            }
            if case .constant(let shown, let symbol) = entry.help.defaultValue {
                named.insert(symbol)
                #expect(shown == constants[symbol], "\(entry.name): \(symbol)")
                #expect(count(symbol) > count("\"\(symbol)\""), "\(entry.name): \(symbol) is only named")
            }
        }
        #expect(named == Set(constants.keys))
    }

    // MARK: - samples: *Use*

    /// The rows above a target, tried in turn: a model row's inputs differ by task.
    private func upstream() -> [(rows: [Row], named: Bool)] {
        let words = Row(task: "Template", settings: "\"x\"")
        let more = Row(task: "Template", settings: "\"y\"")
        let picture = Row(task: "Read Image", settings: "foto.png")
        let mask = Row(task: "Read Image", settings: "maske.png")
        let sound = Row(task: "Read Audio", settings: "rede.wav")
        let list = Row(task: "Read Files", settings: "docs")
        let table = Row(task: "Read CSV", settings: "umsatz.csv")
        let latent = Row(task: "Init Latent", model: "FLUX.2 Klein 4B")
        let checkpoint = Row(task: "Load Checkpoint", model: "FLUX.2 Klein 4B")
        return [([words], false), ([picture], false), ([sound], false), ([list], false), ([], false),
                ([sound, words], true), ([picture, words], true), ([picture, mask, words], true),
                ([words, more], true), ([latent], false), ([checkpoint], false), ([table], false)]
    }

    private func editor(_ rows: [Row], flags: [CapabilityFlag]) throws -> FlowEditorModel {
        FlowEditorModel(name: "SH4",
                        document: FlowDocument(version: "0.8", headerKeyword: "mlxflow", rows: rows,
                                               flags: Set(flags), flagsOrder: flags),
                        workspace: FlowWorkspace(root: try temporaryDirectory()), sampleSourceDir: nil)
    }

    private func scalars(_ text: String?) -> [Unicode.Scalar]? { text.map { Array($0.unicodeScalars) } }

    @Test func everySampleUsedOnItsRowReadsBackInOneStepAndLeavesTheRowClean() throws {
        let installed = CuratedManifest.installedFlowRegistry()
        func codes(_ model: FlowEditorModel) throws -> [String] {
            FlowValidator.checkFlow(try CatParser.parseForValidation(model.catText), registry: installed).map(\.code)
        }
        var placed: [String: Int] = [:]
        var unpinned: Set<String> = []
        var used = 0
        for entry in try entries() {
            let flags: [CapabilityFlag] = entry.reading.path == .provider ? [.offdevice] : []
            let place = "\(entry.row.model ?? "-") / \(entry.task)"
            for example in entry.help.examples {
                let name: Comment = "\(entry.name) / \(example)"
                func attempt(_ index: Int) throws -> (FlowEditorModel, Row, before: [String], after: [String]) {
                    let candidate = upstream()[index]
                    let target = Row(task: entry.task, model: entry.row.model,
                                     refs: candidate.named ? candidate.rows.map { .rowRef($0.id) } : [])
                    let model = try editor(candidate.rows + [target], flags: flags)
                    model.selectedRowID = target.id
                    let before = try codes(model)
                    model.useSettingSample(entry.key, text: example, for: target.id)
                    return (model, target, before, try codes(model))
                }
                // E104 (the `models:` section pins no id) is about the model's name, with or without a setting. The rows
                // above must feed the target before the setting too: the check stops asking about a row's input once
                // the row holds any setting.
                func clean(_ index: Int) throws -> Bool { try attempt(index).before.allSatisfy { $0 == "E104" } }
                let index: Int
                if let known = placed[place] {
                    index = known
                } else {
                    index = try upstream().indices.first(where: clean) ?? 0
                    placed[place] = index
                }
                let (model, target, before, after) = try attempt(index)
                used += 1
                #expect(after.allSatisfy { $0 == "E104" }, "\(entry.name) / \(example): \(after)")
                #expect(after == before, "\(entry.name) / \(example): \(before) became \(after)")
                if after.contains("E104") { unpinned.insert(entry.row.model ?? "-") }
                #expect(scalars(FlowSettings(model.row(withID: target.id)?.settings).value(for: entry.key))
                        == scalars(example), name)
                #expect(model.settingFieldKeys(for: target.id) == [entry.key], name)
                #expect(model.undoStack.count == 1, name)
                let saved = try #require(try CatParser.parse(model.catText).rows.last?.settings, name)
                #expect(scalars(FlowSettings(saved).value(for: entry.key)) == scalars(example), name)
                model.undo()
                #expect(model.row(withID: target.id)?.settings == nil, name)
            }
        }
        #expect(used > 400, "too few samples were used: \(used)")
        #expect(unpinned == ["Devstral-Small-2-24B-Instruct-2512", "Qwen2.5-14B-Instruct", "Ternary-Bonsai-27B",
                             "Z-Image Turbo (4-bit)", "claude-sonnet @ anthropic", "deepseek-v4-flash @ deepseek",
                             "gpt-5.6-luna @ openai"], "\(unpinned.sorted())")
    }

    // MARK: - samples: the row's own reader

    /// Every sample is legal under every installed manifest that declares its key. `voice` is the exception: a name for
    /// Kokoro and a description for OmniVoice, so each model's samples are checked against its own manifest.
    @Test func everySampleIsLegalInEveryManifestThatDeclaresItsKey() throws {
        var samples: [String: Set<String>] = [:]
        var voices: [String: Set<String>] = [:]
        for entry in try entries() {
            if entry.key == "voice", let display = entry.row.model { voices[display, default: []].formUnion(entry.help.examples) }
            else { samples[entry.key, default: []].formUnion(entry.help.examples) }
        }
        #expect(Set(voices.keys) == ["Kokoro 82M", "OmniVoice"])
        var checked = 0
        for manifest in CuratedManifest.installedManifests() {
            for (key, values) in samples.merging(["voice": voices[manifest.display] ?? []], uniquingKeysWith: { $1 }) where manifest.settings[key] != nil {
                for value in values {
                    checked += 1
                    #expect(throws: Never.self, "\(manifest.display) / \(key) / \(value)") {
                        _ = try manifest.resolveEngineSettings(quoted(key, value), rowLabel: "2")
                    }
                }
            }
        }
        #expect(checked > 60, "too few: \(checked)")
    }

    @Test func everySampleDoesWhatItsRowsReaderSays() throws {
        let registry = registry()
        let executor = try executor()
        var seen: Set<ModelRowReading.Path> = []
        for entry in try entries() {
            seen.insert(entry.reading.path)
            for example in entry.help.examples {
                let name: Comment = "\(entry.name) / \(example)"
                let settings = quoted(entry.key, example)
                switch entry.reading.path {
                case .speak, .diffusion, .photoEdit, .transcribe, .rerank, .mesh:
                    let desc = try #require(TaskCatalog.get(entry.task))
                    let model = try #require(entry.reading.model, name)
                    let whole = entry.key == "top_k" ? "query=x; \(settings)" : settings
                    let config = try executor.stageConfig(
                        for: desc, row: Row(task: entry.task, model: entry.row.model, settings: whole), path: "2",
                        model: model)
                    switch entry.key {
                    case "voice": #expect(config.voice == example, name)
                    case "speed": #expect(config.speed == Float(example), name)
                    case "trim_silence": #expect(config.trimSilence == Bool(example), name)
                    case "seed": #expect(config.seed == UInt64(example), name)
                    case "width": #expect(config.width == Int(example), name)
                    case "height": #expect(config.height == Int(example), name)
                    case "steps": #expect(config.steps == Int(example), name)
                    case "scale": #expect(config.scale == Int(example), name)
                    case "quantize": #expect(config.quantize == Int(example), name)
                    case "strength": #expect(config.strength == Double(example), name)
                    case "lang": #expect(config.language == example, name)
                    case "query": #expect(config.query == example, name)
                    case "top_k": #expect(config.topK == Int(example), name)
                    case "texture_size": #expect(config.meshTextureSize == Int(example), name)
                    case "face_target": #expect(config.meshFaceTarget == Int(example), name)
                    default: Issue.record("no check for \(name.rawValue)")
                    }
                    let sdk = try #require(registry.bestModule(for: model)?.sdk, name)
                    #expect(throws: Never.self, name) { _ = try sdk.makeStage(for: model, config: config) }
                case .frame, .generate, .translate:
                    let display = try #require(entry.row.model, name)
                    switch entry.key {
                    case "max_tokens": #expect(try llm(display, settings).maxTokens == Int(example), name)
                    case "temperature": #expect(try llm(display, settings).temperature == Float(example), name)
                    case "to" where entry.reading.path == .translate:
                        let code = try TranslateRowRequest.targetCode(settings: settings)
                        #expect(code == (example == "German" ? "de" : example), name)
                    case "to": #expect(try translatePrompt(settings).contains("Target language: \(example)"), name)
                    default: Issue.record("no check for \(name.rawValue)")
                    }
                case .provider:
                    let ref = try #require(entry.reading.provider, name)
                    if entry.key == "max_tokens" {
                        let row = Row(task: entry.task, model: entry.row.model, settings: settings)
                        #expect(try RealExecutor.providerMaxTokens(ref, row: row, path: "2") == Int(example), name)
                    } else {
                        #expect(try translatePrompt(settings).contains("Target language: \(example)"), name)
                    }
                case .system:
                    #expect(try translatePrompt(settings).contains("Target language: \(example)"), name)
                case .textToTable:
                    let names = example.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                    #expect(try TextToTableStage.parseExpected(settings) == names, name)
                case .redact:
                    #expect(throws: Never.self, name) {
                        _ = try executor.redactCategories(for: Row(task: "Redact", model: entry.row.model,
                                                                   settings: settings), path: "2")
                    }
                case .align:
                    #expect(try AlignRowRequest.languageCode(settings: settings, rowLabel: "2") == example, name)
                case .forecast:
                    let rows: [[Any?]] = (1 ... 4).map { [$0, $0, $0 * 10, $0 * 20] }
                    let needed = ["target": "sales", "horizon": "2"].filter { $0.key != entry.key }
                        .map { "\($0.key)=\($0.value)" }
                    let request = try ForecastRowRequest.make(
                        settings: (needed + [settings]).joined(separator: "; "),
                        columns: ["month", "date", "sales", "unit sales"], rows: rows, path: "2")
                    switch entry.key {
                    case "target": #expect(request.targetColumn == example, name)
                    case "horizon": #expect(request.horizon == Int(example), name)
                    case "time": #expect(request.timeColumn == example, name)
                    case "quantiles":
                        #expect(request.quantileLevels == example.split(separator: ",").compactMap { Double($0) }, name)
                    default: Issue.record("no check for \(name.rawValue)")
                    }
                }
            }
        }
        #expect(seen.count == 15, "a path had no sample checked: \(seen)")
    }

    @Test func noSampleLooksLikeASecretOrNamesMalay() throws {
        let banned = ["authorization", "bearer", "token", "api-key", "apikey", "x-api-key", "cookie", "password",
                      "secret", "malay"]
        for entry in try entries() where entry.reading.path != .redact {
            for example in entry.help.examples {
                for word in banned {
                    #expect(!example.lowercased().contains(word), "\(entry.name) / \(example)")
                }
            }
        }
    }

    // MARK: - 2: generation

    @Test func theRangeAllowedValuesAndDefaultAreTheManifestsOrTheCodes() throws {
        var checked: Set<String> = []
        for entry in try entries() {
            let help = entry.help
            let key = entry.key
            let name: Comment = "\(entry.name)"
            if help.howTheRowUsesIt.hasPrefix("It doesn't") { continue }
            let spec = entry.reading.manifest?.settings[key]
            var listed: String?
            if let low = spec?.min, let high = spec?.max { listed = "\(number(low)) to \(number(high))" }
            let fallback = spec?.defaultValue?.settingString
            func inRange() {
                for example in help.examples where example != "auto" {
                    let value = Double(example)
                    #expect(value.map { $0 >= (spec?.min ?? $0) && $0 <= (spec?.max ?? $0) } == true, name)
                }
            }
            func showsRange() throws {
                let range = try #require(listed, name)
                #expect(help.format.contains(range), name)
                inRange()
            }
            switch (entry.reading.path, key) {
            case (.frame, "max_tokens"), (.generate, "max_tokens"):
                try showsRange()
                #expect(help.defaultValue.text == "\(try #require(fallback, name)) tokens, from the model's settings file.",
                        name)
                #expect(try llm(entry.row.model ?? "", nil).maxTokens == Int(fallback ?? ""), name)
            case (.frame, "temperature"), (.generate, "temperature"):
                try showsRange()
                #expect(help.defaultValue.text == "\(try #require(fallback, name)), from the model's settings file.", name)
                #expect(try llm(entry.row.model ?? "", nil).temperature == Float(fallback ?? ""), name)
            case (.translate, "max_tokens"):
                try showsRange()
                #expect(help.defaultValue.text.hasPrefix("\(TranslateGemmaLanguages.maxOutputTokens) tokens"), name)
            case (.translate, "temperature"):
                try showsRange()
                #expect(help.defaultValue.text == "The model always works as at `0`, whatever is set.", name)
            case (.provider, "max_tokens"):
                try showsRange()
                #expect(help.defaultValue.text
                        == "\(try #require(fallback, name)) tokens, from the provider's settings file.", name)
                let ref = try #require(entry.reading.provider, name)
                let row = Row(task: entry.task, model: entry.row.model)
                #expect(try RealExecutor.providerMaxTokens(ref, row: row, path: "2") == Int(fallback ?? ""), name)
            case (.speak, "voice") where entry.row.model == OmniVoiceCheckpoint.display:
                #expect(OmniVoiceDesign.groups.flatMap(\.traits).allSatisfy { help.format.contains("`\($0)`") }, name)
                #expect(try help.examples.allSatisfy { try OmniVoiceDesign.normalized($0) == $0 }, name)
            case (.speak, "voice"):
                let values = try #require(spec?.values, name)
                #expect(help.format.contains(values.map { "`\($0)`" }.dropLast().joined(separator: ", ")), name)
                #expect(values.allSatisfy { help.format.contains("`\($0)`") }, name)
                #expect(help.examples.allSatisfy(values.contains), name)
                #expect(help.defaultValue.text == "`\(KokoroEngine.defaultVoice)`", name)
            case (.speak, "speed"):
                try showsRange()
                #expect(help.defaultValue.text
                        == "\(number(Double(RealExecutor.defaultSpeakSpeed))), normal speed", name)
            case (.speak, "trim_silence"):
                #expect(help.defaultValue.text.contains("says `\(try #require(fallback, name))`"), name)
                #expect(help.defaultValue.text.hasPrefix("Off"), name)
            case (.speak, "seed"), (.diffusion, "seed"), (.photoEdit, "seed"), (.mesh, "seed"):
                #expect(spec != nil, "a derived seed needs a manifest that declares it: \(entry.name)")
            case (.diffusion, "width"), (.diffusion, "height"):
                try showsRange()
                #expect(help.defaultValue.text == "\(Flux2KleinRunSettings.defaultSize) pixels", name)
                #expect(help.examples.allSatisfy { (Int($0) ?? 1) % 16 == 0 }, name)
            case (.photoEdit, "width"), (.photoEdit, "height"):
                try showsRange()
                #expect(help.defaultValue.text.contains("The photo's own shape"), name)
                #expect(help.examples.allSatisfy { (Int($0) ?? 1) % 16 == 0 }, name)
            case (.photoEdit, "strength"):
                #expect(listed == "0 to 1" && help.format.contains("from `0` to `1`"), name)
                #expect(fallback.flatMap(Double.init) == Flux2KleinEditMode.defaultStrength, name)
                #expect(help.examples.allSatisfy { (0 ... 1).contains(Double($0) ?? -1) }, name)
            case (.diffusion, "steps"), (.photoEdit, "steps"):
                let model = try #require(entry.reading.model, name)
                if AceStepSDK.claimsAceStep(model) {
                    let range = AceStepRunSettings.stepsRange
                    #expect(help.format.contains("from \(range.lowerBound) to \(range.upperBound)"), name)
                    #expect(listed == "\(range.lowerBound) to \(range.upperBound)", name)
                    #expect(help.defaultValue.text == "\(AceStepSamplerConfig().steps) steps", name)
                    inRange()
                } else if Flux2KleinBooking.isKlein(model) {
                    try showsRange()
                    #expect(help.defaultValue.text == "\(Flux2KleinRunSettings.defaultSteps) steps", name)
                }
            case (.diffusion, "scale"):
                try showsRange()
                #expect(help.defaultValue.text == "\(SeedVR2SDK.defaultScale) times", name)
                #expect(fallback.flatMap(Double.init) == Double(SeedVR2SDK.defaultScale), name)
            case (.diffusion, "quantize"), (.photoEdit, "quantize"):
                #expect(help.format.contains(try #require(listed, name)), name)
                #expect(help.defaultValue.text == "`\(Flux2KleinRunSettings.defaultQuantize)`", name)
                #expect(help.examples.allSatisfy { Flux2KleinQuantization.acceptedRowQuantize.contains(Int($0) ?? 0) },
                        name)
            case (.mesh, "texture_size"), (.mesh, "face_target"):
                try showsRange()
                #expect(fallback == String(key == "texture_size" ? Trellis2Engine.Settings().textureSize
                                                                  : Trellis2Engine.Settings().faceTarget), name)
            case (.forecast, "horizon"):
                try showsRange()
                #expect(listed == "\(ForecastRequest.horizonRange.lowerBound) to \(ForecastRequest.horizonRange.upperBound)",
                        name)
            case (.forecast, "quantiles"):
                #expect(help.defaultValue.text == "`\(try #require(fallback, name))`", name)
            case (.forecast, "target"), (.forecast, "time"), (.rerank, _), (.textToTable, _), (.translate, "to"), (.system, "to"), (.frame, "to"), (.provider, "to"):
                if case .none = help.defaultValue {} else { Issue.record("a default the code doesn't have: \(entry.name)") }
            case (.transcribe, "lang"), (.redact, "only"), (.align, "lang"):
                break
            default:
                Issue.record("no check for \(name.rawValue)")
            }
            checked.insert("\(entry.reading.path) / \(key)")
        }
        #expect(checked.count == 39, "\(checked.sorted())")
    }

    // MARK: - 3: the defaults that were literals inside a reader (SH-Q10)

    @Test func theExtractedDefaultsKeepTheirValuesAndTypes() {
        let speed: Float = RealExecutor.defaultSpeakSpeed
        let language: String = RealExecutor.defaultTranscribeLanguage
        let tokens: Int = RealExecutor.fallbackProviderMaxTokens
        let scale: Int = SeedVR2SDK.defaultScale
        #expect(speed == 1.0)
        #expect(language == "en")
        #expect(tokens == 512)
        #expect(scale == 2)
    }

    @Test(arguments: [
        ("FlowKit/RealExecutor.swift", 1243,
         "return resolved[\"max_tokens\"].flatMap(Int.init) ?? Self.fallbackProviderMaxTokens"),
        ("FlowKit/RealExecutor.swift", 1404,
         "let speed = Float(settings.value(for: \"speed\") ?? \"\") ?? Self.defaultSpeakSpeed"),
        ("FlowKit/RealExecutor.swift", 1430,
         "let language = settings.value(for: \"lang\") ?? Self.defaultTranscribeLanguage"),
        ("Modules/SeedVR2/SeedVR2SDK.swift", 21,
         "SeedVR2Stage(modelID: model.id, scale: config.scale ?? Self.defaultScale)"),
    ])
    func eachExtractedDefaultIsReadFromItsConstant(file: String, line: Int, text: String) throws {
        let lines = try source(file).components(separatedBy: "\n")
        let found = try #require(lines.indices.contains(line - 1) ? lines[line - 1] : nil)
        #expect(found.trimmingCharacters(in: .whitespaces) == text)
    }

    @Test func anUnsetSettingStillGetsTheSameValue() throws {
        #expect(try config("Kokoro 82M", "Speak", nil).speed == 1.0)
        #expect(try config("Whisper Small", "Transcribe", nil).language == "en")
        let upscaler = try #require(try stage("SeedVR2 3B", "Upscale", nil) as? SeedVR2Stage)
        #expect(upscaler.scale == 2)
        let wider = try #require(try stage("SeedVR2 3B", "Upscale", "scale=4") as? SeedVR2Stage)
        #expect(wider.scale == 4)
        // No installed provider lacks `max_tokens`; a manifest that does reaches the fallback.
        let bare = CuratedManifest(id: "x", display: "x @ y", kind: "provider", settings: [:], resources: nil)
        let ref = ProviderModelRef(manifest: bare, readiness: .ready)
        #expect(try RealExecutor.providerMaxTokens(ref, row: Row(task: "Generate"), path: "2") == 512)
    }

    // MARK: - 4: claims — language models

    @Test(arguments: ["Qwen3 8B", "Qwen3.5 9B", "Gemma 4 E4B"])
    func aLocalModelRefusesWordsAndNumbersOutsideTheRange(display: String) throws {
        let most = Int(try #require(try manifest(display).settings["max_tokens"]?.max))
        for refused in ["max_tokens=many", "max_tokens=0", "max_tokens=\(most + 1)", "temperature=high",
                        "temperature=2.5", "temperature=-1"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try llm(display, refused) }
        }
        #expect(try llm(display, "max_tokens=\(most)").maxTokens == most)
        #expect(try llm(display, "max_tokens=100.9").maxTokens == 100)
        #expect(try llm(display, "max_tokens=7.2").maxTokens == 7)
        #expect(try llm(display, "temperature=0").temperature == 0)
        #expect(try llm(display, "temperature=2").temperature == 2)
    }

    @Test func translateGemmaChecksTheTwoSettingsAndThenIgnoresThem() throws {
        for refused in ["max_tokens=many", "max_tokens=3000", "temperature=high", "temperature=2.5"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try llm("TranslateGemma 4B", refused) }
        }
        let model = try model("TranslateGemma 4B")
        let sdk = try #require(registry().bestModule(for: model)?.sdk)
        var changed = try llm("TranslateGemma 4B", "max_tokens=10; temperature=2")
        #expect(changed.maxTokens == 10 && changed.temperature == 2)
        changed.sourceLanguage = "en"
        changed.targetLanguage = "de"
        let stage = try #require(try sdk.makeStage(for: model, config: changed) as? TranslateGemmaStage)
        let stored = Mirror(reflecting: stage).children.compactMap(\.label)
        #expect(stored.sorted() == ["id", "name", "sourceCode", "targetCode", "translate"].sorted(), "\(stored)")
        let maker = try source("Modules/TranslateGemma/TranslateGemmaSDK.swift")
        #expect(!maker.contains("config.maxTokens") && !maker.contains("config.temperature"))
        let engine = try source("Modules/TranslateGemma/TranslateGemmaEngine.swift")
        #expect(engine.contains("GenerateParameters(maxTokens: maxOutputTokens, temperature: 0)"))
        #expect(TranslateGemmaLanguages.maxOutputTokens == 2048)
    }

    @Test func translateGemmaTakesNamesAndCodesAndRefusesTheRest() throws {
        for (written, code) in [("German", "de"), ("german", "de"), ("fr", "fr"), ("en-GB", "en-GB"),
                                ("zh-Hans", "zh-Hans"), ("zh-Hant", "zh-Hant")] {
            let found = try TranslateRowRequest.targetCode(settings: "to=\(written)")
            #expect(found.lowercased() == code.lowercased(), "\(written): \(found)")
        }
        for refused in ["to=Chinese", "to=chinese", "to=Klingon", "to=\"\""] {
            #expect(throws: TranslateRowRequest.Failure.self, "\(refused)") {
                _ = try TranslateRowRequest.targetCode(settings: refused)
            }
        }
        #expect(throws: TranslateRowRequest.Failure.self) { _ = try TranslateRowRequest.targetCode(settings: nil) }
        let detected = try TranslateRowRequest.resolve(settings: "to=fr", inputText: "x") { _ in "de" }
        #expect(detected.sourceCode == "de" && detected.targetCode == "fr")
    }

    @Test func aFramedTargetIsFreeTextAndTheLineIsBlankWithoutIt() throws {
        for written in ["German", "Klingon!", "the language of Molière"] {
            #expect(try translatePrompt("to=\"\(written)\"").contains("Target language: \(written)"), "\(written)")
        }
        for settings in [nil, "German", "language=German"] as [String?] {
            let lines = try translatePrompt(settings).components(separatedBy: "\n")
            #expect(lines.contains { $0.trimmingCharacters(in: .whitespaces) == "Target language:" },
                    "\(settings ?? "nil"): \(lines)")
        }
    }

    @Test func theTranslateFactIsOnTheRowsThatRefuseToAndOnlyThere() throws {
        let catalog = try catalog()
        let fact = "With this model the row can't name the target language"
        var told: Set<String> = []
        for entry in try entries() where entry.help.knownIssues.contains(where: { $0.hasPrefix(fact) }) {
            #expect(entry.task == "Translate", "\(entry.name)")
            #expect(!RowSettingKeys.menu(for: entry.row, catalog: catalog).contains("to"), "\(entry.name)")
            told.insert(entry.row.model ?? "")
        }
        // The pool offers no provider on `Translate`, but a `.cat` can name one.
        let providers = CuratedManifest.installedManifests().filter { $0.kind == "provider" }.map(\.display)
        #expect(!providers.isEmpty)
        for display in providers {
            let help = try entry(display, "Translate", "max_tokens")
            #expect(help.knownIssues.contains { $0.hasPrefix(fact) }, "\(display)")
            let row = Row(task: "Translate", model: display, settings: "to=fr")
            #expect(throws: FlowError.self, "\(display)") {
                _ = try RealExecutor.providerMaxTokens(try provider(display), row: row, path: "2")
            }
        }
        #expect(told.contains("Qwen3 8B") && told.contains("Gemma 4 E4B"), "\(told)")
        for display in told where !display.contains(" @ ") {
            #expect(throws: FlowError.self, "\(display)") { _ = try llm(display, "to=fr") }
        }
        #expect(try !entry("Qwen3 8B", "Summarize", "max_tokens").knownIssues.contains { $0.hasPrefix(fact) })
        #expect(try !entry("TranslateGemma 4B", "Translate", "to").knownIssues.contains { $0.hasPrefix(fact) })
    }

    @Test func aProviderChecksTheRangeAndSendsTheFallbackForAFraction() throws {
        let ref = try provider("claude-sonnet @ anthropic")
        func tokens(_ settings: String?) throws -> Int {
            try RealExecutor.providerMaxTokens(ref, row: Row(task: "Generate", settings: settings), path: "2")
        }
        for refused in ["max_tokens=many", "max_tokens=0", "max_tokens=64001"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try tokens(refused) }
        }
        #expect(try tokens(nil) == 4096)
        #expect(try tokens("max_tokens=2000") == 2000)
        #expect(try tokens("max_tokens=100.5") == RealExecutor.fallbackProviderMaxTokens)
        #expect(try tokens("max_tokens=1e3") == RealExecutor.fallbackProviderMaxTokens)
        #expect(try tokens("max_tokens=1000.0") == RealExecutor.fallbackProviderMaxTokens)
        let help = try entry("claude-sonnet @ anthropic", "Generate", "max_tokens")
        #expect(help.howTheRowUsesIt.contains("under your own API key") && ref.manifest.credentials != nil)
        #expect(help.knownIssues.contains { $0.contains("asks for 512 tokens") })
        for display in CuratedManifest.installedManifests().filter({ $0.kind == "provider" }).map(\.display) {
            let keyed = try provider(display).manifest.credentials != nil
            let told = try entry(display, "Generate", "max_tokens").howTheRowUsesIt
            #expect(told.contains(keyed ? "your own API key" : "to that server"), "\(display)")
        }
    }

    @Test func theProviderFactIsOnTheEngineRowsAProviderOnlyRewrites() throws {
        // FX-5 (SH-F42): the fact used to say the row "only sends its input text"; it now says the task is refused.
        let fact = "A provider model is refused for the"
        for entry in try entries() {
            let desc = try #require(TaskCatalog.get(entry.task))
            let told = entry.help.knownIssues.contains { $0.hasPrefix(fact) }
            let expected = entry.reading.path == .provider && desc.refKind == .engine && entry.task != "Generate"
                && TaskCatalog.deciderTasks[entry.task] == nil && TaskModels.isServedByExecutor(entry.task)
            #expect(told == expected, "\(entry.name)")
        }
        let executor = try source("FlowKit/RealExecutor.swift").components(separatedBy: "\n")
        #expect(executor[1275].contains("prompt = DeciderFrame.flatTexts(inputs)"))
        #expect(executor[1280].contains("executor.generate(instructions: \"\", prompt: prompt"))
    }

    @Test func aSubstituteSaysWhatLoads() throws {
        let catalog = try catalog()
        let loaded = try model("Z-Image Turbo (4-bit)")
        #expect(Flux2KleinBooking.isKlein(loaded))
        #expect(registry().bestModule(for: loaded)?.sdk is Flux2KleinSDK)
        #expect(loaded.id == (try model("FLUX.2 Klein 4B")).id)
        for key in ["seed", "width", "height", "steps", "quantize"] {
            let help = try entry("Z-Image Turbo (4-bit)", "Generate Image", key)
            #expect(help.knownIssues.contains("The row names `Z-Image Turbo (4-bit)`, but this app loads "
                                              + "\(loaded.displayName) in its place."), "\(key)")
        }
        for entry in try entries() {
            guard let display = entry.row.model,
                  !entry.help.howTheRowUsesIt.hasPrefix("It doesn't") else { continue }
            var substitute = false
            if case .runnable(.cataloged, .substitute, _) = CatalogBridge.resolve(display, catalog: catalog) {
                substitute = true
            }
            #expect(entry.help.knownIssues.contains { $0.hasPrefix("The row names ") } == substitute, "\(entry.name)")
        }
    }

    @Test func aTaskTheAppCannotRunSaysSoAndPreflightRefusesIt() throws {
        let catalog = try catalog()
        let every = try withApple { try written(everyRow(catalog), catalog) }
        var refused: Set<String> = []
        var preflighted: Set<String> = []
        for entry in every {
            let desc = try #require(TaskCatalog.get(entry.task))
            let never = desc.refKind == .engine && !TaskModels.isServedByExecutor(entry.task)
            #expect(entry.help.howTheRowUsesIt.hasPrefix("It doesn't:") == never, "\(entry.name)")
            guard never else { continue }
            refused.insert(entry.task)
            #expect(entry.help.knownIssues.isEmpty, "\(entry.name)")
            guard preflighted.insert("\(entry.row.model ?? "-") / \(entry.task)").inserted else { continue }
            let doc = FlowDocument(version: "0.8", headerKeyword: "mlxflow", rows: [entry.row])
            let result = FlowPreflight.run(doc, catalog: catalog, installedModelIDs: Set(catalog.map(\.id)),
                                           totalRAMGB: 512, claimableModelIDs: Set(catalog.map(\.id)))
            #expect(FlowPreflight.blockedReason(result, totalRAMGB: 512)
                    == "Row 1: \(entry.task) is not supported in this app yet.", "\(entry.name)")
        }
        #expect(refused == ["Animate", "Bake LoRA", "Blend", "Decode Latent", "Denoise", "Encode Latent",
                            "Init Latent", "Inpaint", "Load Checkpoint", "Pin Model"],
                "\(refused.sorted())")
    }

    // MARK: - 4: claims — Text to Table

    @Test func expectedColumnsAreTrimmedAndRequired() throws {
        #expect(try TextToTableStage.parseExpected("expected=\" name , ,date,\"") == ["name", "date"])
        #expect(try TextToTableStage.parseExpected("expected=name, date") == ["name"])
        for refused in [nil, "name, date", "expected=\"\"", "expected=\", ,\""] as [String?] {
            #expect(throws: FlowError.self, "\(refused ?? "nil")") { _ = try TextToTableStage.parseExpected(refused) }
        }
    }

    @Test func withoutAModelOnlyMatchingCSVBecomesATable() async throws {
        let dir = try temporaryDirectory()
        func table(_ text: String, _ expected: String) async throws -> Asset {
            let input = Asset(items: [Item(kind: .text, value: text, path: nil, sourceText: nil)])
            return try await TextToTableStage.toTable(inputs: [input], settings: "expected=\"\(expected)\"",
                                                      model: nil, in: dir)
        }
        let swapped = try await table("date,name\n1,Weber\n2,Roux", "name,date")
        let path = try #require(swapped.items.first?.path)
        let (columns, rows) = try TableTool.readTable(from: path)
        #expect(columns == ["name", "date"])
        #expect(rows.map { $0.map { TableTool.cellText($0) } } == [["Weber", "1"], ["Roux", "2"]])
        for (text, expected) in [("Name,date\nWeber,1", "name,date"), ("name,date\nWeber", "name,date"),
                                 ("name,date\nWeber,1", "name"), ("Weber came on Monday.", "name,date")] {
            await #expect(throws: FlowError.self, "\(text) / \(expected)") { _ = try await table(text, expected) }
        }
        let without = try entry(nil, "Text to Table", "expected")
        let with = try entry("Qwen3 8B", "Text to Table", "expected")
        #expect(without.howTheRowUsesIt.hasPrefix("With no model"))
        #expect(with.howTheRowUsesIt.hasPrefix("The model reads the input text, one record at a time"))
    }

    // MARK: - 4: claims — speech, transcription, ranking

    @Test func speakReadsItsFourSettingsAsDescribed() throws {
        func speak(_ settings: String?) throws -> StageConfig { try config("Kokoro 82M", "Speak", settings) }
        #expect(try speak("am_adam").voice == "am_adam")
        #expect(try speak("am_adam; voice=af_bella").voice == "af_bella")
        #expect(try speak("voice=zz_nobody").voice == "zz_nobody")
        #expect(try speak(nil).voice == nil)
        for unread in ["speed=fast", "speed=1,5", "speed=\"\""] {
            #expect(try speak(unread).speed == RealExecutor.defaultSpeakSpeed, "\(unread)")
        }
        #expect(try speak("speed=5").speed == 5)
        #expect(try speak(nil).trimSilence == nil)
        #expect(try speak("trim_silence=TRUE").trimSilence == true)
        #expect(try speak("trim_silence=False").trimSilence == false)
        for refused in ["trim_silence=yes", "trim_silence=1", "seed=x", "seed=-1", "seed=1.5"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try speak(refused) }
        }
        #expect(try speak("seed=0").seed == 0)
        #expect(try speak("seed=auto").seed == nil)
        #expect(try speak("seed=AUTO").seed == nil)
        let engine = try source("Modules/Kokoro/KokoroEngine.swift")
        #expect(engine.contains("if trimSilence == true"))
    }

    @Test func anOmittedSeedIsDerivedAndAutoFollowsTheFlowAndTheVisit() throws {
        func resolved(_ settings: String?, run: UInt32 = 100, visit: Int = 1, identity: String = "2|Speak|m") -> String? {
            FlowSeed.resolveSeedSettings(settings: settings, runSeed: run, activationIndex: visit, identity: identity)
        }
        let omitted = try #require(resolved(nil))
        #expect(resolved(nil, run: 7, visit: 3) == omitted)
        #expect(resolved(nil, identity: "3|Speak|m") != omitted)
        let auto = try #require(resolved("seed=auto"))
        #expect(UInt64(try #require(FlowSettings(auto).value(for: "seed"))) == 101)
        #expect(resolved("seed=auto", run: 7) != auto)
        #expect(resolved("seed=auto", visit: 2) != auto)
        #expect(resolved("seed=42") == nil)
        #expect(resolved("seed=banana") == nil)
    }

    @Test func onlyWhisperIsToldTheLanguage() throws {
        let registry = registry()
        var told: Set<String> = [], ignoring: Set<String> = []
        for entry in try entries() where entry.reading.path == .transcribe {
            let model = try #require(entry.reading.model)
            let whisper = registry.bestModule(for: model)?.sdk is MLXWhisperSDK
            #expect(entry.help.howTheRowUsesIt.hasPrefix("This model ignores it") != whisper, "\(entry.name)")
            if whisper { told.insert(entry.row.model ?? "") } else { ignoring.insert(entry.row.model ?? "") }
            for written in ["xx", "auto", "de"] {
                let config = try config(entry.row.model ?? "", "Transcribe", "lang=\(written)")
                #expect(config.language == written, "\(entry.name)")
            }
        }
        #expect(told == ["Whisper Large v3", "Whisper Small", "Whisper Tiny"], "\(told.sorted())")
        #expect(ignoring.count == 6, "\(ignoring.sorted())")
        for file in ["Qwen3ASR/Qwen3ASRSDK.swift", "Parakeet/ParakeetSDK.swift", "Voxtral/VoxtralSDK.swift",
                     "LFMAudio/LFMAudioSDK.swift", "MossTranscribe/MossTranscribeModule.swift",
                     "CohereTranscribe/CohereTranscribeModule.swift"] {
            #expect(try !source("Modules/\(file)").contains("config.language"), "\(file)")
        }
    }

    @Test func rerankReadsItsQueryAndTopK() async throws {
        let display = try #require(try entries().first { $0.reading.path == .rerank }?.row.model)
        func rerank(_ settings: String?) throws -> StageConfig { try config(display, "Rerank", settings) }
        #expect(try rerank("refund").query == "refund")
        #expect(try rerank("bare; query=keyed").query == "keyed")
        #expect(try rerank("query=refund policy").query == "refund")
        #expect(try rerank("query=\"refund policy\"").query == "refund policy")
        for refused in [nil, "top_k=3", "query=\"a\\nb\""] as [String?] {
            #expect(throws: FlowError.self, "\(refused ?? "nil")") { _ = try rerank(refused) }
        }
        for unread in ["query=x", "query=x; top_k=three", "query=x; top_k=2.5"] {
            #expect(try rerank(unread).topK == nil, "\(unread)")
        }
        let list = Asset(items: ["a", "bb", "ccc"].map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
        func ranked(_ topK: Int?) async throws -> [String] {
            let stage = RerankStage(id: "r", name: "r", rowLabel: "2", query: "q", topK: topK) { _, text in
                Double(text.count)
            }
            return try await stage.run(list) { _ in }.items.compactMap(\.value)
        }
        let all = try await ranked(nil)
        let none = try await ranked(0)
        let many = try await ranked(10)
        let two = try await ranked(2)
        #expect(all == ["ccc", "bb", "a"])
        #expect(none == [])
        #expect(many == all)
        #expect(two == ["ccc", "bb"])
    }

    // MARK: - 4: claims — pictures and music

    @Test func aDiffusionRowDropsWhatIsNotAWholeNumber() throws {
        for display in ["FLUX.2 Klein 4B", "ACE-Step 1.5", "MusicGen"] {
            let task = display == "FLUX.2 Klein 4B" ? "Generate Image" : "Generate Sound"
            for written in ["seed=banana", "seed=-1", "seed=1.5", "seed=auto"] {
                #expect(try config(display, task, written).seed == nil, "\(display) / \(written)")
            }
        }
        for written in ["width=wide", "height=768.0", "steps=few"] {
            let config = try config("FLUX.2 Klein 4B", "Generate Image", written)
            #expect(config.width == nil && config.height == nil && config.steps == nil, "\(written)")
        }
    }

    @Test func kleinRefusesWhatItCannotMakeAndNothingElse() throws {
        func klein(_ settings: String) throws { _ = try stage("FLUX.2 Klein 4B", "Generate Image", settings) }
        for refused in ["width=100", "height=1000", "width=0", "width=-16", "width=4096; height=4096",
                        "width=512; steps=0", "quantize=5", "quantize=3", "quantize=eight"] {
            #expect(throws: (any Error).self, "\(refused)") { try klein(refused) }
        }
        // Outside the listed 256...2048 and 1...50: the row doesn't check them.
        for taken in ["width=128; height=128", "width=512; height=512; steps=100", "quantize=4", "quantize=8"] {
            #expect(throws: Never.self, "\(taken)") { try klein(taken) }
        }
    }

    /// Only the booking's arithmetic, in `Double`: converting the result to a whole number is what would trap.
    @Test func anEnormousSizeIsBeyondWhatTheBookingCanHold() {
        let peak = Flux2KleinMemoryPlan.peaks(width: 100_000_000, height: 100_000_000, quantize: 8).busiest
        #expect(peak * Flux2KleinMemoryPlan.safetyMargin * 1e9 > Double(Int64.max))
        let factory = (try? source("Views/Flows/AppFlowExecutorFactory.swift")) ?? ""
        #expect(factory.contains("footprintOverride: Flux2KleinBooking.leaseOverride(for: model, config: config)"))
    }

    @Test func quantizeFourSavesMemoryOnlyBelowTheDefaultSize() {
        func peak(_ side: Int, _ bits: Int) -> Double {
            Flux2KleinMemoryPlan.peaks(width: side, height: side, quantize: bits).busiest
        }
        #expect(peak(768, 4) < peak(768, 8))
        for side in [1024, 1280, 2048] { #expect(peak(side, 4) == peak(side, 8), "\(side)") }
        let wide4 = Flux2KleinMemoryPlan.peaks(width: 2048, height: 512, quantize: 4).busiest
        let wide8 = Flux2KleinMemoryPlan.peaks(width: 2048, height: 512, quantize: 8).busiest
        #expect(wide4 == wide8)
        #expect(Flux2KleinMemoryPlan.ditWeightsGB(quantize: 4) < Flux2KleinMemoryPlan.ditWeightsGB(quantize: 8))
    }

    @Test func aceStepTakesOnlyItsStepRange() throws {
        for refused in ["steps=0", "steps=21", "steps=few", "steps=8.5"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try config("ACE-Step 1.5", "Generate Sound", refused) }
        }
        for steps in [1, 20] {
            #expect(try config("ACE-Step 1.5", "Generate Sound", "steps=\(steps)").steps == steps)
        }
    }

    @Test func musicGenAndSeedVR2IgnoreWhatTheirHelpSaysTheyIgnore() throws {
        for settings in ["seed=1; steps=3", "seed=banana; steps=banana"] {
            let music = try #require(try stage("MusicGen", "Generate Sound", settings) as? MusicGenStage)
            let stored = Mirror(reflecting: music).children.compactMap(\.label)
            #expect(stored.sorted() == ["generate", "id", "name"], "\(stored)")
        }
        let upscaler = try #require(try stage("SeedVR2 3B", "Upscale", "seed=banana") as? SeedVR2Stage)
        let stored = Mirror(reflecting: upscaler).children.compactMap(\.label)
        #expect(stored.sorted() == ["id", "name", "runUpscale", "scale"], "\(stored)")
        let engine = try source("Modules/SeedVR2/SeedVR2Engine.swift")
        #expect(engine.contains("seed ?? UInt64(Date().timeIntervalSince1970 * 1000)"))
        let maker = try source("Modules/SeedVR2/SeedVR2SDK.swift")
        #expect(!maker.contains("config.seed"))

        let registry = registry()
        for entry in try entries() where entry.reading.path == .diffusion
        && !entry.help.howTheRowUsesIt.hasPrefix("It doesn't") {
            let model = try #require(entry.reading.model)
            let sdk = registry.bestModule(for: model)?.sdk
            let music = sdk is MusicGenSDK, upscale = sdk is SeedVR2SDK
            #expect(entry.help.howTheRowUsesIt.hasPrefix("MusicGen ignores it")
                    == (music && ["seed", "steps"].contains(entry.key)), "\(entry.name)")
            #expect(entry.help.howTheRowUsesIt.hasPrefix("SeedVR2 ignores it")
                    == (upscale && entry.key == "seed"), "\(entry.name)")
        }
        for entry in try entries() where entry.reading.path == .speak && entry.key == "seed" {
            let model = try #require(entry.reading.model)
            let sdk = registry.bestModule(for: model)?.sdk
            #expect(sdk is KokoroSDK || sdk is OmniVoiceSDK, "\(entry.name)")
            #expect(entry.help.howTheRowUsesIt.hasPrefix("Kokoro draws no random numbers") == (sdk is KokoroSDK), "\(entry.name)")
            #expect(entry.help.howTheRowUsesIt.hasPrefix("OmniVoice starts from this number") == (sdk is OmniVoiceSDK), "\(entry.name)")
        }
    }

    @Test func upscaleTakesAWholeFactorAndRefusesAResultTooBig() throws {
        #expect(try config("SeedVR2 3B", "Upscale", "scale=2.0").scale == 2)
        #expect(try config("SeedVR2 3B", "Upscale", "scale=1").scale == 1)
        for refused in ["scale=1.5", "scale=0", "scale=5", "scale=big"] {
            #expect(throws: FlowError.self, "\(refused)") { _ = try config("SeedVR2 3B", "Upscale", refused) }
        }
        let tooLarge = try #require(SeedVR2Preflight.check(width: 20_000, height: 20_000, scale: 4))
        #expect(tooLarge.maxWidth > 0 && tooLarge.maxWidth < 20_000)
    }
}
