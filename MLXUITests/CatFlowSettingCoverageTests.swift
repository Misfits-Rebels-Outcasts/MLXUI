import Testing
import Foundation
@testable import MLXUIKit

/// AS-4 (`RSI/DelegateAddSettingContracts.md`) — *Add a setting…* stays in step with the code that reads settings: every
/// task is accounted for, the reader sources are scanned so a new or removed read fails here, strict rows refuse a key
/// outside their menu, and add → type → clear works through `FlowEditorModel`. What a model row offers, and that its
/// path accepts it, is proved by `CatFlowModelRowSettingKeysTests`; what a tool row offers, by `CatFlowRowSettingKeysTests`.
@MainActor
struct CatFlowSettingCoverageTests {

    private let modelRows = CatFlowModelRowSettingKeysTests()
    private static let probe = "unbekannt"

    // MARK: - Which reader reads which keys

    private struct Reader {
        let file: String          // relative to `MLXUI/`
        let keys: [String]
        init(_ file: String, _ keys: [String]) { self.file = "FlowKit/" + file; self.keys = keys }
        init(direct file: String, _ keys: [String]) { self.file = "../MLXUIDirect/" + file; self.keys = keys }
        init(view file: String, _ keys: [String]) { self.file = "Views/Flows/" + file; self.keys = keys }
    }

    /// Every non-model row with a menu: the key sets that make it up, in menu order, and the file that reads each.
    private static let toolRows: [String: [Reader]] = {
        let text = "Tools/TextTools.swift", net = "Tools/NetTools.swift", image = "Tools/ImageTools.swift"
        let table = "Tools/TableTools.swift", store = "Tools/StoreTools.swift", index = "Tools/IndexStoreTools.swift"
        let human = [Reader("FlowValidator.swift", FlowValidator.humanSettingKeys)]
        let budget = Reader("FlowValidator.swift", FlowValidator.rateBudgetSettingKeys)
        return [
            "Replace": [Reader("Tools/EdgeRowTools.swift", ReplaceSettings.knownKeys)],
            "Save File": [Reader("Tools/EdgeRowTools.swift", SaveFileSettings.keys)],
            "Make PDF": [Reader("Tools/MakePDFTool.swift", MakePdfSettings.keys)],
            "Read Barcode": [Reader("Tools/BarcodeTools.swift", BarcodeSettings.readKeys)],
            "Make Barcode": [Reader("Tools/BarcodeTools.swift", BarcodeSettings.makeKeys)],
            "Split": [Reader(text, SplitTool.settingKeys)],
            "Filter": [Reader(text, FilterTool.settingKeys)],
            "Dedupe": [Reader(text, DedupeTool.settingKeys)],
            "Sort": [Reader(text, SortTool.settingKeys)],
            "Extract": [Reader(text, ExtractTool.settingKeys)],
            "Join Text": [Reader(text, JoinTextTool.settingKeys)],
            "Diff": [Reader(text, DiffTool.settingKeys)],
            "Read Images": [Reader("Tools/ReadTools.swift", ReadImagesTool.settingKeys)],
            "Read Files": [Reader("Tools/ReadTools.swift", ReadFilesTool.settingKeys)],
            "Save Images": [Reader("Tools/SaveImageTools.swift", SaveImagesTool.settingKeys)],
            "Web Fetch": [Reader(net, WebFetchTool.settingKeys)],
            "HTTP Get": [Reader(net, HTTPGetTool.settingKeys)],
            "Fetch Feed": [Reader(net, FetchFeedTool.settingKeys)],
            "Download File": [Reader(net, DownloadFileTool.settingKeys)],
            "Web Search": [Reader("Tools/WebSearchTool.swift", WebSearchTool.settingKeys)],
            "Resize": [Reader(image, ResizeTool.settingKeys)],
            "Crop": [Reader(image, CropTool.settingKeys)],
            "Convert": [Reader(image, ConvertTool.settingKeys)],
            "Watermark": [Reader(image, WatermarkTool.settingKeys)],
            "Overlay Text": [Reader(image, OverlayTextTool.settingKeys)],
            "Contact Sheet": [Reader(image, ContactSheetTool.settingKeys)],
            "Extract Frame": [Reader("Tools/VideoTools.swift", ExtractFrameTool.settingKeys)],
            "Trim": [Reader("Tools/VideoTools.swift", TrimTool.settingKeys)],
            "Detect Edges": [Reader("Tools/VisionTools.swift", DetectEdgesTool.settingKeys)],
            "Range": [Reader("Tools/CalcTools.swift", RangeTool.settingKeys)],
            "Chart": [Reader("Tools/CalcTools.swift", ChartTool.settingKeys)],
            "Store Index": [Reader(index, StoreIndexTool.settingKeys)],
            "Retrieve": [Reader(index, RetrieveTool.settingKeys)],
            "Keyword Search": [Reader(index, KeywordSearchTool.settingKeys)],
            "Read CSV": [Reader(table, TableTool.readCSVKeys)],
            "Read JSON": [Reader(table, TableTool.readJSONKeys)],
            "Query Table": [Reader(table, TableTool.queryTableKeys)],
            "Table to Text": [Reader(table, TableTool.tableToTextKeys)],
            "Merge Record": [Reader(table, TableTool.mergeRecordKeys)],
            "Store Read": [Reader(store, StoreTool.storeReadKeys)],
            "Store Query": [Reader(store, StoreTool.storeQueryKeys)],
            "Store Write": [Reader(store, StoreTool.storeWriteKeys)],
            "Ask Human": human,
            "Human Input": human,
            "Improvise": [Reader(direct: "FencedRunner.swift", FlowValidator.improviseSettingKeys)],
            "On File": [Reader(view: "FlowArmSession.swift", FlowArmSession.onFileSettingKeys), budget],
            "On Schedule": [Reader(view: "FlowArmSession.swift", FlowArmSession.onScheduleSettingKeys), budget],
            "On Flow": [budget],
        ]
    }()

    /// The read lists the model lookup draws on. The `llmRunConfig` and `providerMaxTokens` lists hold engine argument
    /// names (a manifest setting's `maps_to`).
    private static let modelReaders: [Reader] = [
        Reader("RealExecutor.swift", RealExecutor.speakSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.transcribeSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.diffusionSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.kleinSettingKeys),
        Reader("PhotoEditRow.swift", RealExecutor.editImageSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.rerankSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.meshSettingKeys),
        Reader("RealExecutor.swift", RealExecutor.llmRunConfigReads),
        Reader("RealExecutor.swift", RealExecutor.providerMaxTokensReads),
        Reader("RealExecutor.swift", RedactRowSettings.keys),
        Reader("Tools/RedactRowSettings.swift", RedactRowSettings.keys),
        Reader("AlignRow.swift", AlignRowRequest.acceptedSettings),
        Reader("ForecastRow.swift", ForecastRowRequest.acceptedSettings),
        Reader("TextToTableStage.swift", TextToTableStage.settingKeys),
        Reader("TranslateRow.swift", TranslateRowRequest.settingKeys),
    ]

    // MARK: - 1. Every task accounted for

    private enum Gap: Equatable {
        case nothing                  // no row of this task is offered a key
        case omits(String)            // a key its reader reads that some row of it isn't offered
    }

    /// The tasks that offer nothing for every model, or whose menu leaves out a key their reader reads. One line each.
    private static let exemptions: [String: Gap] = [
        "Read Text": .nothing,            // path only, edited by the File section: Tools/ReadTools.swift:78
        "Read Audio": .nothing,           // path only: Tools/ReadTools.swift:78
        "Read Image": .nothing,           // path only: Tools/ReadTools.swift:78
        "Read Video": .nothing,           // path only: Tools/ReadTools.swift:78
        "Read PDF": .nothing,             // path only: Tools/ReadTools.swift:78
        "Read Index": .nothing,           // path only: Tools/ReadTools.swift:78
        "Read Context": .nothing,         // path only: Tools/ReadTools.swift:78
        "Save Text": .nothing,            // path only, edited by the File name box: Tools/SpokenSummaryTools.swift:90
        "Save Audio": .nothing,           // path only: Tools/SpokenSummaryTools.swift:55
        "Save Image": .nothing,           // path only: Tools/SaveImageTools.swift:26
        "Save Video": .nothing,           // path only: Tools/SaveImageTools.swift:76
        "Save Context": .nothing,         // path only: Tools/ContextTools.swift:22
        "Count Context": .nothing,        // reads no setting: Tools/ContextTools.swift:65
        "Count": .nothing,                // a bare word: Tools/TextTools.swift:398
        "Compare": .nothing,              // a bare comparator: Tools/CalcTools.swift:374
        "Calculate": .nothing,            // reads its input, no setting: Tools/CalcTools.swift:287
        "Template": .nothing,             // the whole string is the pattern: Tools/TextTools.swift:442
        "Set Field": .nothing,            // every column=value is read, no fixed key: Tools/TableTools.swift:332
        "Append Row": .nothing,           // every column=value is read, no fixed key: Tools/TableTools.swift:360
        "Stage Send": .nothing,           // a bare destination: Tools/OutboxStore.swift:51
        "Stage Post": .nothing,           // a bare destination: Tools/OutboxStore.swift:51
        "Stage Print": .nothing,          // refuses any setting: Tools/PrintOutbox.swift:19
        "Detect Pose": .nothing,          // reads no setting: Tools/VisionTools.swift:145
        "Extract Audio": .nothing,        // reads no setting: Tools/VideoTools.swift:112
        "Mux": .nothing,                  // reads no setting: Tools/VideoTools.swift:183
        "Join Video": .nothing,           // takes no settings: Tools/VideoTools.swift:234
        "Extract Structured": .nothing,   // the whole string is the column list: ExtractStructuredStage.swift:60
        "Describe Image": .nothing,       // a bare instruction: RealExecutor.swift:1485
        "OCR": .nothing,                  // a bare instruction: RealExecutor.swift:1485
        "Embed": .nothing,                // stageConfig reads no key for it: RealExecutor.swift:1487
        "Reconstruct Splat": .nothing,   // The workflow uses the fixed reconstruction settings.
        "Estimate Depth": .nothing,       // refuses settings: RealExecutor.swift:1381
        "Segment": .nothing,              // sam-base.json declares no setting: RowSettingKeys.swift:145
        "Identify Speakers": .nothing,    // refuses any setting: RealExecutor.swift:1367
        "Clean Audio": .nothing,          // refuses any setting: RealExecutor.swift:1367
        "Isolate Vocals": .nothing,       // refuses any setting: RealExecutor.swift:1433
        "Remove Silence": .nothing,       // refuses any setting: RealExecutor.swift:1433
        "Vectorize Image": .nothing,      // refuses any setting: RealExecutor.swift:1433
        "Colorize Image": .nothing,       // refuses any setting: RealExecutor.swift:1433
        "Denoise Photo": .nothing,        // refuses any setting: RealExecutor.swift:1433
        "Flatten Page": .nothing,       // refuses any setting: RealExecutor.swift:1433
        "Detect Objects": .nothing,       // refuses any setting: RealExecutor.swift:1433
        "Erase Object": .nothing,         // refuses any setting: RealExecutor.swift:1433
        "Remove Background": .nothing,    // refuses any setting: RealExecutor.swift:1433
        "Classify": .nothing,             // a decider reads no key: RealExecutor.swift:840
        "Gate": .nothing,                 // a decider reads no key: RealExecutor.swift:840
        "Score": .nothing,                // a decider reads no key: RealExecutor.swift:840
        "Judge": .nothing,                // a decider reads no key: RealExecutor.swift:840
        "Think": .nothing,                // a decider reads no key: RealExecutor.swift:840
        "Inpaint": .nothing,              // no executor path: TaskModels.swift:171
        "Denoise": .nothing,              // no executor path: TaskModels.swift:171
        "Animate": .nothing,              // no executor path: TaskModels.swift:171
        "Load Checkpoint": .nothing,      // no executor path: TaskModels.swift:171
        "Blend": .nothing,                // no executor path: TaskModels.swift:171
        "Bake LoRA": .nothing,            // no executor path: TaskModels.swift:171
        "Pin Model": .nothing,            // no executor path: TaskModels.swift:171
        "Generate Video": .nothing,       // its model has no manifest: RowSettingKeys.swift:145
        "Read Images": .omits("path"),    // File section: Tools/ReadTools.swift:78
        "Read Files": .omits("path"),     // File section: Tools/ReadTools.swift:78
        "Save Images": .omits("path"),    // File name box: Tools/SaveImageTools.swift:26
        "On Schedule": .omits("every"),   // only words the header; the timer is daily: Views/Flows/FlowArmSession.swift:324
        "Speak": .omits("voice"),         // a model whose manifest declares nothing: RealExecutor.swift:1337
        "Generate Image": .omits("seed"), // a model with no manifest: RealExecutor.swift:1436
    ]

    private func menu(task: String, model: String?, _ catalog: [ModelEntry]) -> [String] {
        FlowRowInspectorView.knownSettingKeys(for: Row(task: task, model: model), catalog: catalog)
    }

    private func manifest(for display: String) -> CuratedManifest? {
        if let entry = CatalogBridge.entry(for: display) {
            return CuratedManifest.load(manifestFile: entry.manifestFile)
        }
        return CuratedManifest.installedManifests().first { $0.display == display }
    }

    @Test func everyTaskIsAccountedFor() throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        let reads = try Self.scan().reads
        let modelRead = Set(Self.modelReaders.flatMap(\.keys))
        modelRows.withAppleReady {
            let pairs = CatFlowModelRowSettingKeysTests.pairs(catalog)
            let tasks = TaskCatalog.allTasks()
            #expect(tasks.count > 90, "the task table looks too small: \(tasks.count)")
            for desc in tasks {
                let task = desc.name
                let isModel = desc.taskClass == .model
                let menus = isModel
                    ? [menu(task: task, model: nil, catalog)]
                        + pairs.filter { $0.task == task }.map { menu(task: task, model: $0.display, catalog) }
                    : [menu(task: task, model: nil, catalog)]
                let offersNothing = menus.allSatisfy(\.isEmpty)
                #expect(offersNothing == (Self.exemptions[task] == .nothing),
                        "\(task): offers nothing = \(offersNothing); fix its menu or its line in `exemptions`")

                if !isModel {
                    let readers = Self.toolRows[task] ?? []
                    #expect(menus == [readers.flatMap(\.keys)], "\(task): the menu isn't its readers' key sets")
                } else {
                    #expect(Self.toolRows[task] == nil, "\(task) is a model task")
                    for pair in pairs where pair.task == task {
                        for key in menu(task: task, model: pair.display, catalog) {
                            let engine = manifest(for: pair.display)?.settings[key]?.mapsTo ?? key
                            #expect(modelRead.contains(key) || modelRead.contains(engine),
                                    "\(pair.display) / \(task) offers `\(key)=`, which is in no model read list")
                        }
                    }
                }

                if case .omits(let key) = Self.exemptions[task] {
                    #expect(menus.contains { !$0.contains(key) }, "\(task) now offers `\(key)=` everywhere")
                    let files = isModel ? ["FlowKit/RealExecutor.swift"] : (Self.toolRows[task] ?? []).map(\.file)
                    #expect(files.contains { reads[$0]?.contains(key) == true }, "\(task): no reader reads `\(key)=`")
                }
            }
            let names = Set(tasks.map(\.name))
            for task in Self.exemptions.keys { #expect(names.contains(task), "stale exemption: \(task)") }
            for task in Self.toolRows.keys { #expect(names.contains(task), "stale reader row: \(task)") }
        }
    }

    // MARK: - 2. Drift: the reader sources

    private struct Scan {
        var reads: [String: Set<String>] = [:]            // file → literal keys read
        var dynamic: [String: Set<String>] = [:]          // file → the non-literal key expressions
    }

    /// The ways a source file reads one named setting (group 1 is the key):
    /// `value(for: "k")`, `multi(for: "k")`, `has("k")` on `FlowSettings`; `number("k")`, `stageConfig`'s closure;
    /// `resolved["k"]`, a manifest-resolved argument; `kv["k"]` and `parseSettingsKV(…)["k"]`, the validator's;
    /// `.key == "k"` / `!=` over `orderedPairs`; a `k\s*=` regular expression; `contains("k=")` / `hasPrefix("k=")`;
    /// and `pathValue()`, which reads `path`. A read through a differently named dictionary, or over every pair
    /// (`orderedKeys`, `orderedPairs`), names no key and isn't seen.
    private static let literalReads = [
        #"\.(?:value|multi)\(for:\s*"([^"]+)""#,
        #"\.has\(\s*"([^"]+)""#,
        #"\bnumber\(\s*"([^"]+)""#,
        #"\bresolved\[\s*"([^"]+)"\]"#,
        #"\bkv\[\s*"([^"]+)"\]"#,
        #"\bparseSettingsKV\(.*?\)\[\s*"([^"]+)"\]"#,
        #"\.key\s*[!=]=\s*"([^"]+)""#,
        #"(?:\\{1,2}b)?([A-Za-z_]+)\\{1,2}s\*="#,
        #"\b(?:contains|hasPrefix)\(\s*"([A-Za-z_]+)=""#,
    ]
    /// The same accessors given an expression instead of a literal.
    private static let dynamicRead = #"(?:\.(?:value|multi)\(for:|\.has\()\s*([^")\s][^,)]*)"#

    private static func scan(source: String) throws -> (reads: Set<String>, dynamic: Set<String>) {
        let code = source.split(separator: "\n", omittingEmptySubsequences: false)
            .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
        let literal = try literalReads.map { try NSRegularExpression(pattern: $0) }
        let dynamic = try NSRegularExpression(pattern: dynamicRead)
        var reads: Set<String> = [], expressions: Set<String> = []
        for line in code.map(String.init) {
            let ns = line as NSString
            let all = NSRange(location: 0, length: ns.length)
            for regex in literal {
                for match in regex.matches(in: line, range: all) { reads.insert(ns.substring(with: match.range(at: 1))) }
            }
            for match in dynamic.matches(in: line, range: all) { expressions.insert(ns.substring(with: match.range(at: 1))) }
            if line.contains(".pathValue()") { reads.insert("path") }
        }
        return (reads, expressions)
    }

    /// Every Swift file under `FlowKit/`, plus the trigger reader in the view layer.
    private static func scan() throws -> Scan {
        let app = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI")
        let flowKit = app.appendingPathComponent("FlowKit")
        let found = try FileManager.default.subpathsOfDirectory(atPath: flowKit.path)
            .filter { $0.hasSuffix(".swift") }.map { "FlowKit/" + $0 }
        try #require(found.count > 60, "the scan found too few files: \(found.count)")
        var scan = Scan()
        for file in found + ["Views/Flows/FlowArmSession.swift", "../MLXUIDirect/FencedRunner.swift"] {
            let one = try Self.scan(source: String(contentsOf: app.appendingPathComponent(file), encoding: .utf8))
            if !one.reads.isEmpty { scan.reads[file] = one.reads }
            if !one.dynamic.isEmpty { scan.dynamic[file] = one.dynamic }
        }
        return scan
    }

    /// A human row's keys other than `wait`, for the files that run the row and never park it.
    private static let unparked = FlowValidator.humanSettingKeys.filter { $0 != "wait" }

    /// Key sets a file reads besides its own rows' readers above: the same keys, read a second time.
    private static let alsoReads: [Reader] = [
        Reader("FlowInterpreter.swift", FlowValidator.humanSettingKeys),   // parking a human row
        Reader("MockExecutor.swift", unparked),                            // the mock's human row
        Reader("RealExecutor.swift", unparked),                            // a human row's timeout default
        Reader("FlowValidator.swift", FlowValidator.improviseSettingKeys), // checking an Improvise row's budget
    ]

    /// Literal reads that put no key in that file's menu. One line per (file, key).
    private static let unoffered: [String: Set<String>] = [
        "FlowKit/CacheKey.swift": ["path"],                    // hashes the file a row names
        "FlowKit/FlowCallable.swift": ["path"],                // which file a served workflow's text stands in for
        "FlowKit/FlowInputFile.swift": ["path"],               // finds a flow's input file
        "FlowKit/FlowSavedFile.swift": ["path"],               // finds the file a Save row wrote
        "FlowKit/FlowSettingsEditor.swift": ["path"],          // the File section's writer
        "FlowKit/FlowSeed.swift": ["seed"],                    // pins `seed=auto`; offered by the model rows
        "FlowKit/FlowInterpreter.swift": ["on_error",          // an `each` block's setting, not a row's menu
                                          "preset"],           // needs the document's presets block
        "FlowKit/FlowValidator.swift": ["controlnet"],         // a check on a key no executor offers
        "FlowKit/RowSources.swift": ["path", "url", "query"],  // whether a row can source itself
        "FlowKit/WorkspaceKnowledge.swift": ["name", "path"],  // pairs a workspace's index builder and querier
        "FlowKit/Tools/ContextTools.swift": ["path"],          // File section / File name box
        "FlowKit/Tools/IndexStoreTools.swift": ["path"],       // Read Index: File section
        "FlowKit/Tools/ReadTools.swift": ["path"],             // File section
        "FlowKit/Tools/SaveImageTools.swift": ["path"],        // File name box
        "FlowKit/Tools/SpokenSummaryTools.swift": ["path"],    // File section / File name box
        "Views/Flows/FlowArmSession.swift": ["every"],         // words the header only
    ]

    /// Reads whose key is an expression. One line per (file, expression).
    private static let dynamicExemptions: [String: Set<String>] = [
        "FlowKit/DeciderFrame.swift": ["key"],             // `{settings.KEY}` in a decider frame (none has one: AS-3 test)
        "FlowKit/FrameRenderer.swift": ["key"],            // `{settings.KEY}` in a frame; only Translate's `to`
        "FlowKit/EngineCache.swift": ["directory.path"],   // not a settings read
        "../MLXUIDirect/FencedRunner.swift": ["param.name"],      // a transform's own declared params
        "FlowKit/FlowSeed.swift": ["seedKey"],             // `seed`, by constant
        "FlowKit/RealExecutor.swift": ["$0",               // Estimate Depth's refusal list
                                       "key"],             // the `number` closure, whose calls are literal
        "FlowKit/Tools/TableTools.swift": ["c"],           // Append Row: every column
    ]

    private static var allReaders: [Reader] { toolRows.values.flatMap { $0 } + modelReaders + alsoReads }

    @Test func theScannerSeesEveryAccessor() throws {
        let source = """
        let a = s.value(for: "eins"); let b = s.multi(for: "zwei"); if s.has("drei") {}
        let c = number("vier"); let d = resolved["fuenf"]; let e = kv["sechs"]
        let f = parseSettingsKV(row.settings ?? "", isV08: isV08)["sieben"]
        let g = pairs.first { $0.key == "acht" }
        let h = settings.range(of: #"\\bneun\\s*=\\s*forever"#, options: .regularExpression)
        let i = compiled("\\\\bzehn\\\\s*="); let j = text.hasPrefix("elf=")
        let k = FlowSettings(raw).pathValue(); let l = s.value(for: name)
        // s.value(for: "kommentar")
        """
        let found = try Self.scan(source: source)
        #expect(found.reads == ["eins", "zwei", "drei", "vier", "fuenf", "sechs", "sieben", "acht", "neun", "zehn", "elf",
                                "path"])
        #expect(found.dynamic == ["name"])
    }

    @Test func everySettingReadIsOfferedOrExempted() throws {
        let scan = try Self.scan()
        var mapped: [String: Set<String>] = [:]
        for reader in Self.allReaders { mapped[reader.file, default: []].formUnion(reader.keys) }

        for (file, reads) in scan.reads.sorted(by: { $0.key < $1.key }) {
            for key in reads.sorted() where !(mapped[file]?.contains(key) ?? false) {
                #expect(Self.unoffered[file]?.contains(key) == true,
                        "\(file) reads `\(key)=`: add it to the row's key set, or exempt (file, key) here with the reason")
            }
        }
        for (file, keys) in Self.unoffered {
            for key in keys {
                #expect(scan.reads[file]?.contains(key) == true, "stale exemption: \(file) no longer reads `\(key)=`")
                #expect(mapped[file]?.contains(key) != true, "redundant exemption: \(file) `\(key)=` is in a key set")
            }
        }
        for (file, expressions) in scan.dynamic {
            let extra = expressions.subtracting(Self.dynamicExemptions[file] ?? []).sorted()
            #expect(extra.isEmpty, "\(file) reads a setting named by \(extra): map its keys or exempt it here")
        }
        for (file, expressions) in Self.dynamicExemptions {
            let gone = expressions.subtracting(scan.dynamic[file] ?? []).sorted()
            #expect(gone.isEmpty, "stale exemption: \(file) no longer reads \(gone)")
        }
    }

    @Test func everyKeyInASetIsReadByItsReaderFile() throws {
        let scan = try Self.scan()
        for reader in Self.allReaders {
            for key in reader.keys {
                #expect(scan.reads[reader.file]?.contains(key) == true,
                        "`\(key)=` is in a key set read by \(reader.file), which doesn't read it")
            }
        }
    }

    // MARK: - 3. Strict rows

    /// The tool rows that refuse an unknown key, each through its real parser.
    private static let strictTools: [String: (String) throws -> Void] = [
        "Replace": { _ = try ReplaceSettings.parse($0) },
        "Save File": { _ = try SaveFileSettings.parseTo($0) },
        "Make PDF": { _ = try MakePdfSettings.parse($0) },
        "Read Barcode": { _ = try BarcodeSettings.parseRead($0) },
        "Make Barcode": { _ = try BarcodeSettings.parseMake($0) },
        "Stage Print": { try StagePrintTool.parseSettings($0) },
    ]

    private func refusal(_ body: () throws -> Void) -> String? {
        do { try body(); return nil } catch let error as ReplaceSettingsError { return error.detail }
        catch let error as SaveFileSettingsError { return error.detail }
        catch let error as MakePdfSettingsError { return error.detail }
        catch let error as ReadBarcodeSettingsError { return error.detail }
        catch let error as MakeBarcodeSettingsError { return error.detail }
        catch let error as StagePrintSettingsError { return error.detail }
        catch { return String(describing: error) }
    }

    @Test func strictToolRowsRefuseAKeyOutsideTheMenuByName() throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        for (task, parse) in Self.strictTools.sorted(by: { $0.key < $1.key }) {
            #expect(!menu(task: task, model: nil, catalog).contains(Self.probe))
            let said = refusal { try parse("\(Self.probe)=1") }
            #expect(said?.contains(Self.probe) == true, "\(task): \(said ?? "accepted it")")
        }
    }

    /// Model rows that refuse an unknown key: every row whose menu comes through a manifest's `resolveEngineSettings`
    /// (language models, providers, Redact), plus Align, Forecast, Identify Speakers, Clean Audio, Isolate Vocals, Remove Silence, Remove Background, Vectorize Image, Erase Object, Colorize Image, Denoise Photo, Detect Objects and Flatten Page.
    @Test func strictModelRowsRefuseAKeyOutsideTheMenuByName() async throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-as4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let throughManifest: Set<String> = ["max_tokens", "temperature", "only"]
        let byTask: Set<String> = ["Align", "Forecast", "Identify Speakers", "Clean Audio", "Isolate Vocals", "Remove Silence", "Remove Background", "Vectorize Image", "Erase Object", "Colorize Image", "Denoise Photo", "Detect Objects", "Flatten Page"]
        var checked: Set<String> = []

        for pair in CatFlowModelRowSettingKeysTests.pairs(catalog) {
            let keys = menu(task: pair.task, model: pair.display, catalog)
            guard byTask.contains(pair.task) || !throughManifest.isDisjoint(with: keys) else { continue }
            #expect(!keys.contains(Self.probe))
            guard case .runnable(let slot, _, _) = CatalogBridge.resolve(pair.display, catalog: catalog) else { continue }
            // TranslateGemma needs `to=` before it looks at anything else.
            let needed = pair.display == "TranslateGemma 4B" ? "to=fr; " : ""
            let row = Row(task: pair.task, model: pair.display, settings: "\(needed)\(Self.probe)=1")
            let desc = try #require(TaskCatalog.get(pair.task))
            checked.insert(pair.task)
            do {
                switch slot {
                case .system:
                    Issue.record("\(pair.display) / \(pair.task) offers a manifest key")
                    continue
                case .provider(let ref):
                    _ = try RealExecutor.providerMaxTokens(ref, row: row, path: "2")
                case .cataloged:
                    let executor = RealExecutor(
                        workspace: FlowWorkspace(root: dir), flowID: "as4", blobDirectory: dir,
                        makeModelStage: { _, _ in throw StageError.unsupportedSetting(setting: "the row got this far") },
                        installedModelIDs: Set(catalog.map(\.id)), catalog: catalog, detectLanguage: { _ in "de" })
                    _ = try await executor.execute(path: "2", row: row, inputs: try modelRows.inputs(for: desc, in: dir),
                                                   transcript: nil, context: nil, usedFlowContent: nil)
                }
                Issue.record("\(pair.display) / \(pair.task) accepted `\(Self.probe)=`")
            } catch {
                let said = String(describing: error)
                #expect(said.contains(Self.probe), "\(pair.display) / \(pair.task): \(said)")
            }
        }
        for task in ["Generate", "Decide", "Summarize", "Translate", "Redact", "Align", "Forecast", "Identify Speakers", "Clean Audio", "Isolate Vocals", "Remove Silence", "Remove Background", "Vectorize Image", "Erase Object", "Colorize Image", "Denoise Photo", "Detect Objects", "Flatten Page"] {
            #expect(checked.contains(task), "no strict row was checked for \(task)")
        }
    }

    // MARK: - 4. Add → type → clear

    private static let toolSamples: [String: String] = [
        "find": "Müller", "pattern": "emails", "with": "Frau Müller", "to": "out/Bericht.pdf", "page": "a4",
        "title": "Rechnung März", "type": "qr", "scale": "4", "by": "lines", "chunk_size": "200", "overlap": "20",
        "contains": "Straße", "regex": "[0-9]+", "direction": "desc", "separator": ", ", "format": "csv",
        "recursive": "true", "folder": "Bilder", "naming": "bild-{index}", "url": "https://example.org/a",
        "as": "markdown", "timeout": "30s", "headers": "Accept: text/plain", "max_items": "5", "path": "daten.db",
        "query": "grüne Energie", "top_k": "3", "site": "example.org", "recency": "week", "provider": "brave",
        "max": "512", "box": "0,0,10,10", "asset": "logo.png", "position": "center", "text": "Entwurf", "cols": "3",
        "size": "128", "at": "00:05", "in": "1", "out": "4", "method": "canny", "low": "50", "high": "150",
        "step": "2", "kind": "bar", "x": "Monat", "y": "Betrag", "name": "bibliothek", "embedder": "BGE-M3",
        "normalization": "none", "min_score": "0.5", "delimiter": ";", "filter": "Betrag>5", "group": "Monat",
        "columns": "Monat,Betrag", "sort": "Betrag", "key": "Monat", "table": "rechnungen", "mode": "insert",
        "wait": "forever", "default": "ja", "max_actions": "5", "workdir": "arbeit", "settle": "5s",
        "max_runs": "3/day",
    ]

    private func editor(_ row: Row, catalog: [ModelEntry]) throws -> FlowEditorModel {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-as4-edit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = FlowEditorModel(name: "AS4", document: FlowDocument(version: "0.8", rows: [row]),
                                    workspace: FlowWorkspace(root: root), sampleSourceDir: nil)
        model.modelCatalog = catalog
        return model
    }

    /// One field's life: chosen, typed, cleared. `key=""` fields keep their token until the remove control.
    private func drive(_ task: String, _ modelName: String?, keys: [String], catalog: [ModelEntry],
                       value: (String) throws -> String) throws {
        let row = Row(id: UUID(), task: task, model: modelName)
        let model = try editor(row, catalog: catalog)
        model.selectedRowID = row.id
        func settings() -> String? { model.row(withID: row.id)?.settings }
        func current(_ key: String) -> String? { FlowSettings(settings()).value(for: key) }

        for key in keys {
            let label: Comment = "\(task) / \(modelName ?? "-") / \(key)"
            let keepsEmpty = FlowSettingsEditor.keepsEmptyValue(task: task, key: key)
            model.chooseSetting(key, for: row.id)
            #expect(model.settingFieldKeys(for: row.id).contains(key), label)
            #expect(current(key) == (keepsEmpty ? "" : nil), label)

            let typed = try value(key)
            model.editSettingField(key, text: typed, for: row.id)
            #expect(current(key) == typed, label)
            #expect(settings()?.contains("\(key)=") == true, label)

            model.editSettingField(key, text: "", for: row.id)
            #expect(model.settingFieldKeys(for: row.id).contains(key), label)
            if keepsEmpty {
                #expect(current(key) == "" && settings()?.contains("\(key)=\"\"") == true, label)
                model.removeSettingField(key, for: row.id)
                #expect(!model.settingFieldKeys(for: row.id).contains(key), label)
            }
            #expect(!FlowSettingsEditor.hasToken(key: key, in: settings()), label)
        }
        model.selectedRowID = nil
        #expect((settings() ?? "").isEmpty, "\(task) / \(modelName ?? "-"): left `\(settings() ?? "")`")
        #expect(model.settingFieldKeys(for: row.id) == [], "\(task) / \(modelName ?? "-")")
    }

    @Test func addTypeClearOnEveryToolRow() throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        for task in Self.toolRows.keys.sorted() {
            let keys = menu(task: task, model: nil, catalog)
            #expect(!keys.isEmpty, "\(task)")
            try drive(task, nil, keys: keys, catalog: catalog) { key in
                try #require(Self.toolSamples[key], "no sample value for \(key) (\(task))")
            }
        }
    }

    /// One row per executor path that offers a key. The paths that offer none are in `exemptions`.
    @Test func addTypeClearOnOneModelRowPerPath() throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        let paths: [(task: String, model: String?)] = [
            ("Translate", CatFlowModelRowSettingKeysTests.apple),        // system
            ("Generate", "claude-sonnet @ anthropic"),                  // provider
            ("Text to Table", nil),                                     // no model
            ("Align", "Qwen3 Aligner 0.6B"),
            ("Translate", "TranslateGemma 4B"),                         // translate kind
            ("Redact", "Privacy Filter"),
            ("Summarize", "Qwen3 8B"),                                  // framed
            ("Rerank", "Qwen3 Reranker 0.6B"),
            ("Speak", "Kokoro 82M"),
            ("Transcribe", "Whisper Tiny"),
            ("Generate", "Qwen3 8B"),
            ("Generate Image", "FLUX.2 Klein 4B"),                      // diffusion
        ]
        try modelRows.withAppleReady {
            for path in paths {
                let keys = menu(task: path.task, model: path.model, catalog)
                #expect(!keys.isEmpty, "\(path.task) / \(path.model ?? "-")")
                try drive(path.task, path.model, keys: keys, catalog: catalog) { key in
                    try modelRows.legalValue(key, path.model ?? "", path.task)
                }
            }
        }
    }
}
