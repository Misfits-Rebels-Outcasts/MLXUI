import Testing
import Foundation
import AppKit
import SwiftUI
@testable import MLXUIKit

/// SH-1 (`RSI/DelegateSettingHelpContracts.md`) — setting help: every key *Add a setting…* offers has help or is on a
/// list that only shrinks; every citation holds against the source; every sample passes `FlowValidator` (owner ruling
/// SH-Q7, Boo, 2026-11-29: "every sample must pass FlowValidator") and is accepted by the reader where one runs without a
/// model or the network; and *Use* writes a sample the way typing it does, in one undo step. On a read-only pane (owner
/// ruling SH-Q11, Boo, 2026-11-30) help opens without *Use* and nothing writes to the row.
/// Serialized for the tests that put the real views in a window.
@MainActor
@Suite(.serialized)
struct CatFlowSettingHelpTests {

    private struct Offered {
        let row: Row
        let keys: [String]
    }

    private struct Written {
        let task: String
        let key: String
        let help: SettingHelp
    }

    private static let netTasks = ["Web Fetch", "HTTP Get", "Fetch Feed", "Download File", "Web Search"]

    private func catalog() throws -> [ModelEntry] { try CatFlowModelRowSettingKeysTests.catalog() }

    private var toolTasks: [String] {
        TaskCatalog.allTasks().map(\.name).filter { TaskCatalog.get($0)?.taskClass != .model }.sorted()
    }

    /// Every row the coverage rules speak about: each non-model task with its key set, each (model, task) pair with its
    /// menu, and `Text to Table` with no model. Call with Apple's slot ready.
    private func offeredRows(_ catalog: [ModelEntry]) -> [Offered] {
        var out = toolTasks.map { Offered(row: Row(task: $0), keys: RowSettingKeys.keys(for: $0)) }
        let models = CatFlowModelRowSettingKeysTests.pairs(catalog).map { Row(task: $0.task, model: $0.display) }
        for row in models + [Row(task: "Text to Table")] {
            out.append(Offered(row: row, keys: RowSettingKeys.menu(for: row, catalog: catalog)))
        }
        return out
    }

    /// The model SH-2's two model rows name.
    private static let helpModels = CatFlowSettingHelpTextRowsTests.models

    /// Every entry written so far: on tool rows, and on the model rows that have one. SH-1: the five network rows; SH-2:
    /// `CatFlowSettingHelpTextRowsTests.pairs`; SH-3: `CatFlowSettingHelpMediaRowsTests.pairs`.
    private func writtenEntries() throws -> [Written] {
        let catalog = try catalog()
        let tools = toolTasks.map { (Row(task: $0), RowSettingKeys.keys(for: $0)) }
        let models = Self.helpModels.sorted { $0.key < $1.key }.map { task, display -> (Row, [String]) in
            let row = Row(task: task, model: display)
            return (row, RowSettingKeys.menu(for: row, catalog: catalog))
        }
        return (tools + models).flatMap { target, keys in
            keys.compactMap { key in
                SettingHelpCatalog.help(for: target, key: key, catalog: catalog)
                    .map { Written(task: target.task ?? "", key: key, help: $0) }
            }
        }
    }

    private func temporaryWorkspace() throws -> FlowWorkspace {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("catflow-sh1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return FlowWorkspace(root: root)
    }

    private func editor(_ rows: [Row], flags: [CapabilityFlag] = []) throws -> FlowEditorModel {
        FlowEditorModel(name: "SH1",
                        document: FlowDocument(version: "0.8", headerKeyword: "mlxflow", rows: rows,
                                               flags: Set(flags), flagsOrder: flags),
                        workspace: try temporaryWorkspace(), sampleSourceDir: nil)
    }

    private func row(_ task: String, settings: String? = nil, refs: [Ref] = []) -> Row {
        Row(task: task, model: Self.helpModels[task], settings: settings, refs: refs)
    }

    private func settings(_ model: FlowEditorModel, _ r: Row) -> String? {
        model.row(withID: r.id)?.settings
    }

    private func value(_ key: String, _ model: FlowEditorModel, _ r: Row) -> String? {
        FlowSettings(settings(model, r)).value(for: key)
    }

    private func scalars(_ text: String?) -> [Unicode.Scalar]? {
        text.map { Array($0.unicodeScalars) }
    }

    /// The check as the editor runs it, with the installed manifests resolving a model row's name.
    private func issues(_ model: FlowEditorModel) throws -> [FlowIssue] {
        FlowValidator.checkFlow(try CatParser.parseForValidation(model.catText),
                                registry: CuratedManifest.installedFlowRegistry())
    }

    private func text(_ values: [String]) -> Asset {
        Asset(items: values.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
    }

    private func appDirectory() -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI")
    }

    private func source(_ path: String) throws -> String {
        try String(contentsOf: appDirectory().appendingPathComponent(path), encoding: .utf8)
    }

    // MARK: - 1: coverage

    @Test func everyOfferedKeyHasHelpOrIsOnTheTodoListAndNotBoth() throws {
        let catalog = try catalog()
        CatFlowModelRowSettingKeysTests().withAppleReady {
            let rows = offeredRows(catalog)
            #expect(rows.count > 200, "the enumeration looks too small: \(rows.count)")
            for offered in rows {
                let task = offered.row.task ?? ""
                for key in offered.keys {
                    let written = SettingHelpCatalog.help(for: offered.row, key: key, catalog: catalog) != nil
                    let waiting = SettingHelpCatalog.todo.contains(SettingHelpTodo(task: task, key: key))
                    #expect(written != waiting,
                            "\(task) / \(offered.row.model ?? "-") / \(key): written \(written), on the list \(waiting)")
                }
            }
        }
    }

    // MARK: - 2: the list only shrinks

    @Test func theTodoListHoldsOnlyOfferedUnwrittenPairs() throws {
        let catalog = try catalog()
        CatFlowModelRowSettingKeysTests().withAppleReady {
            let rows = offeredRows(catalog)
            for entry in SettingHelpCatalog.todo {
                let offering = rows.filter { $0.row.task == entry.task && $0.keys.contains(entry.key) }
                #expect(!offering.isEmpty, "stale: \(entry.task) / \(entry.key) is offered nowhere")
                for offered in offering {
                    #expect(SettingHelpCatalog.help(for: offered.row, key: entry.key, catalog: catalog) == nil,
                            "written, so it must leave the list: \(entry.task) / \(entry.key)")
                }
            }
        }
        #expect(SettingHelpCatalog.todo.count == 0)
    }

    @Test func theFiveNetworkRowsAreWritten() throws {
        let written = try writtenEntries().filter { Self.netTasks.contains($0.task) }
        #expect(written.count == 18)
        #expect(Set(written.map(\.task)) == Set(Self.netTasks))
    }

    @Test func nothingElseIsWritten() throws {
        let rest = try writtenEntries().filter { !Self.netTasks.contains($0.task) }
        let added = CatFlowSettingHelpTextRowsTests.pairs + CatFlowSettingHelpMediaRowsTests.pairs
        #expect(Set(rest.map { "\($0.task) / \($0.key)" }) == Set(added.map { "\($0.task) / \($0.key)" }))
        #expect(rest.count == added.count)
    }

    // MARK: - 3: nothing for a key the menu doesn't offer

    @Test func helpNeverDescribesAnUnofferedKey() throws {
        let catalog = try catalog()
        CatFlowModelRowSettingKeysTests().withAppleReady {
            let rows = offeredRows(catalog)
            let every = Set(rows.flatMap(\.keys))
            for offered in rows {
                for key in every.subtracting(offered.keys) {
                    #expect(SettingHelpCatalog.help(for: offered.row, key: key, catalog: catalog) == nil,
                            "\(offered.row.task ?? "") / \(offered.row.model ?? "-") / \(key)")
                }
            }
        }
        #expect(SettingHelpCatalog.help(for: Row(), key: "url", catalog: catalog) == nil)
        #expect(SettingHelpCatalog.help(for: row("No Such Task"), key: "url", catalog: catalog) == nil)
    }

    @Test func aKeyThatIsNotOfferedGetsTheSentenceThatSaysSo() throws {
        let catalog = try catalog()
        let notOffered = SettingHelpCatalog.missingSentence(for: row("HTTP Get"), key: "every")
        #expect(notOffered == "*Add a setting* doesn't offer `every` for this row, so there is no help for it here.")
        #expect(String(SettingHelpText.markdown(notOffered).characters)
                == "Add a setting doesn't offer every for this row, so there is no help for it here.")
        #expect(SettingHelpCatalog.help(for: row("HTTP Get"), key: "every", catalog: catalog) == nil)
    }

    // MARK: - 4: shape

    @Test func everyEntryIsComplete() throws {
        for entry in try writtenEntries() {
            let help = entry.help
            let name = "\(entry.task) / \(entry.key)"
            #expect(help.key == entry.key, "\(name)")
            #expect(!help.summary.isEmpty && help.summary.hasSuffix("."), "\(name)")
            #expect(help.summary.split(whereSeparator: \.isNewline).count == 1, "\(name)")
            #expect(!help.howTheRowUsesIt.isEmpty, "\(name)")
            #expect(!help.format.isEmpty, "\(name)")
            #expect(!help.defaultValue.text.isEmpty, "\(name)")
            #expect((1...3).contains(help.examples.count), "\(name)")
            #expect(help.examples.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }, "\(name)")
            #expect(Set(help.examples).count == help.examples.count, "\(name)")
            #expect(!help.readAt.isEmpty, "\(name)")
        }
    }

    /// The popovers draw the prose as inline markdown: nothing but the code and emphasis marks may disappear.
    @Test func theProseSurvivesItsMarkdown() throws {
        let catalog = try catalog()
        var prose = try writtenEntries().flatMap { entry in
            [entry.help.summary, entry.help.howTheRowUsesIt, entry.help.format, entry.help.defaultValue.text]
                + entry.help.knownIssues
        }
        prose += Set(try writtenEntries().map(\.task)).sorted()
            .compactMap { SettingHelpCatalog.rowNote(for: row($0), catalog: catalog) }
        prose.append(SettingHelpCatalog.readOnlyLine)
        for line in prose {
            #expect(String(SettingHelpText.markdown(line).characters) == line.replacingOccurrences(of: "`", with: ""),
                    "\(line)")
        }
    }

    @Test func theNetworkRowsHaveARowNote() throws {
        let catalog = try catalog()
        for task in Self.netTasks.dropLast() {
            #expect(SettingHelpCatalog.rowNote(for: row(task), catalog: catalog)
                    == "The URL usually comes from the row above: when that row gives text, `url` is ignored.", "\(task)")
        }
        #expect(SettingHelpCatalog.rowNote(for: row("Web Search"), catalog: catalog)
                == "The query usually comes from the row above: when that row gives text, `query` is ignored.")
        #expect(SettingHelpCatalog.rowNote(for: row("Split"), catalog: catalog) == nil)
    }

    // MARK: - 5: citations

    @Test func everyCitationPointsAtTheLineItNames() throws {
        var files: [String: [String]] = [:]
        func line(_ site: ReadSite) throws -> String {
            let lines = try files[site.file] ?? source(site.file).components(separatedBy: "\n")
            files[site.file] = lines
            return try #require(lines.indices.contains(site.line - 1) ? lines[site.line - 1] : nil,
                                "\(site.file):\(site.line) doesn't exist")
        }
        let helpSource = try source("FlowKit/SettingHelp.swift")
        func count(_ needle: String) -> Int { helpSource.components(separatedBy: needle).count - 1 }
        // The test's own rendering of each constant a default names.
        let constants = [
            "NetTools.defaultTimeout": "\(Int(NetTools.defaultTimeout)) seconds",
            "WebFetchTool.defaultFormat": "`\(WebFetchTool.defaultFormat)`",
            "FetchFeedTool.defaultMaxItems": "\(FetchFeedTool.defaultMaxItems) entries",
            "DownloadFileTool.fallbackFileName": "The URL's last path segment, such as `report.pdf` for "
                + "`https://example.com/files/report.pdf` (the code's name of last resort is "
                + "`\(DownloadFileTool.fallbackFileName)`).",
            "WebSearchTool.defaultTopK": "\(WebSearchTool.defaultTopK) results",
            "ReplaceSettings.namedDefaults": "With a named pattern, `<EMAIL>` for `emails`, `<DATE>` for `dates` and "
                + "`<URL>` for `urls`; otherwise none, and the row refuses to run without it.",
            "SplitTool.defaultBy": "`\(SplitTool.defaultBy)`",
            "SplitTool.defaultChunkSize": "\(SplitTool.defaultChunkSize) words",
            "SplitTool.defaultOverlap": "\(SplitTool.defaultOverlap) words, so pieces don't overlap",
            "DedupeTool.defaultBy": "`\(DedupeTool.defaultBy)`",
            "DedupeTool.defaultDirection": "`\(DedupeTool.defaultDirection)`",
            "SortTool.defaultBy": "`\(SortTool.defaultBy)`",
            "SortTool.defaultDirection": "`\(SortTool.defaultDirection)`",
            "JoinTextTool.defaultSeparator": "`\\n`, a line break, when the settings hold nothing at all.",
            "DiffTool.defaultFormat": "`\(DiffTool.defaultFormat)`",
            "TableTool.defaultCSVDelimiter": "A comma, `\(TableTool.defaultCSVDelimiter)`",
            "TableTool.defaultQueryDirection": "`\(TableTool.defaultQueryDirection)`, smallest first",
            "TableTool.defaultTableToTextFormat": "`\(TableTool.defaultTableToTextFormat)`",
            "MakePdfSettings.defaultPage": "`\(MakePdfSettings.defaultPage)`",
            "BarcodeSettings.defaultReadType": "`\(BarcodeSettings.defaultReadType)`: a code of any kind the system "
                + "can read.",
            "BarcodeSettings.defaultMakeType": "`\(BarcodeSettings.defaultMakeType)`",
            "BarcodeSettings.defaultScale": "\(BarcodeSettings.defaultScale) pixels",
            "PrivacyFilterCategory.allCases": "All 8 kinds: `person`, `email`, `phone`, `url`, `address`, `date`, "
                + "`account`, `secret`.",
            "ForcedAlignerEngine.defaultLanguageCode": "`\(ForcedAlignerEngine.defaultLanguageCode)`, English",
            "ImageTools.defaultFormat": "`\(ImageTools.defaultFormat)`, even when the input is a JPEG",
            "WatermarkTool.defaultPosition": "`\(WatermarkTool.defaultPosition)`",
            "ContactSheetTool.defaultCols": "\(ContactSheetTool.defaultCols) columns",
            "ContactSheetTool.defaultSize": "\(ContactSheetTool.defaultSize) pixels",
            "ExtractFrameTool.defaultAt": "`\(ExtractFrameTool.defaultAt)`, the first frame",
            "DetectEdgesTool.defaultMethod": "`\(DetectEdgesTool.defaultMethod)`",
            "DetectEdgesTool.defaultLow": "\(DetectEdgesTool.defaultLow)",
            "DetectEdgesTool.defaultHigh": "\(DetectEdgesTool.defaultHigh)",
            "RangeTool.defaultStep": "`\(RangeTool.defaultStep)`",
            "ChartTool.defaultKind": "`\(ChartTool.defaultKind)`",
            "ReadFilesTool.defaultPattern": "`\(ReadFilesTool.defaultPattern)`, every file",
            "ReadFilesTool.defaultRecursive": "`\(ReadFilesTool.defaultRecursive)`",
            "SaveImagesTool.defaultFolder": "`\(SaveImagesTool.defaultFolder)`, the flow's folder itself",
            "SaveImagesTool.defaultNaming": "`\(SaveImagesTool.defaultNaming)`",
            "StoreIndexTool.fallbackEmbedder": "`\(StoreIndexTool.fallbackEmbedder)`, unless a file `embedder.json` "
                + "beside the vectors names one",
            "StoreIndexTool.defaultNormalization": "`\(StoreIndexTool.defaultNormalization)`",
            "RetrieveTool.defaultTopK": "\(RetrieveTool.defaultTopK) passages",
            "KeywordSearchTool.defaultTopK": "\(KeywordSearchTool.defaultTopK) passages",
            "StoreTool.defaultWriteMode": "`\(StoreTool.defaultWriteMode)`",
            "FlowArmSession.defaultSettleSeconds": "\(Int(FlowArmSession.defaultSettleSeconds)) seconds: the run "
                + "starts at once",
            "FlowArmSession.defaultFilePattern": "`\(FlowArmSession.defaultFilePattern)`, any file",
        ]
        var named: Set<String> = []

        for entry in try writtenEntries() {
            let name = "\(entry.task) / \(entry.key)"
            for site in entry.help.readAt {
                let found = try line(site)
                #expect(found.contains(site.token), "\(name): \(site.file):\(site.line) has no \(site.token)")
            }
            switch entry.help.defaultValue {
            case .constant(let shown, let symbol):
                named.insert(symbol)
                #expect(shown == constants[symbol], "\(name): \(symbol)")
                #expect(count(symbol) > count("\"\(symbol)\""), "\(name): \(symbol) is only named, not referenced")
            case .none, .reader:
                break
            }
        }
        #expect(named == Set(constants.keys))
    }

    // MARK: - 5a: the defaults that were literals inside a reader (SH-Q10)

    @Test func theExtractedDefaultsKeepTheirValuesAndTypes() {
        let format: String = WebFetchTool.defaultFormat
        let fileName: String = DownloadFileTool.fallbackFileName
        let maxItems: Int = FetchFeedTool.defaultMaxItems
        let topK: Int = WebSearchTool.defaultTopK
        #expect(format == "markdown")
        #expect(fileName == "download")
        #expect(maxItems == 20)
        #expect(topK == 5)
    }

    /// The whole line, so the constant is on the fallback path and the literal is gone.
    @Test(arguments: [
        ("FlowKit/Tools/NetTools.swift", 122, "let asFormat = s.value(for: \"as\") ?? Self.defaultFormat"),
        ("FlowKit/Tools/NetTools.swift", 165, "?? URL(string: url)?.lastPathComponent ?? Self.fallbackFileName"),
        ("FlowKit/Tools/NetTools.swift", 201,
         "let maxItems = max(0, Int(s.value(for: \"max_items\") ?? String(Self.defaultMaxItems)) ?? Self.defaultMaxItems)"),
        ("FlowKit/Tools/WebSearchTool.swift", 100,
         "let topK = Int(s.value(for: \"top_k\") ?? String(Self.defaultTopK)) ?? Self.defaultTopK"),
    ])
    func eachExtractedDefaultIsReadFromItsConstant(file: String, line: Int, text: String) throws {
        let lines = try source(file).components(separatedBy: "\n")
        let found = try #require(lines.indices.contains(line - 1) ? lines[line - 1] : nil)
        #expect(found.trimmingCharacters(in: .whitespaces) == text)
    }

    /// `ftp:` is refused after the `as` check and before any request, so the default got through the check.
    @Test func webFetchWithoutAsPassesItsOwnCheck() async throws {
        let tool = WebFetchTool(workspace: try temporaryWorkspace(), flowID: "f", settings: "url=ftp://example.invalid")
        let error = await #expect(throws: FlowError.self) { try await tool.run(inputs: []) }
        #expect(String(describing: error).contains("isn't http(s)"), "\(String(describing: error))")
    }

    // MARK: - 6: every sample through *Use*, checked by FlowValidator

    /// The row under the rows that feed it, with what it needs to check clean: the network rows' header flags, and for a
    /// key beside a required one, that other setting.
    private func sampleFlow(_ task: String, key: String) throws -> (FlowEditorModel, Row) {
        func under(_ above: [Row], settings: String? = nil, flags: [CapabilityFlag] = []) throws
            -> (FlowEditorModel, Row) {
            // Two rows above are both inputs; one is the input by position.
            let refs: [Ref] = above.count == 2 && ["Diff", "Merge Record", "Align"].contains(task)
                ? above.map { .rowRef($0.id) } : []
            let target = row(task, settings: settings, refs: refs)
            let model = try editor(above + [target], flags: flags)
            model.selectedRowID = target.id
            return (model, target)
        }
        let words = row("Template", settings: "\"x\"")
        let picture = row("Read Image", settings: "foto.png")
        let film = row("Read Video", settings: "film.mp4")
        let embed = Row(task: "Embed", model: "BGE-M3")
        let index = row("Read Index", settings: "kb.index")
        func without(_ pairs: [(String, String)]) -> String {
            pairs.filter { $0.0 != key }.map { "\($0.0)=\($0.1)" }.joined(separator: "; ")
        }
        /// A target that names both of the rows above it, which it needs.
        func naming(_ above: [Row], _ inputs: [Row], settings: String? = nil) throws -> (FlowEditorModel, Row) {
            let target = row(task, settings: settings, refs: inputs.map { .rowRef($0.id) })
            let model = try editor(above + [target])
            model.selectedRowID = target.id
            return (model, target)
        }
        switch task {
        case "Replace": return try under([words], settings: key == "with" ? "pattern=emails" : "with=x")
        case "Diff": return try under([words, row("Template", settings: "\"y\"")])
        case "Read CSV": return try under([], settings: "daten.csv")
        case "Read JSON": return try under([], settings: "daten.json")
        case "Query Table", "Table to Text": return try under([row("Read CSV", settings: "daten.csv")])
        case "Merge Record":
            return try under([row("Read CSV", settings: "a.csv"), row("Read CSV", settings: "b.csv")])
        case "Save File": return try under([words, row("Make PDF")])
        case "Read Barcode": return try under([words, row("Make Barcode")])
        case "Align": return try under([row("Read Audio", settings: "rede.wav"), words])
        case "Resize", "Crop", "Convert", "Watermark", "Overlay Text", "Detect Edges": return try under([picture])
        case "Contact Sheet":
            let pictures = row("Read Images", settings: "fotos")
            return try naming([pictures, words], [pictures, words])
        case "Extract Frame", "Trim": return try under([film])
        case "Range": return try under([], settings: "0..99")
        case "Chart": return try under([row("Read CSV", settings: "daten.csv")])
        case "Read Images": return try under([], settings: "fotos")
        case "Read Files": return try under([], settings: "docs")
        case "Save Images": return try under([row("Read Images", settings: "fotos")])
        case "Store Index":
            return try naming([words, embed], [words, embed], settings: key == "name" ? nil : "name=wissen.index")
        case "Retrieve": return try naming([words, embed, index], [index, embed])
        case "Keyword Search": return try naming([index, words], [index, words])
        case "Store Read", "Store Query":
            return try under([], settings: without([("path", "lager.db"), ("table", "bestand")]))
        case "Store Write":
            return try under([row("Read CSV", settings: "daten.csv")],
                             settings: without([("path", "lager.db"), ("table", "bestand"), ("key", "id")]))
        case "Ask Human", "Human Input":
            let fallback = task == "Ask Human" ? "approve" : "unchanged"
            let beside = key == "timeout" ? "default=\(fallback)" : key == "default" ? "timeout=30m" : nil
            let target = Row(task: task, settings: beside,
                             tags: task == "Ask Human" ? ["approve", "edit", "reject"] : nil)
            let model = try editor([words, target])
            model.selectedRowID = target.id
            return (model, target)
        case "Improvise":
            let bounds = [("max_actions", "5"), ("timeout", "90s"), ("workdir", "arbeit")]
            return try under([], settings: "\"ls\"; " + without(bounds), flags: [.improvise])
        case "On File", "On Schedule", "On Flow":
            let base: String?
            switch task {
            case "On File": base = key == "path" ? nil : "path=eingang"
            case "On Schedule": base = key == "max_runs" ? "at=06:30" : nil
            default: base = "Ingest.cat"
            }
            // `max_runs` is asked for only where a row costs something on every run.
            guard key == "max_runs" else {
                let target = row(task, settings: base)
                let model = try editor([target, words], flags: [.events])
                model.selectedRowID = target.id
                return (model, target)
            }
            let target = row(task, settings: base)
            let model = try editor([target, row("Template", settings: "\"https://example.com/\""), row("Web Fetch")],
                                   flags: [.events, .network, .offdevice])
            model.selectedRowID = target.id
            return (model, target)
        default:
            guard Self.netTasks.contains(task) else { return try under([words]) }
            return try under([row("Template", settings: "\"https://example.com/start\"")], flags: [.network, .offdevice])
        }
    }

    /// What the check says before the sample is used, where the row lacks a required setting or holds a bad one (`1`).
    /// Every other row checks clean, and every sample must leave it clean.
    private func codesBeforeTheSample(_ task: String, _ key: String, alreadyOnTheRow: Bool) -> [String] {
        switch (task, key, alreadyOnTheRow) {
        case ("Replace", "find", false), ("Replace", "pattern", false): return ["E718"]
        case ("Save File", "to", false): return ["E717"]
        case ("Make PDF", "page", true): return ["E719"]
        case ("Read Barcode", "type", true): return ["E720"]
        case ("Make Barcode", "type", true): return ["E721"]
        case ("Redact", "only", true): return ["E725"]
        case ("Ask Human", "wait", false), ("Ask Human", "timeout", false), ("Ask Human", "default", false): return ["E501"]
        case ("Human Input", "wait", false), ("Human Input", "timeout", false), ("Human Input", "default", false):
            return ["E501"]
        case ("Ask Human", "wait", true), ("Human Input", "wait", true): return ["E501"]
        case ("Ask Human", "default", true): return ["E502"]
        case ("Improvise", "max_actions", false), ("Improvise", "timeout", false): return ["E110"]
        case ("Improvise", "workdir", false): return ["E111"]
        case ("On File", "max_runs", false), ("On Schedule", "max_runs", false), ("On Flow", "max_runs", false):
            return ["E605"]
        default: return []
        }
    }

    /// What *Use* passes for a shown sample: the separator field is shown escaped.
    private func passed(_ key: String, _ example: String) -> String {
        key == "separator" ? FlowRowInspectorView.unescapedFromDisplay(example) : example
    }

    @Test(arguments: [false, true])
    func everySampleUsedOnARowReadsBackExactlyInOneStepAndAddsNoIssue(alreadyOnTheRow: Bool) throws {
        let entries = try writtenEntries()
        #expect(!entries.isEmpty)
        for entry in entries {
            for example in entry.help.examples {
                let name = "\(entry.task) / \(entry.key) / \(example)"
                let (model, target) = try sampleFlow(entry.task, key: entry.key)
                if alreadyOnTheRow {
                    if FlowSettingsEditor.keepsEmptyValue(task: entry.task, key: entry.key) {
                        model.chooseSetting(entry.key, for: target.id)
                    }
                    model.typeSettingField(entry.key, text: "1", for: target.id)
                    #expect(value(entry.key, model, target) == "1", "\(name)")
                }
                let before = settings(model, target)
                var keys = FlowSettings(before).orderedKeys
                if !keys.contains(entry.key) { keys.append(entry.key) }
                let steps = model.undoStack.count
                #expect(try issues(model).map(\.code)
                        == codesBeforeTheSample(entry.task, entry.key, alreadyOnTheRow: alreadyOnTheRow), "\(name)")
                let sample = passed(entry.key, example)

                model.useSettingSample(entry.key, text: sample, for: target.id)

                #expect(scalars(value(entry.key, model, target)) == scalars(sample), "\(name)")
                #expect(model.settingFieldKeys(for: target.id) == keys, "\(name)")
                #expect(model.undoStack.count == steps + 1, "\(name)")
                let after = try issues(model)
                #expect(after.isEmpty, "\(name): \(after)")
                // A trigger is the first row; every other target is the last.
                let place = try #require(model.document.rows.firstIndex { $0.id == target.id }, "\(name)")
                let saved = try #require(try CatParser.parse(model.catText).rows.dropFirst(place).first?.settings,
                                         "\(name)")
                #expect(scalars(FlowSettings(saved).value(for: entry.key)) == scalars(sample), "\(name)")

                model.undo()
                #expect(scalars(settings(model, target)) == scalars(before), "\(name)")
                #expect((settings(model, target) == nil) == (before == nil), "\(name)")
            }
        }
    }

    // MARK: - 7: accepted by the real reader (no network)

    /// The network rows; the rows SH-2 added are `CatFlowSettingHelpTextRowsTests.everyAddedSampleDoesWhatItsReaderSays`,
    /// and `nothingElseIsWritten` holds the two lists to everything written.
    @Test func everySampleIsAcceptedByItsReader() throws {
        for entry in try writtenEntries() where Self.netTasks.contains(entry.task) {
            for example in entry.help.examples {
                let name = "\(entry.task) / \(entry.key) / \(example)"
                let (model, target) = try sampleFlow(entry.task, key: entry.key)
                model.useSettingSample(entry.key, text: example, for: target.id)
                let written = try #require(settings(model, target), "\(name)")
                let read = try #require(FlowSettings(written).value(for: entry.key), "\(name)")
                switch entry.key {
                case "url":
                    #expect(try NetTools.resolveURL(inputs: [], settings: written) == example, "\(name)")
                    #expect(["http", "https"].contains(URL(string: read)?.scheme ?? ""), "\(name)")
                case "query":
                    #expect(try WebSearchTool.resolveQuery(inputs: [], settings: FlowSettings(written)) == example, "\(name)")
                case "timeout":
                    #expect(NetTools.parseTimeout(read) == Double(example), "\(name)")
                case "headers":
                    let pairs = read.split(separator: ";").filter { $0.contains(":") }
                    #expect(!pairs.isEmpty, "\(name)")
                    #expect(NetTools.parseHeaders(read).count == pairs.count, "\(name)")
                case "provider":
                    #expect(WebSearchProvider(rawValue: read.lowercased()) != nil, "\(name)")
                case "recency":
                    #expect(["day", "week", "month", "year"].contains(read), "\(name)")
                    #expect(WebSearchWireFormat.braveFreshness[read] != nil, "\(name)")
                case "max_items", "top_k":
                    #expect((Int(read) ?? 0) > 0, "\(name)")
                case "as":
                    #expect(read == "markdown" || read == "plain", "\(name)")
                case "path":
                    let workspace = try temporaryWorkspace()
                    let resolved = try workspace.resolve(read, flowID: "f")
                    #expect(resolved.path.hasSuffix(read), "\(name)")
                case "site":
                    #expect(WebSearchWireFormat.braveRequestURL(query: "q", topK: 1, site: read, recency: nil)
                        .absoluteString.contains(read), "\(name): only the validator and the request builder read it")
                default:
                    Issue.record("no reader check for \(name)")
                }
            }
        }
    }

    // MARK: - 8: what the help claims

    @Test func textFromTheRowAboveBeatsURLAndQuery() throws {
        #expect(try NetTools.resolveURL(inputs: [text(["https://example.com/oben", "https://example.com/zwei"])],
                                        settings: "url=https://example.com/unten") == "https://example.com/oben")
        #expect(try NetTools.resolveURL(inputs: [text(["kein Link"])],
                                        settings: "url=https://example.com/unten") == "kein Link")
        #expect(try WebSearchTool.resolveQuery(inputs: [text(["Rechnung"])],
                                               settings: FlowSettings("query=Mahnung")) == "Rechnung")
    }

    @Test func withoutUsableTextAboveTheSettingThenTheBareValueIsRead() throws {
        let file = Asset(items: [Item(kind: .file, value: nil, path: URL(fileURLWithPath: "/tmp/x"), sourceText: nil)])
        for inputs in [[], [text([""])], [text(["", "https://example.com/zwei"])], [file]] {
            #expect(try NetTools.resolveURL(inputs: inputs,
                                            settings: "https://example.com/bare; url=https://example.com/key")
                    == "https://example.com/key")
            #expect(try NetTools.resolveURL(inputs: inputs, settings: "https://example.com/bare")
                    == "https://example.com/bare")
            #expect(try WebSearchTool.resolveQuery(inputs: inputs, settings: FlowSettings("\"nackt\"; query=Mahnung"))
                    == "Mahnung")
            #expect(try WebSearchTool.resolveQuery(inputs: inputs, settings: FlowSettings("\"nackt\"")) == "nackt")
        }
        #expect(throws: FlowError.self) { try NetTools.resolveURL(inputs: [], settings: "") }
        #expect(throws: FlowError.self) { try WebSearchTool.resolveQuery(inputs: [], settings: FlowSettings("")) }
    }

    @Test(arguments: [nil, "0", "-5", "abc", "30s"] as [String?])
    func aTimeoutThatIsNotAPositiveNumberIsTheDefault(raw: String?) {
        #expect(NetTools.parseTimeout(raw) == NetTools.defaultTimeout)
    }

    @Test func timeoutTakesDecimalsAndInfTurnsItOff() {
        #expect(NetTools.parseTimeout("2.5") == 2.5)
        #expect(NetTools.parseTimeout("inf") == .infinity)
    }

    @Test func headersAreSplitTrimmedAndBadPartsDropped() {
        #expect(NetTools.parseHeaders(" Accept : text/plain ;ohne Doppelpunkt;:leer;Name:;X-Zeit:10:30")
                == ["Accept": "text/plain", "X-Zeit": "10:30"])
        #expect(NetTools.parseHeaders(nil) == [:])
        // Dropped only with nothing at all on one side: a space is something, and trims to an empty value or name.
        #expect(NetTools.parseHeaders("Name:") == [:])
        #expect(NetTools.parseHeaders(":Wert") == [:])
        #expect(NetTools.parseHeaders("Name: ") == ["Name": ""])
        #expect(NetTools.parseHeaders("Accept:text/plain; :Wert") == ["Accept": "text/plain", "": "Wert"])
    }

    @Test(arguments: ["pdf", "Markdown"])
    func webFetchRefusesAnotherAsBeforeAnyRequest(format: String) async throws {
        let tool = WebFetchTool(workspace: try temporaryWorkspace(), flowID: "f",
                                settings: "url=https://example.invalid; as=\(format)")
        let error = await #expect(throws: FlowError.self) { try await tool.run(inputs: []) }
        #expect(error == .invalidSettings(row: "Web Fetch", setting: "as", detail: "must be \"markdown\" or \"plain\""))
    }

    @Test func plainLeavesOutWhatMarkdownKeeps() {
        let page = "<h1>Titel</h1><ul><li><a href=\"https://example.com\">Mehr</a></li></ul>"
        let markdown = HTMLToText.extract(page, markdown: true)
        let plain = HTMLToText.extract(page, markdown: false)
        #expect(markdown.contains("# Titel") && markdown.contains("- [Mehr](https://example.com)"))
        #expect(plain.contains("Titel") && plain.contains("Mehr"))
        #expect(!plain.contains("#") && !plain.contains("- ") && !plain.contains("]("))
    }

    @Test func webSearchRefusesAnUnknownProviderByNameBeforeAKeyIsRead() async {
        let tool = WebSearchTool(settings: "query=Brot; provider=bing")
        let error = await #expect(throws: FlowError.self) { try await tool.run(inputs: []) }
        guard case .invalidSettings(_, let setting, let detail) = error else {
            Issue.record("\(String(describing: error))")
            return
        }
        #expect(setting == "provider")
        #expect(detail.contains("bing"))
    }

    @Test func aNamedProviderIsReadInAnyCase() {
        #expect(WebSearchProvider.resolve(explicit: "TaViLy") == .tavily)
        #expect(WebSearchProvider.resolve(explicit: "BRAVE") == .brave)
    }

    @Test func topKSiteAndRecencyReachEachServiceAsDescribed() throws {
        let tavily = WebSearchWireFormat.tavilyRequest(query: "q", topK: -1, site: "example.com", recency: "Week")
        #expect(tavily.body["max_results"] as? Int == -1)
        #expect(tavily.body["include_domains"] as? [String] == ["example.com"])
        #expect(tavily.body["time_range"] as? String == "Week")

        func brave(_ recency: String?) throws -> [String: String] {
            let url = WebSearchWireFormat.braveRequestURL(query: "q", topK: 0, site: "example.com", recency: recency)
            let items = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
            return Dictionary(uniqueKeysWithValues: items.map { ($0.name, $0.value ?? "") })
        }
        #expect(try brave("week")["freshness"] == "pw")
        #expect(try brave("Week")["freshness"] == nil)
        #expect(try brave("fortnight")["freshness"] == nil)
        #expect(try brave(nil)["q"] == "q site:example.com")
        #expect(try brave(nil)["count"] == "0")
    }

    /// Both refusals come before any request: there is no file name at all, or the name is `/`.
    @Test func downloadFileWithoutAPathRefusesAnAddressThatNamesNoFile() async throws {
        let workspace = try temporaryWorkspace()
        func failure(_ address: String) async -> (any Error)? {
            let tool = DownloadFileTool(workspace: workspace, flowID: "f", settings: "url=\(address)")
            return await #expect(throws: (any Error).self) { try await tool.run(inputs: []) }
        }
        let bare = await failure("https://example.invalid")
        guard case .missingInlineValue = bare as? FlowError else {
            Issue.record("\(String(describing: bare))")
            return
        }
        let slash = await failure("https://example.invalid/")
        #expect(slash as? FlowWorkspaceError == .escapesFlow("/"), "\(String(describing: slash))")
    }

    @Test(arguments: ["HTTP://example.invalid", "HTTPS://example.invalid"])
    func aSchemeInCapitalsIsRefusedBeforeAnyRequest(address: String) async {
        let error = await #expect(throws: FlowError.self) { try await NetTools.httpGet(address) }
        #expect(String(describing: error).contains("isn't http(s)"), "\(String(describing: error))")
    }

    @Test func theDefaultFileNameIsTheLastPartOfTheAddressesPath() {
        #expect(URL(string: "https://example.com/files/report.pdf?seite=2")?.lastPathComponent == "report.pdf")
    }

    @Test(arguments: ["/etc/hosts", "~/rechnung.pdf", "../rechnung.pdf", "downloads/../../rechnung.pdf"])
    func downloadFilePathsOutsideTheFlowAreRefused(path: String) throws {
        let workspace = try temporaryWorkspace()
        #expect(throws: FlowWorkspaceError.self) { try workspace.resolve(path, flowID: "f") }
    }

    @Test func replacingAFolderMovesItIntoTrash() throws {
        let directory = try temporaryWorkspace().root
        let folder = directory.appendingPathComponent("docs", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("alt".utf8).write(to: folder.appendingPathComponent("alt.txt"))
        let incoming = directory.appendingPathComponent(".docs.tmp")
        try Data("neu".utf8).write(to: incoming)

        try FlowParity.replace(dest: folder, with: incoming)

        #expect(try String(contentsOf: folder, encoding: .utf8) == "neu")
        let trash = directory.appendingPathComponent(".trash")
        let moved = try #require(try FileManager.default.contentsOfDirectory(atPath: trash.path).first)
        #expect(moved.hasPrefix("docs."))
        #expect(FileManager.default.fileExists(atPath: trash.appendingPathComponent(moved)
            .appendingPathComponent("alt.txt").path))
    }

    // MARK: - 9: no secrets

    @Test func noSampleLooksLikeASecret() throws {
        let banned = ["authorization", "bearer", "token", "api-key", "apikey", "x-api-key", "cookie", "password", "secret"]
        for entry in try writtenEntries() {
            for example in entry.help.examples {
                for word in banned {
                    #expect(!example.lowercased().contains(word), "\(entry.task) / \(entry.key) / \(example)")
                }
            }
        }
    }

    // MARK: - 10: the paths *Use* takes

    @Test func useWritesAShownEscapeIntoSeparatorAsTypingItDoes() throws {
        let shown = "\\n"
        let passed = FlowRowInspectorView.unescapedFromDisplay(shown)
        for start in [nil, "separator=\", \""] as [String?] {
            let used = row("Join Text", settings: start)
            let typed = row("Join Text", settings: start)
            let usedModel = try editor([used])
            let typedModel = try editor([typed])
            usedModel.selectedRowID = used.id
            typedModel.selectedRowID = typed.id

            usedModel.useSettingSample("separator", text: passed, for: used.id)
            if start == nil { typedModel.chooseSetting("separator", for: typed.id) }
            typedModel.editSettingField("separator", text: passed, for: typed.id)

            #expect(value("separator", usedModel, used) == "\n")
            #expect(settings(usedModel, used) == settings(typedModel, typed))
            #expect(usedModel.undoStack.count == 1)
            usedModel.undo()
            #expect(settings(usedModel, used) == start)
        }
    }

    @Test func useKeepsTypographicQuotesInASeparator() throws {
        let sample = " \u{201E}und\u{201C} "
        for start in [nil, "separator=x"] as [String?] {
            let r = row("Join Text", settings: start)
            let model = try editor([r])
            model.selectedRowID = r.id

            model.useSettingSample("separator", text: sample, for: r.id)

            #expect(scalars(value("separator", model, r)) == scalars(sample))
            #expect(model.undoStack.count == 1)
        }
    }

    @Test(arguments: ["Rechnung", "\u{201E}M\u{00FC}ller\u{201C}", "Herrn Schmidt", " "])
    func useAddsAnExceptionKeyWithItsValueInOneStep(sample: String) throws {
        let r = row("Replace", settings: "find=Mahnung")
        let model = try editor([r])
        model.selectedRowID = r.id

        model.useSettingSample("with", text: sample, for: r.id)

        #expect(scalars(value("with", model, r)) == scalars(sample))
        #expect(model.settingFieldKeys(for: r.id) == ["find", "with"])
        #expect(model.undoStack.count == 1)
        model.undo()
        #expect(settings(model, r) == "find=Mahnung")
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func useOnAnExceptionKeyWithAPendingFieldIsOneStep() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.selectedRowID = r.id
        model.chooseSetting("find", for: r.id)

        model.useSettingSample("with", text: "Re\u{00E7}u", for: r.id)

        #expect(settings(model, r) == "with=Re\u{00E7}u")
        #expect(model.settingFieldKeys(for: r.id) == ["find", "with"])
        #expect(model.undoStack.count == 1)
    }

    /// The quote straightening (R8) and its exceptions (AS-R10) are the field's own.
    @Test func useStraightensQuotesExactlyWhereTypingDoes() throws {
        for (task, key) in [("HTTP Get", "url"), ("Replace", "find"), ("Replace", "with")] {
            let sample = "\u{201E}M\u{00FC}ller\u{201C}"
            let start = key == "with" ? "with=x" : nil
            let used = row(task, settings: start)
            let typed = row(task, settings: start)
            let usedModel = try editor([used])
            let typedModel = try editor([typed])
            usedModel.selectedRowID = used.id
            typedModel.selectedRowID = typed.id

            usedModel.useSettingSample(key, text: sample, for: used.id)
            typedModel.typeSettingField(key, text: sample, for: typed.id)

            #expect(settings(usedModel, used) == settings(typedModel, typed), "\(task) / \(key)")
            #expect(value(key, usedModel, used) == (task == "Replace" ? sample : "\"M\u{00FC}ller\""), "\(task) / \(key)")
        }
    }

    @Test func useOnAKeyNotOnTheRowShowsItsField() throws {
        let r = row("HTTP Get")
        let model = try editor([r])
        model.selectedRowID = r.id

        model.useSettingSample("headers", text: "Accept-Language:de-DE", for: r.id)

        #expect(model.settingFieldKeys(for: r.id).contains("headers"))
        #expect(value("headers", model, r) == "Accept-Language:de-DE")
    }

    @Test func useOnARowThatIsNotSelectedOrIsGoneDoesNothing() throws {
        let r = row("HTTP Get")
        let other = row("Replace")
        let model = try editor([r, other])
        model.selectedRowID = other.id
        let before = model.document

        model.useSettingSample("timeout", text: "60", for: r.id)
        model.useSettingSample("timeout", text: "60", for: UUID())
        model.selectedRowID = nil
        model.useSettingSample("with", text: "x", for: other.id)

        #expect(model.document == before)
        #expect(model.undoStack.isEmpty)
    }

    @Test(arguments: [("HTTP Get", "timeout", "timeout=60", "60"),
                      ("HTTP Get", "headers", "headers=\"Accept-Language:de-DE\"", "Accept-Language:de-DE"),
                      ("Replace", "with", "with=Rechnung", "Rechnung"),
                      ("Join Text", "separator", "separator=\" und \"", " und ")])
    func useOfTheCurrentValueAddsNoUndoStep(task: String, key: String, start: String, sample: String) throws {
        let r = row(task, settings: start)
        let model = try editor([r])
        model.selectedRowID = r.id

        model.useSettingSample(key, text: sample, for: r.id)

        #expect(settings(model, r) == start)
        #expect(model.undoStack.isEmpty)
    }

    // MARK: - 11: the view is wired to it

    @Test func theStepTabDrawsTheHelpButtonsAndUsesTheModelsMethod() throws {
        let view = try source("Views/Flows/FlowRowInspectorView.swift")
        func count(_ needle: String) -> Int { view.components(separatedBy: needle).count - 1 }
        func slice(from start: String, to end: String) throws -> String {
            let lower = try #require(view.range(of: start), "\(start)")
            let upper = try #require(view.range(of: end, range: lower.upperBound..<view.endIndex), "\(end)")
            return String(view[lower.lowerBound..<upper.lowerBound])
        }

        let header = try slice(from: "private func settingsSection", to: "private func settingField(")
        #expect(header.contains("rowHelpButton(row)"))
        let field = try slice(from: "private func settingField(", to: "private func removeSettingButton")
        #expect(field.contains("settingHelpButton(key: key, row: row)"))
        let separator = try slice(from: "private func separatorField", to: "static func escapedForDisplay")
        #expect(separator.contains("settingHelpButton(key: \"separator\", row: row)"))

        #expect(count("questionmark.circle") >= 2)
        #expect(count("accessibilityLabel(\"Explain the \\(key) setting\")") == 1)
        #expect(count("accessibilityLabel(\"Explain this row's settings\")") == 1)
        #expect(count(".help(\"Explain \\(key)\")") == 1)
        #expect(count(".popover(") == 2)
        #expect(count("model.useSettingSample(key, text: text, for: rowID)") == 1)
        #expect(count("key == \"separator\" ? Self.unescapedFromDisplay(example) : example") == 1)
        #expect(count("useExample(") == 3)   // the method and its two callers
    }

    // MARK: - 12: a read-only pane (SH-Q11), the real view in a window

    private enum Pane: CaseIterable {
        case editor          // the flow editor
        case flowList        // a user's flow in the flow list: read-only
        case galleryFlow     // a bundled flow in the flow list: read-only and frozen

        var editable: Bool { self == .editor }
        var frozen: Bool { self == .galleryFlow }
    }

    /// The inspector on `target`, under a row that can feed it.
    private func hosted(_ target: Row, _ pane: Pane) throws -> (HostedView, FlowEditorModel) {
        let model = try editor([row("Template", settings: "\"x\""), target])
        model.selectedRowID = target.id
        let view = FlowRowInspectorView(model: model, rowID: target.id, catalog: [], totalRAMGB: 64,
                                        editable: pane.editable, isFrozen: pane.frozen)
        return (HostedView(view, width: 420, height: 1200), model)
    }

    @Test(arguments: Pane.allCases)
    private func theFieldHelpOpensOnEveryPaneAndOnlyTheEditorOffersUse(pane: Pane) async throws {
        let (host, _) = try hosted(row("HTTP Get", settings: "url=https://example.com/a; timeout=45"), pane)
        defer { host.close() }
        for key in ["url", "timeout"] {
            let button = try await host.element(labelled: "Explain the \(key) setting")
            #expect(host.isEnabled(button), "\(key)")
        }
        let popover = try await host.popover(opening: "Explain the timeout setting")
        defer { popover.close() }
        let shown = try await host.texts(of: popover, containing: "How long the row waits")
        #expect(host.useLabels(popover) == (pane.editable ? ["Use 10 for timeout", "Use 60 for timeout"] : []))
        #expect(shown.contains(SettingHelpCatalog.readOnlyLine) == !pane.editable, "\(shown)")
    }

    @Test(arguments: Pane.allCases)
    private func theHeaderHelpOpensOnEveryPaneAndOnlyTheEditorOffersUse(pane: Pane) async throws {
        let (host, _) = try hosted(row("HTTP Get", settings: "timeout=45"), pane)
        defer { host.close() }
        let button = try await host.element(labelled: "Explain this row's settings")
        #expect(host.isEnabled(button))
        let popover = try await host.popover(opening: "Explain this row's settings")
        defer { popover.close() }
        // One disclosure per key, in menu order: url, headers, timeout.
        let triangles = try await host.disclosures(in: popover, count: 3)
        host.press(triangles[2])
        let shown = try await host.texts(of: popover, containing: "Seconds, a number")
        #expect(host.useLabels(popover) == (pane.editable ? ["Use 10 for timeout", "Use 60 for timeout"] : []))
        #expect(shown.contains(SettingHelpCatalog.readOnlyLine) == !pane.editable, "\(shown)")
    }

    @Test(arguments: [false, true])
    func thePopoversOnTheirOwnDrawUseOnlyWhenGivenAnAction(withAction: Bool) async throws {
        let catalog = try catalog()
        let help = try #require(SettingHelpCatalog.help(for: row("HTTP Get"), key: "timeout", catalog: catalog))
        let field = HostedView(SettingHelpPopover(help: help, onUse: withAction ? { _ in } : nil), width: 320, height: 420)
        defer { field.close() }
        let shown = try await field.texts(of: field.window, containing: "How long the row waits")
        #expect(field.useLabels(field.window) == (withAction ? ["Use 10 for timeout", "Use 60 for timeout"] : []))
        #expect(shown.contains(SettingHelpCatalog.readOnlyLine) == !withAction, "\(shown)")

        let list = HostedView(SettingsHelpListPopover(rowNote: nil, entries: [.init(key: "timeout", help: help)],
                                                      emptyMessage: "", onUse: withAction ? { _, _ in } : nil),
                              width: 320, height: 420)
        defer { list.close() }
        list.press(try await list.disclosures(in: list.window, count: 1)[0])
        let expanded = try await list.texts(of: list.window, containing: "Seconds, a number")
        #expect(list.useLabels(list.window) == (withAction ? ["Use 10 for timeout", "Use 60 for timeout"] : []))
        #expect(expanded.contains(SettingHelpCatalog.readOnlyLine) == !withAction, "\(expanded)")
    }

    /// FX-7: the word "Details" flips the same expansion the chevron does, and every entry starts collapsed.
    @Test func theWordDetailsTogglesTheSameExpansionAsTheChevronAndEntriesStartCollapsed() async throws {
        let help = try #require(SettingHelpCatalog.help(for: row("HTTP Get"), key: "timeout", catalog: try catalog()))
        let list = HostedView(SettingsHelpListPopover(rowNote: nil, entries: [.init(key: "timeout", help: help)],
                                                      emptyMessage: "", onUse: nil),
                              width: 320, height: 420)
        defer { list.close() }
        func showing() -> Bool {
            list.elements(of: list.window).filter { list.role($0) == "AXStaticText" }
                .map { (list.valueOrLabel($0)) }.contains { $0.contains("Seconds, a number") }
        }
        func settles(on expected: Bool) async throws -> Bool {
            for _ in 0..<60 {
                if showing() == expected { return true }
                try await Task.sleep(for: .milliseconds(50))
            }
            return showing() == expected
        }
        let word = try await list.element(labelled: "Details for timeout")
        let chevron = try await list.disclosures(in: list.window, count: 1)[0]
        #expect(try await settles(on: false), "an entry starts collapsed")

        list.press(word)
        #expect(try await settles(on: true), "pressing the word opens it")
        list.press(word)
        #expect(try await settles(on: false), "pressing the word closes it once, not twice")
        list.press(chevron)
        #expect(try await settles(on: true), "the chevron opens it")
        list.press(word)
        #expect(try await settles(on: false), "the word closes what the chevron opened: one state")
        list.press(word)
        #expect(try await settles(on: true))
        list.press(chevron)
        #expect(try await settles(on: false), "the chevron closes what the word opened")
    }

    /// FX-7: what accessibility's press can't show (it toggles the label natively, so the hosted test above passes with or without the
    /// change): the label carries its own tap that flips the one `expanded` set the chevron's binding reads and writes.
    @Test func theDetailsLabelCarriesATapOnTheSameExpansionState() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let source = try String(contentsOf: repository.appendingPathComponent("MLXUI/Views/Flows/SettingHelpPopover.swift"),
                                encoding: .utf8)
        let list = try #require(source.components(separatedBy: "struct SettingsHelpListPopover").last?
            .components(separatedBy: "private struct SettingHelpDetail").first)
        #expect(list.contains("@State private var expanded: Set<String> = []"), "every entry starts collapsed")
        #expect(list.contains("DisclosureGroup(isExpanded: isExpanded(entry.key))"))
        let label = try #require(list.components(separatedBy: "} label: {").last)
        #expect(label.contains("Text(\"Details\")"))
        #expect(label.contains(".contentShape(Rectangle())"))
        #expect(label.contains(".onTapGesture { isExpanded(entry.key).wrappedValue.toggle() }"))
        #expect(label.contains(".accessibilityLabel(\"Details for \\(entry.key)\")"))
        #expect(!label.contains("Button"), "one control for VoiceOver, not a second focusable one")
        #expect(list.contains("expanded.insert(key)") && list.contains("expanded.remove(key)"))
    }

    /// Both text-field shapes and the separator's, and the two fields that have a remove button.
    @Test(arguments: [("HTTP Get", "url=https://example.com/a; timeout=45", ["https://example.com/a", "45"], 0),
                      ("Web Search", "query=Brot; top_k=2", ["Brot", "2"], 0),
                      ("Replace", "find=a; with=\"\"", ["a", ""], 1),
                      ("Join Text", "separator=x", ["x"], 1)])
    func onlyTheEditorCanWriteASetting(task: String, start: String, values: [String], removeButtons: Int) async throws {
        for pane in Pane.allCases {
            let target = row(task, settings: start)
            let (host, model) = try hosted(target, pane)
            defer { host.close() }
            _ = try await host.element(labelled: "Explain this row's settings")
            let name = "\(task), \(pane)"

            let removes = host.elements(of: host.window).filter { host.label($0).hasPrefix("Remove the ") }
            #expect(removes.count == removeButtons, "\(name)")
            #expect(removes.allSatisfy { host.isEnabled($0) == pane.editable }, "\(name)")
            // The input picker and *Add a setting…*.
            let menus = host.elements(of: host.window).filter { host.role($0) == "AXMenuButton" }
            #expect(menus.count == 2, "\(name)")
            #expect(menus.allSatisfy { host.isEnabled($0) == pane.editable }, "\(name)")

            let fields = try await host.textFields(count: values.count)
            #expect(fields.map(\.stringValue) == values, "\(name)")
            for (field, value) in zip(fields, values) {
                #expect(field.isEnabled == pane.editable, "\(name): \(value)")
                let before = settings(model, target)
                host.window.makeFirstResponder(field)
                try await Task.sleep(for: .milliseconds(200))
                let editor = field.currentEditor() as? NSTextView
                #expect(!pane.editable || editor != nil, "\(name): \(value) takes no typing")
                if let editor {
                    editor.setSelectedRange(NSRange(location: editor.string.utf16.count, length: 0))
                    editor.insertText("9", replacementRange: editor.selectedRange())
                }
                try await Task.sleep(for: .milliseconds(200))
                host.window.makeFirstResponder(nil)
                try await Task.sleep(for: .milliseconds(200))
                #expect((scalars(settings(model, target)) != scalars(before)) == pane.editable, "\(name): \(value)")
            }
            if !pane.editable {
                #expect(scalars(settings(model, target)) == scalars(start), "\(name)")
                #expect(model.undoStack.isEmpty, "\(name)")
            }
        }
    }

    // MARK: - 13: the other sections are as disabled as before

    @Test(arguments: Pane.allCases)
    private func everyControlButTheHelpFollowsTheReadOnlyState(pane: Pane) async throws {
        let (host, _) = try hosted(row("Summarize", settings: "temperature=0.2"), pane)
        defer { host.close() }
        _ = try await host.element(labelled: "Explain this row's settings")
        let controls = ["AXButton", "AXMenuButton", "AXTextField", "AXDisclosureTriangle"]
        let found = host.elements(of: host.window).filter { controls.contains(host.role($0)) }
        let help = found.filter { host.label($0).hasPrefix("Explain ") }
        #expect(help.count == 2)
        #expect(help.allSatisfy { host.isEnabled($0) })
        for control in found where !host.label(control).hasPrefix("Explain ") {
            #expect(host.isEnabled(control) == pane.editable, "\(host.role(control)) \(host.label(control))")
        }
        // The model picker and the input picker.
        #expect(found.filter { host.role($0) == "AXMenuButton" }.count == 2)
        let raw = found.filter { host.label($0) == "Raw settings" }
        #expect(raw.count == (pane.frozen ? 0 : 1))
        if let disclosure = raw.first {
            host.press(disclosure)
            try await Task.sleep(for: .milliseconds(600))
            let boxes = host.views().compactMap { $0 as? NSTextView }.filter { $0.string == "temperature=0.2" }
            #expect(boxes.contains(where: \.isEditable) == pane.editable)
        }
    }
}

/// A SwiftUI view in a window of the test host, read and pressed through accessibility.
@MainActor
private final class HostedView {
    let window: NSWindow

    init(_ view: some View, width: CGFloat, height: CGFloat) {
        // SwiftUI builds its accessibility tree only for an assistive client.
        Self.announceAssistiveClient(true)
        window = NSWindow(contentRect: NSRect(x: 120, y: 40, width: width, height: height), styleMask: [.titled],
                          backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: view.frame(width: width, height: height))
        window.makeKeyAndOrderFront(nil)
    }

    func close() {
        window.close()
        Self.announceAssistiveClient(false)
    }

    private static func announceAssistiveClient(_ present: Bool) {
        let setter = NSSelectorFromString("accessibilitySetValue:forAttribute:")
        for name in ["AXEnhancedUserInterface", "AXManualAccessibility"] {
            _ = NSApp.perform(setter, with: NSNumber(value: present), with: name as NSString)
        }
    }

    // MARK: reading

    private func object(_ element: NSObject, _ name: String) -> Any? {
        let selector = NSSelectorFromString(name)
        guard element.responds(to: selector) else { return nil }
        return element.perform(selector)?.takeUnretainedValue()
    }

    /// For the accessibility methods that return a `BOOL`, which `perform` can't carry.
    private func flag(_ element: NSObject, _ name: String) -> Bool {
        let selector = NSSelectorFromString(name)
        guard element.responds(to: selector) else { return false }
        typealias Method = @convention(c) (AnyObject, Selector) -> Bool
        return unsafeBitCast(element.method(for: selector), to: Method.self)(element, selector)
    }

    private func tree(_ element: Any, _ depth: Int) -> [NSObject] {
        guard depth < 40, let element = element as? NSObject else { return [] }
        let children = (object(element, "accessibilityChildren") as? [Any]) ?? []
        return [element] + children.flatMap { tree($0, depth + 1) }
    }

    func elements(of window: NSWindow) -> [NSObject] {
        window.contentView.map { tree($0, 0) } ?? []
    }

    func label(_ element: NSObject) -> String { (object(element, "accessibilityLabel") as? String) ?? "" }
    func role(_ element: NSObject) -> String { (object(element, "accessibilityRole") as? String) ?? "" }
    func isEnabled(_ element: NSObject) -> Bool { flag(element, "isAccessibilityEnabled") }
    func press(_ element: NSObject) { _ = flag(element, "accessibilityPerformPress") }
    func valueOrLabel(_ element: NSObject) -> String { (object(element, "accessibilityValue") as? String) ?? label(element) }

    func useLabels(_ window: NSWindow) -> [String] {
        elements(of: window).map { label($0) }.filter { $0.hasPrefix("Use ") }
    }

    func views() -> [NSView] {
        func all(_ view: NSView) -> [NSView] { [view] + view.subviews.flatMap { all($0) } }
        return window.contentView.map { all($0) } ?? []
    }

    // MARK: waiting

    /// The text fields, top to bottom, once all `count` are drawn: AppKit's views can arrive after the accessibility tree.
    func textFields(count: Int) async throws -> [NSTextField] {
        try await eventually("\(count) text fields") {
            let found = views().compactMap { $0 as? NSTextField }
            return found.count == count
                ? found.sorted { $0.convert($0.bounds, to: nil).midY > $1.convert($1.bounds, to: nil).midY }
                : nil
        }
    }

    private func eventually<Value>(_ what: String, _ find: () -> Value?) async throws -> Value {
        for _ in 0..<100 {
            if let found = find() { return found }
            try await Task.sleep(for: .milliseconds(50))
        }
        return try #require(find(), "never appeared: \(what)")
    }

    func element(labelled wanted: String) async throws -> NSObject {
        try await eventually(wanted) { elements(of: window).first { label($0) == wanted } }
    }

    private func popovers() -> [NSWindow] {
        NSApp.windows.filter { $0.isVisible && String(describing: type(of: $0)).contains("Popover") }
    }

    func popover(opening button: String) async throws -> NSWindow {
        let element = try await element(labelled: button)
        let before = Set(popovers().map(ObjectIdentifier.init))
        press(element)
        return try await eventually("the popover of \(button)") {
            popovers().first { !before.contains(ObjectIdentifier($0)) }
        }
    }

    func disclosures(in window: NSWindow, count: Int) async throws -> [NSObject] {
        try await eventually("\(count) disclosures") {
            let found = elements(of: window).filter { role($0) == "AXDisclosureTriangle" }
            return found.count == count ? found : nil
        }
    }

    /// Every static text in `window`, once one of them holds `fragment`.
    func texts(of window: NSWindow, containing fragment: String) async throws -> [String] {
        try await eventually(fragment) {
            let texts = elements(of: window).filter { role($0) == "AXStaticText" }
                .map { (object($0, "accessibilityValue") as? String) ?? label($0) }
            return texts.contains { $0.contains(fragment) } ? texts : nil
        }
    }
}
