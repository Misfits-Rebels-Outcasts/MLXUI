import Testing
import Foundation
@testable import MLXUIKit

/// AS-2 (`RSI/DelegateAddSettingContracts.md`) — tool, human, Improvise and trigger rows offer exactly the keys their
/// readers read, in menu order (AS-R3), and the stale entries are gone (AS-R4). Strict readers accept every key offered.
struct CatFlowRowSettingKeysTests {

    /// The key map (journal 2026-830) as corrected by AS-2 for the three trigger rows.
    static let expected: [String: [String]] = [
        "Replace": ["find", "pattern", "with"],
        "Save File": ["to"],
        "Make PDF": ["page", "title"],
        "Read Barcode": ["type"],
        "Make Barcode": ["type", "scale"],
        "Split": ["by", "chunk_size", "overlap"],
        "Filter": ["contains", "regex"],
        "Dedupe": ["by", "direction"],
        "Sort": ["by", "direction"],
        "Extract": ["regex"],
        "Join Text": ["separator"],
        "Diff": ["format"],
        "Read Images": ["pattern"],
        "Read Files": ["pattern", "recursive"],
        "Save Images": ["folder", "naming"],
        "Web Fetch": ["url", "as", "timeout"],
        "HTTP Get": ["url", "headers", "timeout"],
        "Fetch Feed": ["url", "max_items", "timeout"],
        "Download File": ["url", "path", "timeout"],
        "Web Search": ["query", "top_k", "site", "recency", "timeout", "provider"],
        "Resize": ["max", "format"],
        "Crop": ["box"],
        "Convert": ["format"],
        "Watermark": ["asset", "position"],
        "Overlay Text": ["text", "position"],
        "Contact Sheet": ["cols", "size"],
        "Extract Frame": ["at"],
        "Trim": ["in", "out"],
        "Detect Edges": ["method", "low", "high"],
        "Range": ["step"],
        "Chart": ["kind", "x", "y"],
        "Store Index": ["name", "embedder", "normalization"],
        "Retrieve": ["top_k", "min_score"],
        "Keyword Search": ["top_k"],
        "Read CSV": ["delimiter"],
        "Read JSON": ["at"],
        "Query Table": ["filter", "group", "columns", "sort", "direction"],
        "Table to Text": ["format"],
        "Merge Record": ["key"],
        "Store Read": ["path", "table"],
        "Store Query": ["path", "table", "filter"],
        "Store Write": ["path", "table", "mode", "key"],
        "Ask Human": ["wait", "timeout", "default"],
        "Human Input": ["wait", "timeout", "default"],
        "Improvise": ["max_actions", "timeout", "workdir"],
        "On File": ["path", "pattern", "settle", "max_runs"],
        "On Schedule": ["at", "max_runs"],
        "On Flow": ["max_runs"],
    ]

    /// Rows with no fixed `key=value` setting to offer (why: `RowSettingKeys.keys(for:)`).
    static let offerNothing = [
        "Read Text", "Read Audio", "Read Image", "Read Video", "Read PDF", "Read Index",
        "Save Text", "Save Audio", "Save Image", "Save Video",
        "Save Context", "Read Context", "Count Context",
        "Count", "Compare", "Calculate", "Template", "Set Field", "Append Row",
        "Stage Send", "Stage Print", "Stage Post",
        "Detect Pose", "Extract Audio", "Mux", "Join Video",
    ]

    private func menu(_ task: String) -> [String] {
        FlowRowInspectorView.knownSettingKeys(for: Row(task: task), catalog: [])
    }

    // MARK: - The menu per row

    @Test(arguments: CatFlowRowSettingKeysTests.expected.keys.sorted())
    func theMenuOffersExactlyTheKeysTheReaderReads(task: String) {
        #expect(TaskCatalog.get(task) != nil, "\(task) isn't a catalog task")
        #expect(menu(task) == Self.expected[task])
    }

    @Test(arguments: CatFlowRowSettingKeysTests.offerNothing)
    func rowsWithNoFixedSettingOfferNothing(task: String) {
        #expect(TaskCatalog.get(task) != nil, "\(task) isn't a catalog task")
        #expect(menu(task) == [])
    }

    /// A tool row added to the catalog later has to be put in one of the two lists above.
    @Test func everyNonModelTaskIsAccountedFor() {
        let listed = Set(Self.expected.keys).union(Self.offerNothing)
        let missing = TaskCatalog.allTasks().filter { $0.taskClass != .model && !listed.contains($0.name) }.map(\.name)
        #expect(missing == [])
    }

    @Test func noRowOffersAKeyTwice() {
        for task in TaskCatalog.allTasks().map(\.name) {
            let keys = menu(task)
            #expect(Set(keys).count == keys.count, "\(task): \(keys)")
        }
    }

    // MARK: - AS-R4: stale and deliberately unoffered keys

    @Test func staleKeysAreGone() {
        for (task, key) in [("Sort", "reverse"), ("Extract", "by"), ("Filter", "by"), ("Count", "group_by"),
                            ("Retrieve", "query"), ("Compare", "mode")] {
            #expect(!menu(task).contains(key), "\(task) still offers \(key)=")
        }
    }

    @Test func pathIsOfferedOnlyOnOnFileDownloadFileAndTheStoreRows() {
        let offering = Self.expected.keys.filter { menu($0).contains("path") }.sorted()
        #expect(offering == ["Download File", "On File", "Store Query", "Store Read", "Store Write"])
    }

    /// These rows read a path and have neither the File section nor the File name box, so the menu is their only field
    /// for it. (`Store Query` and `Store Read` accept a file, so they show the File section as well.)
    @Test(arguments: ["On File", "Download File", "Store Write"])
    func rowsWithNoOtherPathFieldOfferPath(task: String) {
        #expect(!FlowRowInspectorView.hasPathSetting(task))
        #expect(!task.hasPrefix("Save"))
        #expect(menu(task).contains("path"))
    }

    /// `length > 80` is a bare expression, not `length=`.
    @Test func filterDoesNotOfferLength() {
        #expect(!menu("Filter").contains("length"))
    }

    // MARK: - Strict readers accept what the menu offers

    private func value(_ key: String, _ values: [String: String]) throws -> String {
        "\(key)=\(try #require(values[key], "no legal sample value for the offered key \(key)="))"
    }

    @Test func saveFileAcceptsItsOfferedKey() throws {
        let values = ["to": "out/Bericht.pdf"]
        for key in menu("Save File") {
            #expect(try SaveFileSettings.parseTo(value(key, values)) == values[key])
        }
    }

    /// `find=`/`pattern=` each need `with=` beside them and exclude one another, so the legal shapes are pairs.
    @Test func replaceAcceptsEveryOfferedKeyInItsLegalPairs() throws {
        let values = ["find": "Müller", "pattern": "M.ller", "with": "Schmidt"]
        let keys = menu("Replace")
        var used: Set<String> = []
        for pair in [["find", "with"], ["pattern", "with"]] {
            _ = try ReplaceSettings.parse(pair.map { try value($0, values) }.joined(separator: "; "))
            used.formUnion(pair)
        }
        #expect(used == Set(keys))
    }

    @Test func makePdfAcceptsEachKeyAloneAndTogether() throws {
        let values = ["page": "a4", "title": "Jahresbericht"]
        let tokens = try menu("Make PDF").map { try value($0, values) }
        for token in tokens { _ = try MakePdfSettings.parse(token) }
        let both = try MakePdfSettings.parse(tokens.joined(separator: "; "))
        #expect(both.page == "a4")
        #expect(both.title == "Jahresbericht")
    }

    @Test func barcodeRowsAcceptEachKeyAloneAndTogether() throws {
        let values = ["type": "qr", "scale": "4"]
        let read = try menu("Read Barcode").map { try value($0, values) }
        for token in read { _ = try BarcodeSettings.parseRead(token) }
        #expect(try BarcodeSettings.parseRead(read.joined(separator: "; ")) == "qr")

        let make = try menu("Make Barcode").map { try value($0, values) }
        for token in make { _ = try BarcodeSettings.parseMake(token) }
        let both = try BarcodeSettings.parseMake(make.joined(separator: "; "))
        #expect(both.kind == "qr")
        #expect(both.scale == 4)
    }

    @Test func redactAndAlignAcceptTheirOfferedKey() throws {
        for key in menu("Redact") {
            _ = try RedactRowSettings.parse(value(key, ["only": "email"]))
        }
        for key in menu("Align") {
            #expect(try AlignRowRequest.languageCode(settings: value(key, ["lang": "fr"])) == "fr")
        }
    }

    /// `Stage Print` refuses any setting, so it must offer none.
    @Test func stagePrintRefusesASettingAndOffersNone() throws {
        #expect(menu("Stage Print") == [])
        #expect(throws: StagePrintSettingsError.self) { try StagePrintTool.parseSettings("copies=2") }
    }
}
