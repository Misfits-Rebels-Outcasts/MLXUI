import Testing
import Foundation
import CoreGraphics
import Vision
@testable import MLXUIKit

/// SH-2 (`RSI/DelegateSettingHelpContracts.md`) — help for the text and table rows, `Redact` `only` and `Align` `lang`:
/// the real offline reader accepts every sample and does with it what the help says; the defaults that were literals
/// are constants with the same values and behaviour (owner ruling SH-Q10, Boo, 2026-11-30); and each behaviour the
/// help states holds. The coverage, shape, citation, markdown, *Use* and no-secret rules are
/// `CatFlowSettingHelpTests`'. Samples are German or French. No model loads and nothing touches the network.
@MainActor
@Suite
struct CatFlowSettingHelpTextRowsTests {

    static let pairs: [(task: String, key: String)] = [
        ("Replace", "find"), ("Replace", "pattern"), ("Replace", "with"),
        ("Split", "by"), ("Split", "chunk_size"), ("Split", "overlap"),
        ("Filter", "contains"), ("Filter", "regex"),
        ("Dedupe", "by"), ("Dedupe", "direction"),
        ("Sort", "by"), ("Sort", "direction"),
        ("Extract", "regex"), ("Join Text", "separator"), ("Diff", "format"),
        ("Read CSV", "delimiter"), ("Read JSON", "at"),
        ("Query Table", "filter"), ("Query Table", "group"), ("Query Table", "columns"), ("Query Table", "sort"),
        ("Query Table", "direction"),
        ("Table to Text", "format"), ("Merge Record", "key"),
        ("Make PDF", "page"), ("Make PDF", "title"), ("Save File", "to"),
        ("Read Barcode", "type"), ("Make Barcode", "type"), ("Make Barcode", "scale"),
        ("Redact", "only"), ("Align", "lang"),
    ]

    static let models = ["Redact": "Privacy Filter", "Align": "Qwen3 Aligner 0.6B"]

    private func catalog() throws -> [ModelEntry] { try CatFlowModelRowSettingKeysTests.catalog() }

    private func row(_ task: String, settings: String? = nil) -> Row {
        Row(task: task, model: Self.models[task], settings: settings)
    }

    private func help(_ task: String, _ key: String) throws -> SettingHelp {
        try #require(SettingHelpCatalog.help(for: row(task), key: key, catalog: try catalog()), "\(task) / \(key)")
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-sh2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func editor(_ rows: [Row]) throws -> FlowEditorModel {
        FlowEditorModel(name: "SH2",
                        document: FlowDocument(version: "0.8", headerKeyword: "mlxflow", rows: rows),
                        workspace: FlowWorkspace(root: try temporaryDirectory()), sampleSourceDir: nil)
    }

    /// The settings the row holds after *Use* writes `example`, as the popover passes it, beside `companion`.
    private func used(_ task: String, _ key: String, _ example: String, with companion: String? = nil) throws -> String {
        let target = row(task, settings: companion)
        let model = try editor([target])
        model.selectedRowID = target.id
        let passed = key == "separator" ? FlowRowInspectorView.unescapedFromDisplay(example) : example
        model.useSettingSample(key, text: passed, for: target.id)
        return try #require(model.row(withID: target.id)?.settings, "\(task) / \(key) / \(example)")
    }

    /// What a field's typing leaves on the row.
    private func typed(_ task: String, _ key: String, _ text: String, on settings: String? = nil) throws -> String? {
        let target = row(task, settings: settings)
        let model = try editor([target])
        model.selectedRowID = target.id
        model.typeSettingField(key, text: text, for: target.id)
        return model.row(withID: target.id)?.settings
    }

    private func asset(_ values: [String]) -> Asset {
        Asset(items: values.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
    }

    private func values(_ asset: Asset) -> [String] { asset.items.map { $0.value ?? "" } }

    private func replace(_ text: String, _ settings: String) async throws -> String {
        try await values(ReplaceTool(settings: settings).run(asset([text])) { _ in })[0]
    }

    private func split(_ text: String, _ settings: String) async throws -> [String] {
        try await values(SplitTool(settings: settings).run(asset([text])) { _ in })
    }

    private func filter(_ texts: [String], _ settings: String) async throws -> [String] {
        try await values(FilterTool(settings: settings).run(asset(texts)) { _ in })
    }

    private func dedupe(_ texts: [String], _ settings: String) async throws -> [String] {
        try await values(DedupeTool(settings: settings).run(asset(texts)) { _ in })
    }

    private func sort(_ texts: [String], _ settings: String) async throws -> [String] {
        try await values(SortTool(settings: settings).run(asset(texts)) { _ in })
    }

    private func extract(_ text: String, _ settings: String) async throws -> [String] {
        try await values(ExtractTool(settings: settings).run(asset([text])) { _ in })
    }

    private func join(_ texts: [String], _ settings: String) async throws -> String {
        try await values(JoinTextTool(settings: settings).run(asset(texts)) { _ in })[0]
    }

    private func diff(_ old: [String], _ new: [String]?, _ settings: String) async throws -> String {
        let inputs = [asset(old)] + (new.map { [asset($0)] } ?? [])
        return try await values(DiffTool(settings: settings).run(inputs: inputs))[0]
    }

    private func words(_ count: Int) -> String { (1...count).map { "Wort\($0)" }.joined(separator: " ") }

    private func file(_ name: String, _ contents: String) throws -> URL {
        let url = try temporaryDirectory().appendingPathComponent(name)
        try Data(contents.utf8).write(to: url)
        return url
    }

    private struct Table: Equatable {
        var columns: [String]
        var rows: [[String]]
    }

    private func table(_ asset: Asset) throws -> Table {
        let (columns, rows) = try TableTool.readTable(from: try #require(asset.items.first?.path))
        return Table(columns: columns, rows: rows.map { $0.map { TableTool.cellText($0) } })
    }

    private func tableItem(_ columns: [String], _ rows: [[Any?]]) throws -> Item {
        try TableTool.tableItem(columns: columns, rows: rows, in: try temporaryDirectory())
    }

    /// City, amount, customer and count, in no order.
    private func invoices() throws -> Item {
        try tableItem(["stadt", "betrag", "kunde", "anzahl", "name"], [
            ["Köln", 100, "Weber", 3, "Zeta"],
            ["Bonn", 250, "Weber", 1, "Alpha"],
            ["Köln", 40, "Roux", 2, "Mitte"],
        ])
    }

    private func query(_ settings: String, _ item: Item? = nil) throws -> Table {
        let input = try item ?? invoices()
        return try table(try TableTool.queryTable(settings: settings, from: input))
    }

    private func text(of settings: String?, _ item: Item) throws -> String {
        try values(TableTool.tableToText(settings: settings, from: item))[0]
    }

    private func pdf(_ settings: String?, text: String = "Guten Tag") throws -> CGPDFDocument {
        let out = try MakePDFTool.make(inputs: [asset([text])], settings: settings, outDirectory: try temporaryDirectory())
        let path = try #require(out.items.first?.path)
        return try #require(CGPDFDocument(path as CFURL))
    }

    private func pageSize(_ document: CGPDFDocument) throws -> CGSize {
        try #require(document.page(at: 1)).getBoxRect(.mediaBox).size
    }

    private func pdfTitle(_ document: CGPDFDocument) -> String? {
        var string: CGPDFStringRef?
        guard let info = document.info, CGPDFDictionaryGetString(info, "Title", &string), let string else { return nil }
        return CGPDFStringCopyTextString(string) as String?
    }

    private func barcode(_ text: String, _ settings: String?) throws -> Item {
        try #require(try MakeBarcodeTool.make(inputs: [asset([text])], settings: settings,
                                              outDirectory: try temporaryDirectory()).items.first)
    }

    private func scan(_ image: Item, _ settings: String?) throws -> String {
        try values(ReadBarcodeTool.run(inputs: [Asset(items: [image])], settings: settings))[0]
    }

    private func width(_ image: Item) throws -> Int {
        try ImageTools.load(try #require(image.path)).width
    }

    private func codes(_ rows: [Row]) throws -> [String] {
        let model = try editor(rows)
        return FlowValidator.checkFlow(try CatParser.parseForValidation(model.catText),
                                       registry: CuratedManifest.installedFlowRegistry()).map(\.code)
    }

    private func redactManifest() throws -> CuratedManifest {
        let entry = try #require(CatalogBridge.entry(for: "Privacy Filter"))
        return try #require(CuratedManifest.load(manifestFile: entry.manifestFile))
    }

    // MARK: - what is written

    @Test func exactlyTheseThirtyTwoPairsWereAdded() throws {
        #expect(Self.pairs.count == 32)
        for (task, key) in Self.pairs {
            _ = try help(task, key)
            #expect(!SettingHelpCatalog.todo.contains(SettingHelpTodo(task: task, key: key)), "\(task) / \(key)")
        }
        #expect(SettingHelpCatalog.todo.count == 0)
    }

    @Test func theRedactAndAlignHelpIsOnTheirOwnRowsOnly() throws {
        let catalog = try catalog()
        let own = try [help("Redact", "only").howTheRowUsesIt, help("Align", "lang").howTheRowUsesIt]
        CatFlowModelRowSettingKeysTests().withAppleReady {
            var written: Set<String> = []
            for pair in CatFlowModelRowSettingKeysTests.pairs(catalog) {
                let target = Row(task: pair.task, model: pair.display)
                for key in RowSettingKeys.menu(for: target, catalog: catalog)
                where SettingHelpCatalog.help(for: target, key: key, catalog: catalog)
                    .map({ own.contains($0.howTheRowUsesIt) }) == true {
                    written.insert("\(pair.display) / \(pair.task) / \(key)")
                }
            }
            #expect(written == ["Privacy Filter / Redact / only", "Qwen3 Aligner 0.6B / Align / lang"])
        }
        for (task, key) in [("Redact", "only"), ("Align", "lang")] {
            #expect(SettingHelpCatalog.help(for: Row(task: task), key: key, catalog: catalog) == nil, "\(task), no model")
            #expect(SettingHelpCatalog.help(for: Row(task: task, model: "Qwen3 8B"), key: key, catalog: catalog) == nil)
            #expect(SettingHelpCatalog.help(for: row(task), key: key, catalog: []) == nil, "\(task), not offered")
        }
    }

    @Test func theFilterRowHasARowNoteAndNoOtherAddedRowHas() throws {
        let catalog = try catalog()
        for task in Set(Self.pairs.map(\.task)) {
            let note = SettingHelpCatalog.rowNote(for: row(task), catalog: catalog)
            #expect(note == (task == "Filter"
                ? "A rule such as `length>40` or `length >= 40` also filters, by each text's length in characters; "
                    + "`length=>40` is silently ignored."
                : nil), "\(task)")
        }
    }

    // MARK: - 1: every sample, accepted by the real reader and doing what it should

    @Test func everyAddedSampleDoesWhatItsReaderSays() async throws {
        var checked = 0
        for (task, key) in Self.pairs {
            for example in try help(task, key).examples {
                try await check(task, key, example)
                checked += 1
            }
        }
        #expect(checked == 67)
    }

    private func check(_ task: String, _ key: String, _ example: String) async throws {
        let name = Comment(rawValue: "\(task) / \(key) / \(example)")
        switch (task, key, example) {
        case ("Replace", "find", "Herr Müller"):
            let settings = try used(task, key, example, with: "with=\"Frau Weber\"")
            #expect(try await replace("Lieber Herr Müller, Herr Maier fehlt.", settings)
                    == "Lieber Frau Weber, Herr Maier fehlt.", name)
        case ("Replace", "find", "„Entwurf“"):
            let settings = try used(task, key, example, with: "with=Endfassung")
            #expect(try await replace("Status: „Entwurf“ (Entwurf)", settings) == "Status: Endfassung (Entwurf)", name)
        case ("Replace", "pattern", "emails"):
            let settings = try used(task, key, example)
            #expect(try await replace("Kontakt: anna@example.de", settings) == "Kontakt: <EMAIL>", name)
        case ("Replace", "pattern", "\\d{5}"):
            let settings = try used(task, key, example, with: "with=PLZ")
            #expect(try await replace("50667 Köln", settings) == "PLZ Köln", name)
        case ("Replace", "pattern", "(?i)entwurf"):
            let settings = try used(task, key, example, with: "with=Fassung")
            #expect(try await replace("ENTWURF und Entwurf", settings) == "Fassung und Fassung", name)
        case ("Replace", "with", "Frau Weber"):
            let settings = try used(task, key, example, with: "find=\"Herr Müller\"")
            #expect(try await replace("An Herr Müller", settings) == "An Frau Weber", name)
        case ("Replace", "with", "[entfernt]"):
            let settings = try used(task, key, example, with: "pattern=emails")
            #expect(try await replace("Von anna@example.de", settings) == "Von [entfernt]", name)

        case ("Split", "by", "sentences"):
            #expect(try await split("Guten Tag. Wie geht's? Gut.", try used(task, key, example))
                    == ["Guten Tag.", "Wie geht's?", "Gut."], name)
        case ("Split", "by", "lines"):
            #expect(try await split("Erste Zeile\n\nZweite Zeile", try used(task, key, example))
                    == ["Erste Zeile", "Zweite Zeile"], name)
        case ("Split", "by", "headings"):
            #expect(try await split("Vorwort\n# Eins\nText\n# Zwei", try used(task, key, example))
                    == ["Vorwort", "# Eins\nText", "# Zwei"], name)
        case ("Split", "chunk_size", _):
            let size = try #require(Int(example))
            let pieces = try await split(words(600), try used(task, key, example))
            #expect(pieces.map { $0.split(separator: " ").count }
                    == (size == 100 ? Array(repeating: 100, count: 6) : [500, 100]), name)
        case ("Split", "overlap", _):
            let overlap = try #require(Int(example))
            let pieces = try await split(words(400), try used(task, key, example))
            #expect(pieces.count == 3, name)
            #expect(pieces[1].hasPrefix("Wort\(200 - overlap + 1) "), name)

        case ("Filter", "contains", "Rechnung"):
            #expect(try await filter(["Rechnung 12", "Mahnung", "rechnung"], try used(task, key, example))
                    == ["Rechnung 12"], name)
        case ("Filter", "contains", "Müller GmbH"):
            #expect(try await filter(["Müller GmbH, Köln", "Mueller GmbH"], try used(task, key, example))
                    == ["Müller GmbH, Köln"], name)
        case ("Filter", "regex", "\\d{4}-\\d{2}-\\d{2}"):
            #expect(try await filter(["Fällig 2026-11-30", "Fällig 30.11.2026"], try used(task, key, example))
                    == ["Fällig 2026-11-30"], name)
        case ("Filter", "regex", "(?i)^mahnung"):
            #expect(try await filter(["MAHNUNG 1", "Letzte Mahnung"], try used(task, key, example))
                    == ["MAHNUNG 1"], name)

        case ("Dedupe", "by", _):
            let kept = try await dedupe(["Straße  Köln", "STRASSE köln", "Bonn"], try used(task, key, example))
            #expect(kept == (example == "normalized" ? ["Straße  Köln", "Bonn"]
                                                     : ["Straße  Köln", "STRASSE köln", "Bonn"]), name)
        case ("Dedupe", "direction", _):
            let kept = try await dedupe(["Köln", "Bonn", "Köln"], try used(task, key, example))
            #expect(kept == (example == "last" ? ["Bonn", "Köln"] : ["Köln", "Bonn"]), name)

        case ("Sort", "by", _):
            let sorted = try await sort(["Zebra", "Öl", "Apfel!"], try used(task, key, example))
            #expect(sorted == (example == "length" ? ["Öl", "Zebra", "Apfel!"] : ["Apfel!", "Zebra", "Öl"]), name)
        case ("Sort", "direction", _):
            let sorted = try await sort(["Birne", "Apfel", "Dattel"], try used(task, key, example))
            #expect(sorted == (example == "desc" ? ["Dattel", "Birne", "Apfel"] : ["Apfel", "Birne", "Dattel"]), name)

        case ("Extract", "regex", "\\d{4}-\\d{2}-\\d{2}"):
            #expect(try await extract("Vom 2026-11-01 bis 2026-11-30.", try used(task, key, example))
                    == ["2026-11-01", "2026-11-30"], name)
        case ("Extract", "regex", "RE-(\\d+)"):
            #expect(try await extract("RE-17 und RE-42", try used(task, key, example)) == ["17", "42"], name)

        case ("Join Text", "separator", _):
            let expected = [", ": "Köln, Bonn", "\\n\\n": "Köln\n\nBonn", " | ": "Köln | Bonn"]
            #expect(try await join(["Köln", "Bonn"], try used(task, key, example)) == expected[example], name)

        case ("Diff", "format", _):
            let out = try await diff(["eins\nzwei"], ["eins\ndrei"], try used(task, key, example))
            #expect(out == (example == "unified" ? "--- \n+++ \n@@ -1,2 +1,2 @@\n eins\n-zwei\n+drei"
                                                 : "  eins\n- zwei\n+ drei"), name)

        case ("Read CSV", "delimiter", _):
            let url = try file("orte.csv", "Stadt\(example)Betrag\nKöln\(example)3\n")
            let read = try table(try TableTool.readCSV(settings: try used(task, key, example), from: url))
            #expect(read == Table(columns: ["Stadt", "Betrag"], rows: [["Köln", "3"]]), name)

        case ("Read JSON", "at", "data.items"):
            let url = try file("a.json", #"{"data":{"items":[{"Stadt":"Köln"}]}}"#)
            let read = try table(try TableTool.readJSON(settings: try used(task, key, example), from: url))
            #expect(read == Table(columns: ["Stadt"], rows: [["Köln"]]), name)
        case ("Read JSON", "at", "ergebnis.rechnungen"):
            let url = try file("b.json", #"{"ergebnis":{"rechnungen":[{"Nummer":17}]}}"#)
            let read = try table(try TableTool.readJSON(settings: try used(task, key, example), from: url))
            #expect(read == Table(columns: ["Nummer"], rows: [["17"]]), name)

        case ("Query Table", "filter", "betrag>=100"):
            #expect(try query(try used(task, key, example)).rows.map { $0[1] } == ["100", "250"], name)
        case ("Query Table", "filter", "stadt = Köln"):
            #expect(try query(try used(task, key, example)).rows.map { $0[1] } == ["100", "40"], name)
        case ("Query Table", "group", "stadt"):
            #expect(try query(try used(task, key, example))
                    == Table(columns: ["stadt", "betrag", "anzahl"], rows: [["Köln", "140", "5"], ["Bonn", "250", "1"]]),
                    name)
        case ("Query Table", "group", "kunde"):
            #expect(try query(try used(task, key, example))
                    == Table(columns: ["kunde", "betrag", "anzahl"], rows: [["Weber", "350", "4"], ["Roux", "40", "2"]]),
                    name)
        case ("Query Table", "columns", "name,betrag"):
            #expect(try query(try used(task, key, example))
                    == Table(columns: ["name", "betrag"], rows: [["Zeta", "100"], ["Alpha", "250"], ["Mitte", "40"]]),
                    name)
        case ("Query Table", "columns", "kunde, stadt"):
            #expect(try query(try used(task, key, example)).columns == ["kunde", "stadt"], name)
        case ("Query Table", "sort", "betrag"):
            #expect(try query(try used(task, key, example)).rows.map { $0[1] } == ["40", "100", "250"], name)
        case ("Query Table", "sort", "anzahl"):
            #expect(try query(try used(task, key, example)).rows.map { $0[3] } == ["1", "2", "3"], name)
        case ("Query Table", "direction", _):
            let sorted = try query(try used(task, key, example, with: "sort=betrag")).rows.map { $0[1] }
            #expect(sorted == (example == "desc" ? ["250", "100", "40"] : ["40", "100", "250"]), name)

        case ("Table to Text", "format", _):
            let item = try tableItem(["Stadt", "Betrag"], [["Köln", 3]])
            #expect(try text(of: try used(task, key, example), item)
                    == (example == "csv" ? "Stadt,Betrag\r\nKöln,3" : "| Stadt | Betrag |\n| --- | --- |\n| Köln | 3 |"),
                    name)

        case ("Merge Record", "key", _):
            let left = try tableItem([example, "Stadt"], [[7, "Köln"]])
            let right = try tableItem([example, "Betrag"], [[7, 100]])
            let merged = try table(try TableTool.mergeRecord(settings: try used(task, key, example),
                                                             inputs: [Asset(items: [left]), Asset(items: [right])]))
            #expect(merged == Table(columns: [example, "Stadt", "Betrag"], rows: [["7", "Köln", "100"]]), name)

        case ("Make PDF", "page", _):
            let settings = try used(task, key, example)
            #expect(try MakePdfSettings.parse(settings).page == example, name)
            let size = try pageSize(try pdf(settings))
            let expected = example == "a4" ? CGSize(width: 595.2756, height: 841.8898) : CGSize(width: 612, height: 792)
            #expect(abs(size.width - expected.width) < 0.01 && abs(size.height - expected.height) < 0.01, name)
        case ("Make PDF", "title", _):
            let settings = try used(task, key, example)
            #expect(try MakePdfSettings.parse(settings).title == example, name)
            #expect(pdfTitle(try pdf(settings)) == example, name)

        case ("Save File", "to", _):
            let settings = try used(task, key, example)
            #expect(try SaveFileSettings.parseTo(settings) == example, name)
            let workspace = FlowWorkspace(root: try temporaryDirectory())
            let source = try file("quelle.txt", "Inhalt")
            let input = Asset(items: [Item(kind: .file, value: nil, path: source, sourceText: nil)])
            _ = try await SaveFileTool(workspace: workspace, flowID: "f", settings: settings).run(input) { _ in }
            let saved = workspace.directory(for: "f").appendingPathComponent(example)
            #expect(try String(contentsOf: saved, encoding: .utf8) == "Inhalt", name)

        case ("Read Barcode", "type", _):
            let settings = try used(task, key, example)
            #expect(try BarcodeSettings.parseRead(settings) == example, name)
            // No EAN can be made here: a QR code is found by `qr` and filtered out by `ean13`.
            let image = try barcode("Rechnung 17", nil)
            #expect(try scan(image, settings) == (example == "qr" ? "Rechnung 17" : ""), name)
        case ("Make Barcode", "type", _):
            let settings = try used(task, key, example)
            #expect(try BarcodeSettings.parseMake(settings).kind == example, name)
            #expect(try scan(try barcode("RE-17", settings), "type=\(example)") == "RE-17", name)
        case ("Make Barcode", "scale", _):
            let settings = try used(task, key, example)
            let scale = try #require(Int(example))
            #expect(try BarcodeSettings.parseMake(settings).scale == scale, name)
            let one = try width(try barcode("RE-17", "scale=1"))
            #expect(try width(try barcode("RE-17", settings)) == one * scale, name)

        case ("Redact", "only", _):
            let settings = try used(task, key, example)
            let names = example.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            #expect(try RedactRowSettings.parse(settings)?.map(\.rawValue) == names, name)
            #expect(try redactManifest().resolveEngineSettings(settings, rowLabel: "Row 1")["only"] == example, name)

        case ("Align", "lang", _):
            #expect(try AlignRowRequest.languageCode(settings: try used(task, key, example)) == example, name)

        default:
            Issue.record("no reader check for \(name)")
        }
    }

    // MARK: - 2: the defaults that were literals (SH-Q10)

    @Test func theExtractedDefaultsKeepTheirValuesAndTypes() {
        let chunkSize: Int = SplitTool.defaultChunkSize
        let overlap: Int = SplitTool.defaultOverlap
        let delimiter: Character = TableTool.defaultCSVDelimiter
        let strings: [String] = [
            SplitTool.defaultBy, DedupeTool.defaultBy, DedupeTool.defaultDirection, SortTool.defaultBy,
            SortTool.defaultDirection, JoinTextTool.defaultSeparator, DiffTool.defaultFormat,
            TableTool.defaultQueryDirection, TableTool.defaultTableToTextFormat, MakePdfSettings.defaultPage,
            BarcodeSettings.defaultReadType, BarcodeSettings.defaultMakeType,
        ]
        #expect(chunkSize == 200)
        #expect(overlap == 0)
        #expect(delimiter == ",")
        #expect(strings == ["tokens", "exact", "first", "alpha", "asc", "\n", "inline", "asc", "markdown", "a4", "any",
                            "qr"])
    }

    /// The whole line, so the constant is on the fallback path and the literal is gone.
    @Test(arguments: [
        ("TextTools", 53, "let by = s.value(for: \"by\", default: Self.defaultBy) ?? Self.defaultBy"),
        ("TextTools", 73, "chunkSize = Self.defaultChunkSize"),
        ("TextTools", 83, "overlap = Self.defaultOverlap"),
        ("TextTools", 238, "let by = s.value(for: \"by\", default: Self.defaultBy) ?? Self.defaultBy"),
        ("TextTools", 239,
         "let direction = s.value(for: \"direction\", default: Self.defaultDirection) ?? Self.defaultDirection"),
        ("TextTools", 316, "let by = s.value(for: \"by\", default: Self.defaultBy) ?? Self.defaultBy"),
        ("TextTools", 317,
         "let direction = s.value(for: \"direction\", default: Self.defaultDirection) ?? Self.defaultDirection"),
        ("TextTools", 424, "sep = Self.defaultSeparator"),
        ("TextTools", 544,
         "let fmt = FlowSettings(settings).value(for: \"format\", default: Self.defaultFormat) ?? Self.defaultFormat"),
        ("TableTools", 156,
         "let delimiter: Character = s.value(for: \"delimiter\").flatMap { $0.first } ?? Self.defaultCSVDelimiter"),
        ("TableTools", 301,
         "let reverse = s.value(for: \"direction\", default: Self.defaultQueryDirection) == \"desc\""),
        ("TableTools", 447,
         "let fmt = FlowSettings(settings).value(for: \"format\", default: Self.defaultTableToTextFormat)"),
        ("MakePDFTool", 39, "let page = s.value(for: \"page\") ?? Self.defaultPage"),
        ("BarcodeTools", 46, "let kind = (given ?? Self.defaultReadType).lowercased()"),
        ("BarcodeTools", 64, "let kind = (given ?? Self.defaultMakeType).lowercased()"),
    ])
    func eachExtractedDefaultIsReadFromItsConstant(file: String, line: Int, text: String) throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI/FlowKit/Tools/\(file).swift")
        let lines = try String(contentsOf: url, encoding: .utf8).components(separatedBy: "\n")
        let found = try #require(lines.indices.contains(line - 1) ? lines[line - 1] : nil)
        #expect(found.trimmingCharacters(in: .whitespaces) == text)
    }

    @Test func anAbsentSettingRunsAsTheConstantWrittenOut() async throws {
        let long = words(450)
        #expect(try await split(long, "") == split(long, "by=tokens; chunk_size=200; overlap=0"))
        #expect(try await split(long, "").count == 3)

        let texts = ["Köln", "bonn", "KÖLN", "Köln", "Aachen"]
        #expect(try await dedupe(texts, "") == dedupe(texts, "by=exact; direction=first"))
        #expect(try await dedupe(texts, "") == ["Köln", "bonn", "KÖLN", "Aachen"])
        #expect(try await sort(texts, "") == sort(texts, "by=alpha; direction=asc"))
        #expect(try await sort(texts, "") == ["Aachen", "KÖLN", "Köln", "Köln", "bonn"])
        #expect(try await join(texts, "") == join(texts, "separator=\"\\n\""))
        #expect(try await join(texts, "") == "Köln\nbonn\nKÖLN\nKöln\nAachen")
        #expect(try await diff(["eins"], ["zwei"], "") == diff(["eins"], ["zwei"], "format=inline"))
        #expect(try await diff(["eins"], ["zwei"], "") == "- eins\n+ zwei")
    }

    @Test func anAbsentTableOrDocumentSettingReadsAsTheConstantWrittenOut() throws {
        let url = try file("a.csv", "a,b;c\n1,2;3\n")
        let absent = try table(try TableTool.readCSV(settings: nil, from: url))
        #expect(try absent == table(try TableTool.readCSV(settings: "delimiter=\",\"", from: url)))
        #expect(absent == Table(columns: ["a", "b;c"], rows: [["1", "2;3"]]))
        #expect(try query("sort=betrag") == query("sort=betrag; direction=asc"))
        let item = try invoices()
        #expect(try text(of: nil, item) == text(of: "format=markdown", item))

        #expect(try MakePdfSettings.parse(nil).page == MakePdfSettings.parse("page=a4").page)
        #expect(try MakePdfSettings.parse(nil).page == "a4")
        #expect(try BarcodeSettings.parseRead(nil) == BarcodeSettings.parseRead("type=any"))
        #expect(try BarcodeSettings.parseRead(nil) == "any")
        #expect(try BarcodeSettings.parseMake(nil).kind == BarcodeSettings.parseMake("type=qr").kind)
        #expect(try BarcodeSettings.parseMake(nil).kind == "qr")
    }

    @Test func theRefusalsAreByteForByteTheSame() async throws {
        #expect(throws: MakePdfSettingsError(detail: "has `page=a5` -- the page sizes are `a4` and `letter`; use one of them")) {
            try MakePdfSettings.parse("page=a5")
        }
        #expect(throws: MakeBarcodeSettingsError(detail: "has `type=ean13` -- EAN and UPC can be read but not made in v1; use `qr` or `code128`")) {
            try BarcodeSettings.parseMake("type=ean13")
        }
        #expect(throws: MakeBarcodeSettingsError(detail: "has `type=Aztec` -- the types are qr and code128; use one of them")) {
            try BarcodeSettings.parseMake("type=Aztec")
        }
        #expect(throws: MakeBarcodeSettingsError(detail: "has `type=` -- the types are qr and code128; use one of them")) {
            try BarcodeSettings.parseMake("type=\"\"")
        }
        #expect(throws: ReadBarcodeSettingsError(detail: "has `type=Foo` -- the types are any, qr, code128, ean13, ean8, upca, pdf417, datamatrix, aztec; use one of them")) {
            try BarcodeSettings.parseRead("type=Foo")
        }
        for (settings, key, detail) in [("chunk_size=0", "chunk_size", "expected a positive number"),
                                        ("overlap=-1", "overlap", "expected a non-negative number")] {
            let error = await #expect(throws: FlowError.self) { try await split("eins zwei", settings) }
            #expect(error == .invalidSettings(row: "Split", setting: key, detail: detail))
        }
    }

    // MARK: - 3: what the help claims — Replace

    @Test func findIsLiteralAndCaseSensitive() async throws {
        #expect(try await replace("a.b aXb A.B", "find=a.b; with=x") == "x aXb A.B")
        #expect(try await replace("(1*2) 12", "find=\"(1*2)\"; with=x") == "x 12")
    }

    @Test func replaceNeedsExactlyOneOfFindAndPatternAndWithBesideFind() throws {
        for bad in ["with=x", "find=a; pattern=b; with=x", "find=a", "pattern=\\d"] {
            #expect(throws: ReplaceSettingsError.self, "\(bad)") { try ReplaceSettings.parse(bad) }
            #expect(try codes([row("Template", settings: "\"x\""), row("Replace", settings: bad)]) == ["E718"], "\(bad)")
        }
        for good in ["find=a; with=b", "pattern=a; with=b", "pattern=urls"] {
            #expect(throws: Never.self, "\(good)") { try ReplaceSettings.parse(good) }
        }
    }

    @Test func findAndWithKeepTypedQuotesAndNoBreakSpaces() async throws {
        let sample = "„Herr\u{00A0}Müller“"
        let find = try typed("Replace", "find", sample, on: "with=x")
        #expect(FlowSettings(find).value(for: "find") == sample)
        let with = try typed("Replace", "with", sample, on: "pattern=emails; with=x")
        #expect(FlowSettings(with).value(for: "with") == sample)
    }

    /// The code as it is today: the field's escaping and `FlowSettings.unquote` aren't inverses for these two.
    @Test(arguments: [("Replace", "find"), ("Replace", "with"), ("Filter", "contains")])
    func aTypedEscapeBecomesABackslashAndTheRealCharacter(task: String, key: String) throws {
        for (shown, read) in [("a\\nb", "a\\\nb"), ("C:\\temp", "C:\\\temp")] {
            let settings = try typed(task, key, shown, on: key == "with" ? "find=z; with=x" : nil)
            #expect(FlowSettings(settings).value(for: key) == read, "\(shown)")
        }
        #expect(FlowSettings(try typed(task, key, "\\d+", on: key == "with" ? "find=z; with=x" : nil)).value(for: key)
                == "\\d+")
        #expect(try help(task, key).knownIssues.contains { $0.contains("followed by a real line break or tab") })
    }

    /// The separator field shows escapes, and still can't produce a backslash followed by `n` or `t`.
    @Test func theSeparatorFieldCannotEnterABackslashBeforeNOrT() throws {
        for (shown, read) in [("\\\\n", "\\\n"), ("\\\\t", "\\\t")] {
            let target = row("Join Text", settings: "separator=x")
            let model = try editor([target])
            model.editSettingField("separator", text: FlowRowInspectorView.unescapedFromDisplay(shown), for: target.id)
            #expect(FlowSettings(model.row(withID: target.id)?.settings).value(for: "separator") == read, "\(shown)")
        }
        #expect(FlowRowInspectorView.unescapedFromDisplay("\\\\") == "\\")
        #expect(FlowRowInspectorView.unescapedFromDisplay("\\\\d") == "\\d")
        #expect(try help("Join Text", "separator").knownIssues.contains { $0.contains("can't be entered here") })
    }

    @Test func patternIsCaseSensitiveUnlessItAsksAndTheNamesTakeAnyCase() async throws {
        #expect(try await replace("Entwurf entwurf", "pattern=entwurf; with=x") == "Entwurf x")
        #expect(try await replace("Entwurf entwurf", "pattern=(?i)entwurf; with=x") == "x x")
        let text = "anna@example.de 2026-11-30 https://example.com"
        #expect(try await replace(text, "pattern=EMAILS") == "<EMAIL> 2026-11-30 https://example.com")
        #expect(try await replace(text, "pattern=Dates") == "anna@example.de <DATE> https://example.com")
        #expect(try await replace(text, "pattern=urls") == "anna@example.de 2026-11-30 <URL>")
        #expect(ReplaceSettings.namedDefaults == ["emails": "<EMAIL>", "dates": "<DATE>", "urls": "<URL>"])
        #expect(try await replace(text, "pattern=urls; with=Link") == "anna@example.de 2026-11-30 Link")
    }

    @Test func anInvalidPatternIsRefusedBeforeTheRun() throws {
        #expect(try codes([row("Template", settings: "\"x\""), row("Replace", settings: "pattern=\"(\"; with=x")])
                == ["E718"])
    }

    @Test func theNamedPatternsMissWhatTheHelpSays() async throws {
        #expect(try await extract("jürgen@example.de max@müller.de", "emails") == ["rgen@example.de"])
        #expect(try await replace("jürgen@example.de", "pattern=emails") == "jü<EMAIL>")
        #expect(try await extract("2026-11-30, 30/11/2026, 30.11.2026", "dates") == ["2026-11-30", "30/11/2026"])
        #expect(try await extract("HTTPS://EXAMPLE.COM https://example.com/a. http://b.de, c", "urls")
                == ["https://example.com/a.", "http://b.de,"])
    }

    @Test func withIsLiteralAndEmptyDeletesWhileRemovingTakesTheSettingOff() async throws {
        let settings = FlowSettingsEditor.replaceKeepingEmpty(key: "with", value: "$1 \\ $0", in: "pattern=(\\d+)")
        #expect(try await replace("Nr 7", settings) == "Nr $1 \\ $0")
        #expect(try await replace("a-b-c", "find=-; with=\"\"") == "abc")

        let target = row("Replace", settings: "find=x; with=y")
        let model = try editor([target])
        model.selectedRowID = target.id
        model.typeSettingField("with", text: "", for: target.id)
        #expect(model.row(withID: target.id)?.settings == "find=x; with=\"\"")
        model.removeSettingField("with", for: target.id)
        #expect(FlowSettings(model.row(withID: target.id)?.settings).orderedKeys == ["find"])
    }

    // MARK: - 3: Split

    @Test func tokensAreWordsJoinedWithSingleSpaces() async throws {
        #expect(try await split("Guten\n\nMorgen,   liebe\tAlle", "") == ["Guten Morgen, liebe Alle"])
        #expect(try await split("a b c", "by=tokens; chunk_size=2") == ["a b", "c"])
    }

    @Test(arguments: ["tokens", "lines", "sentences", "headings"])
    func anEmptyInputGivesOneEmptyPiece(by: String) async throws {
        #expect(try await split("", "by=\(by)") == [""])
    }

    @Test(arguments: ["Lines", "words", "heading"])
    func anotherByActsAsTokens(by: String) async throws {
        let text = "# Eins\nzwei drei. Vier"
        #expect(try await split(text, "by=\(by); chunk_size=3") == split(text, "by=tokens; chunk_size=3"))
    }

    @Test func sentencesAreCutAfterAbbreviationsToo() async throws {
        #expect(try await split("Dr. Weber kommt, z. B. heute! Gut", "by=sentences")
                == ["Dr.", "Weber kommt, z.", "B.", "heute!", "Gut"])
    }

    @Test func aWordWithoutAKeyIsReadAsTheChunkSize() async throws {
        let error = await #expect(throws: FlowError.self) { try await split("a b", "lines") }
        #expect(error == .invalidSettings(row: "Split", setting: "chunk_size", detail: "expected a positive number"))
        #expect(try await split("a b c", "2") == ["a b", "c"])
        #expect(try await split("a b c", "1; chunk_size=3") == ["a b c"])
    }

    @Test(arguments: ["lines", "sentences", "headings"])
    func theSizesAreNotReadWhenTheTextIsNotCutIntoWords(by: String) async throws {
        #expect(try await split("a b", "by=\(by); chunk_size=abc; overlap=-4") == ["a b"])
    }

    @Test(arguments: ["chunk_size=0", "chunk_size=2.5", "chunk_size=abc", "overlap=-1", "overlap=abc"])
    func aSizeThatIsNotAWholeNumberInRangeIsRefused(settings: String) async {
        await #expect(throws: FlowError.self) { try await split("a b", settings) }
    }

    @Test func aPieceAlwaysStartsAtLeastOneWordOn() async throws {
        #expect(try await split("a b c d", "chunk_size=3; overlap=1") == ["a b c", "c d"])
        #expect(try await split("a b c d", "chunk_size=2; overlap=2") == ["a b", "b c", "c d"])
        #expect(try await split("a b c d", "chunk_size=2; overlap=9") == ["a b", "b c", "c d"])
    }

    // MARK: - 3: Filter

    @Test func containsAndRegexMustBothMatch() async throws {
        let texts = ["Rechnung 12", "Rechnung zwölf", "Mahnung 12"]
        #expect(try await filter(texts, "contains=Rechnung; regex=\\d+") == ["Rechnung 12"])
        #expect(try await filter(texts, "regex=rechnung") == [])
        #expect(try await filter(texts, "regex=(?i)rechnung") == ["Rechnung 12", "Rechnung zwölf"])
        #expect(try await filter(texts, "") == texts)
    }

    @Test func anInvalidFilterExpressionIsRefusedWhenTheRowRuns() async throws {
        #expect(try codes([row("Template", settings: "\"x\""), row("Filter", settings: "regex=\"(\"")]) == [])
        let error = await #expect(throws: FlowError.self) { try await filter(["a"], "regex=\"(\"") }
        #expect(error == .invalidSettings(row: "Filter", setting: "regex",
                                          detail: "'(' isn't a valid regular expression"))
    }

    @Test func aLengthRuleFiltersByCodePointsAndAMistypedOneIsIgnored() async throws {
        let texts = ["ab", "abcd", "e\u{0301}te\u{0301}"]    // the last is three characters, five code points
        #expect(try await filter(texts, "length>4") == ["e\u{0301}te\u{0301}"])
        #expect(try await filter(texts, "length >= 4") == ["abcd", "e\u{0301}te\u{0301}"])
        #expect(try await filter(texts, "length<=2") == ["ab"])
        #expect(try await filter(texts, "length=4") == ["abcd"])
        #expect(try await filter(texts, "length=>4") == texts)
    }

    @Test func lengthAndANumberInsideAValueAlsoFiltersByLength() async throws {
        #expect(try await filter(["length5", "ist length5"], "contains=length5") == [])
        #expect(try await filter(["length5", "ab"], "contains=ab") == ["ab"])
        #expect(try await filter(["Wavelength 5"], "regex=\"length 5\"") == [])
        #expect(try await filter(["Wavelength 5"], "regex=\"length [5]\"") == ["Wavelength 5"])
    }

    // MARK: - 3: Dedupe and Sort

    @Test func exactComparesAsTheyAreAndNormalizedIgnoresCaseAndSpaces() async throws {
        let texts = ["Große  Straße", "grosse\nstrasse", "Große  Straße"]
        #expect(try await dedupe(texts, "by=exact") == ["Große  Straße", "grosse\nstrasse"])
        #expect(try await dedupe(texts, "by=normalized") == ["Große  Straße"])
        #expect(try await dedupe(texts, "by=normalized; direction=last") == ["Große  Straße"])
        #expect(try await dedupe(["A", "a ", "b"], "by=normalized; direction=last") == ["a ", "b"])
    }

    @Test func anotherDedupeValueActsAsTheDefault() async throws {
        let texts = ["A", "b", "a", "b", "A"]
        #expect(try await dedupe(texts, "by=Normalized") == dedupe(texts, ""))
        #expect(try await dedupe(texts, "direction=LAST") == dedupe(texts, ""))
        #expect(try await dedupe(texts, "") == ["A", "b", "a"])
        #expect(try await dedupe(texts, "direction=last") == ["a", "b", "A"])
    }

    @Test func alphaIsCharacterCodeOrder() async throws {
        #expect(try await sort(["Äpfel", "apfel", "Zebra", "Apfel"], "") == ["Apfel", "Zebra", "apfel", "Äpfel"])
        #expect(try await sort(["9", "Apfel", "10"], "") == ["10", "9", "Apfel"])
        // A decomposed `Ä` sorts where the composed one does.
        #expect(try await sort(["A\u{0308}pfel", "apfel"], "") == ["apfel", "A\u{0308}pfel"])
    }

    @Test func lengthCountsCodePointsAndDescTurnsTheOrderAround() async throws {
        #expect(try await sort(["e\u{0301}e\u{0301}", "abc"], "by=length") == ["abc", "e\u{0301}e\u{0301}"])
        #expect(try await sort(["a", "abc", "ab"], "by=length; direction=desc") == ["abc", "ab", "a"])
        #expect(try await sort(["a", "c", "b"], "direction=desc") == ["c", "b", "a"])
    }

    @Test func anotherSortValueActsAsTheDefault() async throws {
        let texts = ["ccc", "a", "bb"]
        #expect(try await sort(texts, "by=Length") == ["a", "bb", "ccc"])
        #expect(try await sort(["bb", "a", "ccc"], "by=size; direction=DESC") == ["a", "bb", "ccc"])
    }

    // MARK: - 3: Extract

    @Test func regexGivesEachMatchOrItsFirstGroup() async throws {
        #expect(try await extract("a1 b2", "regex=[a-z]\\d") == ["a1", "b2"])
        #expect(try await extract("a1 b2", "regex=([a-z])(\\d)") == ["a", "b"])
        #expect(try await extract("Rechnung", "regex=rechnung") == [])
        #expect(try await extract("Rechnung", "regex=(?i)rechnung") == ["Rechnung"])
    }

    @Test func withoutRegexAValueWithoutAKeyIsAPresetOrThePattern() async throws {
        let text = "anna@example.de am 2026-11-30: emails"
        #expect(try await extract(text, "Emails") == ["anna@example.de"])
        #expect(try await extract(text, "DATES") == ["2026-11-30"])
        #expect(try await extract(text, "\"\\d{4}\"") == ["2026"])
        #expect(try await extract(text, "regex=emails") == ["emails"])
        #expect(try await extract(text, "emails; regex=am") == ["am", "am"])
        #expect(try await extract(text, "") == [])
    }

    @Test func anInvalidExtractExpressionFailsTheRow() async {
        await #expect(throws: (any Error).self) { try await extract("a", "regex=\"(\"") }
    }

    // MARK: - 3: Join Text and Diff

    @Test func theSeparatorGoesBetweenEveryItemAndEmptyJoinsWithNothing() async throws {
        let inputs = [asset(["a", "b"]), asset(["c"])]
        let joined = try await JoinTextTool(settings: "separator=+").run(Asset(items: inputs.flatMap(\.items))) { _ in }
        #expect(values(joined) == ["a+b+c"])
        #expect(try await join(["a", "b"], "separator=\"\"") == "ab")
        #expect(try await join(["a", "b"], "\" und \"") == "a und b")
        #expect(try await join(["a", "b"], "separator=") == "aseparator=b")
    }

    @Test func theSeparatorFieldShowsEscapesAndWritesTheCharacters() async throws {
        #expect(FlowRowInspectorView.escapedForDisplay("\n\t\\") == "\\n\\t\\\\")
        #expect(FlowRowInspectorView.unescapedFromDisplay("\\n\\t\\\\") == "\n\t\\")
        let target = row("Join Text", settings: "separator=x")
        let model = try editor([target])
        model.selectedRowID = target.id
        model.editSettingField("separator", text: FlowRowInspectorView.unescapedFromDisplay("\\t"), for: target.id)
        #expect(try await join(["a", "b"], try #require(model.row(withID: target.id)?.settings)) == "a\tb")
        model.editSettingField("separator", text: "", for: target.id)
        #expect(model.row(withID: target.id)?.settings == "separator=\"\"")
        model.removeSettingField("separator", for: target.id)
        #expect(FlowSettings(model.row(withID: target.id)?.settings).value(for: "separator") == nil)
    }

    @Test func diffComparesTheFirstTextOfEachInput() async throws {
        #expect(try await diff(["a", "ignored"], ["b", "ignored"], "") == "- a\n+ b")
        #expect(try await diff(["a"], nil, "") == "- a")
    }

    @Test func inlineMarksLinesAndPointsAtCharactersAndUnifiedKeepsOnlyTheChanges() async throws {
        let inline = try await diff(["gleich\nRechnung 17"], ["gleich\nRechnung 18"], "")
        #expect(inline.hasPrefix("  gleich\n- Rechnung 17\n? "), "\(inline)")
        #expect(inline.contains("\n+ Rechnung 18"), "\(inline)")
        #expect(try await diff(["a\nb"], ["a\nb"], "") == "  a\n  b")
        #expect(try await diff(["a\nb"], ["a\nb"], "format=unified") == "")
        let old = (1...12).map(String.init).joined(separator: "\n")
        let unified = try await diff([old], [old + "\n13"], "format=unified")
        #expect(unified.hasSuffix("@@ -10,3 +10,4 @@\n 10\n 11\n 12\n+13"), "\(unified)")
        #expect(try await diff(["a"], ["b"], "format=Unified") == "- a\n+ b")
    }

    // MARK: - 3: Read CSV and Read JSON

    @Test func readCSVUsesOnlyTheFirstCharacterAndKeepsTheHeaderAsText() throws {
        let url = try file("a.csv", "2026;Betrag\n007;$1,000\n")
        let read = try table(try TableTool.readCSV(settings: "delimiter=\";|\"", from: url))
        #expect(read == Table(columns: ["2026", "Betrag"], rows: [["7", "1000"]]))
    }

    @Test func aDecimalCommaStaysText() throws {
        #expect(TableTool.coerce("2,50") as? String == "2,50")
        #expect(TableTool.coerce("2.50") as? Double == 2.5)
    }

    @Test func aFileWithWindowsLineEndingsGivesNoDataRows() throws {
        let url = try file("excel.csv", "Stadt;Betrag\r\nKöln;3\r\nBonn;4\r\n")
        let read = try table(try TableTool.readCSV(settings: "delimiter=;", from: try file("lf.csv", "a;b\n1;2\n")))
        #expect(read.rows.count == 1)
        let broken = try table(try TableTool.readCSV(settings: "delimiter=\";\"", from: url))
        #expect(broken.rows.isEmpty, "\(broken)")
        #expect(broken.columns.first == "Stadt")
    }

    @Test func anUnquotedSemicolonWrittenByHandReadsAsNoDelimiter() throws {
        #expect(FlowSettings("delimiter=;").value(for: "delimiter") == nil)
        let url = try file("a.csv", "a,b;c\n")
        #expect(try table(try TableTool.readCSV(settings: "delimiter=;", from: url)).columns == ["a", "b;c"])
        #expect(try typed("Read CSV", "delimiter", ";") == "delimiter=\";\"")
    }

    @Test func theFieldCannotHoldATabButRawSettingsCan() throws {
        #expect(try typed("Read CSV", "delimiter", "\t") == nil)
        #expect(FlowSettings(try typed("Read CSV", "delimiter", "\t", on: "delimiter=x")).value(for: "delimiter") == nil)
        #expect(FlowSettings(try typed("Read CSV", "delimiter", "\\t")).value(for: "delimiter")?.first == "\\")
        let target = row("Read CSV")
        let model = try editor([target])
        #expect(model.setRowText("delimiter=\"\\t\"", for: target.id) == nil)
        let settings = model.row(withID: target.id)?.settings
        let url = try file("a.tsv", "Stadt\tBetrag\nKöln\t3\n")
        #expect(try table(try TableTool.readCSV(settings: settings, from: url)).columns == ["Stadt", "Betrag"])
    }

    @Test func atFollowsNamesAndListIndexesToAListOfObjects() throws {
        let url = try file("a.json", #"{"results":[{"rows":[{"a":1}]},{"rows":[{"b":2}]}],"x.y":[{"c":3}],"zahl":5}"#)
        let second = try table(try TableTool.readJSON(settings: "at=results.1.rows", from: url))
        #expect(second == Table(columns: ["b"], rows: [["2"]]))
        for bad in ["at=results.2.rows", "at=zahl", "at=fehlt", "at=x.y"] {
            #expect(throws: FlowError.self, "\(bad)") { try TableTool.readJSON(settings: bad, from: url) }
        }
        #expect(throws: FlowError.self) { try TableTool.readJSON(settings: nil, from: url) }
        let list = try file("b.json", #"[{"a":1},{"a":2}]"#)
        #expect(try table(try TableTool.readJSON(settings: nil, from: list)).rows == [["1"], ["2"]])
    }

    // MARK: - 3: Query Table

    @Test(arguments: [("betrag=100", ["100"]), ("betrag!=100", ["250", "40"]), ("betrag>100", ["250"]),
                      ("betrag>=100", ["100", "250"]), ("betrag<100", ["40"]), ("betrag<=100", ["100", "40"]),
                      ("betrag=100.0", ["100"])])
    func numbersAreComparedAsNumbers(condition: String, amounts: [String]) throws {
        #expect(try query("filter=\(condition)").rows.map { $0[1] } == amounts)
    }

    @Test func textTakesOnlyEqualsAndUnequalAndAMissingValueMeetsNothing() throws {
        let item = try tableItem(["name"], [["Weber"], ["weber"], [nil]])
        #expect(try query("filter=name=Weber", item).rows == [["Weber"]])
        #expect(try query("filter=name!=Weber", item).rows == [["weber"]])
        for condition in ["name>A", "name>=A", "name<z", "name<=z"] {
            #expect(try query("filter=\(condition)", item).rows == [], "\(condition)")
        }
    }

    @Test func theFilterRunsFirstAndAnUnknownColumnIsRefused() throws {
        #expect(try query("filter=betrag>50; group=stadt; columns=betrag")
                == Table(columns: ["stadt", "betrag"], rows: [["Köln", "100"], ["Bonn", "250"]]))
        #expect(throws: FlowError.self) { try query("filter=fehlt=1") }
    }

    @Test func aColumnNameWithASpaceOrHyphenCannotBeUsed() throws {
        for (column, found) in [("Gesamt Betrag", "Betrag"), ("Preis-EUR", "EUR")] {
            let item = try tableItem([column], [[9]])
            let error = #expect(throws: FlowError.self) { try query("filter=\"\(column)>5\"", item) }
            #expect(error == .stageFailure(row: "Query Table", message: "unknown column '\(found)' in filter"))
        }
    }

    @Test func thereIsOnlyOneCondition() throws {
        #expect(try query("filter=\"betrag>1 and betrag<500\"").rows == [])
    }

    @Test func groupSumsTheColumnsThatAreAllNumbersInFirstSeenOrder() throws {
        let item = try tableItem(["ort", "a", "b"], [["Z", 1, 2], ["A", 3, "x"], ["Z", 5, 4]])
        #expect(try query("group=ort", item) == Table(columns: ["ort", "a"], rows: [["Z", "6"], ["A", "3"]]))
        #expect(try query("group=stadt; columns=anzahl")
                == Table(columns: ["stadt", "anzahl"], rows: [["Köln", "5"], ["Bonn", "1"]]))
        #expect(throws: FlowError.self) { try query("group=fehlt") }
    }

    /// SH-F1, as the code does it today.
    @Test func countsLoseTheValueTheyBelongTo() throws {
        let result = try query("group=stadt; columns=kunde")
        #expect(result == Table(columns: ["stadt", "count"], rows: [["2"], ["1"]]))
    }

    @Test func sortAndDirectionAreNotReadWithGroup() throws {
        #expect(try query("group=stadt; sort=fehlt; direction=desc") == query("group=stadt"))
    }

    @Test func columnsAreTakenAfterSortingWithSpacesIgnoredAndUnknownOnesRefused() throws {
        #expect(try query("sort=betrag; columns=\" name , stadt \"")
                == Table(columns: ["name", "stadt"], rows: [["Mitte", "Köln"], ["Zeta", "Köln"], ["Alpha", "Bonn"]]))
        #expect(throws: FlowError.self) { try query("columns=fehlt") }
        #expect(throws: FlowError.self) { try query("sort=fehlt") }
    }

    @Test func aCellThatIsNotANumberCountsAsTheLargest() throws {
        let item = try tableItem(["n"], [["offen"], [2], [1]])
        #expect(try query("sort=n", item).rows == [["1"], ["2"], ["offen"]])
        #expect(try query("sort=n; direction=desc", item).rows == [["offen"], ["2"], ["1"]])
        #expect(try query("sort=n; direction=DESC", item).rows == [["1"], ["2"], ["offen"]])
        #expect(try query("direction=desc", item).rows == [["offen"], ["2"], ["1"]])
    }

    /// SH-F5, as the code does it today.
    @Test func textAndDatesAreNotSorted() throws {
        let item = try tableItem(["datum"], [["2026-11-30"], ["2026-01-02"], ["2026-05-06"]])
        let asRead = [["2026-11-30"], ["2026-01-02"], ["2026-05-06"]]
        #expect(try query("sort=datum", item).rows == asRead)
        #expect(try query("sort=datum; direction=desc", item).rows == asRead)
    }

    // MARK: - 3: Table to Text and Merge Record

    @Test func csvQuotesNothingAndMarkdownEscapesNothing() throws {
        let item = try tableItem(["a", "b"], [["1,5", "x|y"]])
        #expect(try text(of: "format=csv", item) == "a,b\r\n1,5,x|y")
        #expect(try text(of: nil, item) == "| a | b |\n| --- | --- |\n| 1,5 | x|y |")
        #expect(try text(of: "format=CSV", item) == text(of: nil, item))
    }

    @Test func mergeTakesTheSecondTablesValuesItsLastRowAndItsUnmatchedRows() throws {
        let left = try tableItem(["id", "ort", "alt"], [[1, "Köln", "a"], [2, "Bonn", "b"]])
        let right = try tableItem(["id", "ort", "neu"], [[1, "Ulm", "x"], [3, "Trier", "y"], [1, nil, "z"]])
        let merged = try table(try TableTool.mergeRecord(
            settings: "key=id", inputs: [Asset(items: [left]), Asset(items: [right])]))
        #expect(merged == Table(columns: ["id", "ort", "alt", "neu"],
                                rows: [["1", "", "a", "z"], ["2", "Bonn", "b", ""], ["3", "Trier", "", "y"]]))
    }

    @Test func aNumberDoesNotMatchTheSameDigitsAsText() throws {
        let left = try tableItem(["id", "a"], [[1, "x"]])
        let right = try tableItem(["id", "b"], [["1", "y"]])
        let merged = try table(try TableTool.mergeRecord(
            settings: "key=id", inputs: [Asset(items: [left]), Asset(items: [right])]))
        #expect(merged.rows == [["1", "x", ""], ["1", "", "y"]])
    }

    @Test func mergeRefusesWithoutAKeyThatBothTablesHave() throws {
        let left = Asset(items: [try tableItem(["id", "a"], [[1, 2]])])
        let right = Asset(items: [try tableItem(["Id", "b"], [[1, 3]])])
        for settings in [nil, "key=id", "key=a"] as [String?] {
            #expect(throws: FlowError.self, "\(settings ?? "nil")") {
                try TableTool.mergeRecord(settings: settings, inputs: [left, right])
            }
        }
    }

    // MARK: - 3: Make PDF and Save File

    @Test func pageTakesAnyCaseAndTitleIsOnlyInTheFilesInformation() throws {
        #expect(try MakePdfSettings.parse("page=A4").page == "a4")
        #expect(try MakePdfSettings.parse("page=LeTTer").page == "letter")
        #expect(pdfTitle(try pdf(nil)) == nil)
        // A title the built-in font could not draw is accepted: it is never drawn.
        #expect(pdfTitle(try pdf("title=\"Отчёт\"")) == "Отчёт")
    }

    @Test func saveFileMakesFoldersAndMovesWhatWasThereIntoTrash() async throws {
        let workspace = FlowWorkspace(root: try temporaryDirectory())
        func save(_ contents: String, to path: String) async throws {
            let source = try file("quelle.txt", contents)
            let input = Asset(items: [Item(kind: .file, value: nil, path: source, sourceText: nil)])
            _ = try await SaveFileTool(workspace: workspace, flowID: "f", settings: "to=\(path)").run(input) { _ in }
        }
        let folder = workspace.directory(for: "f").appendingPathComponent("a/b")
        try await save("alt", to: "a/b/c.txt")
        try await save("neu", to: "a/b/c.txt")
        #expect(try String(contentsOf: folder.appendingPathComponent("c.txt"), encoding: .utf8) == "neu")
        let trash = folder.appendingPathComponent(".trash")
        let moved = try FileManager.default.contentsOfDirectory(atPath: trash.path)
        #expect(moved.count == 1 && moved[0].hasPrefix("c."), "\(moved)")

        // An existing folder is moved away whole, and the file takes its name.
        try await save("statt Ordner", to: "a/b")
        #expect(try String(contentsOf: folder, encoding: .utf8) == "statt Ordner")
        let parent = folder.deletingLastPathComponent().appendingPathComponent(".trash")
        let gone = try #require(try FileManager.default.contentsOfDirectory(atPath: parent.path).first)
        #expect(FileManager.default.fileExists(atPath: parent.appendingPathComponent(gone)
            .appendingPathComponent("c.txt").path))
    }

    @Test(arguments: ["/tmp/x.pdf", "~/x.pdf", "../x.pdf", "a/../x.pdf"])
    func aPathOutsideTheFlowIsRefusedByTheCheck(path: String) throws {
        #expect(throws: SaveFileSettingsError.self) { try SaveFileSettings.parseTo("to=\(path)") }
    }

    /// AS-F6, as the code does it today.
    @Test(arguments: [nil, "to=out.pdf"] as [String?])
    func theFileNameBoxWritesAValueSaveFileRefuses(start: String?) throws {
        let target = row("Save File", settings: start)
        let model = try editor([target])
        model.selectedRowID = target.id
        model.setPath("neu.pdf", for: target.id)
        let settings = try #require(model.row(withID: target.id)?.settings)
        #expect(FlowSettings(settings).value(for: "to") == (start == nil ? nil : "out.pdf"))
        #expect(FlowSettings(settings).firstBare() == "neu.pdf")
        #expect(throws: SaveFileSettingsError.self) { try SaveFileSettings.parseTo(settings) }
    }

    // MARK: - 3: the barcode rows

    @Test func readBarcodeGivesAnEmptyTextWhenNothingIsFound() throws {
        let image = try barcode("Brot", "type=qr")
        #expect(try scan(image, "type=code128") == "")
        #expect(try scan(image, "type=QR") == "Brot")
        #expect(try scan(image, nil) == "Brot")
    }

    @Test func codesAreReadTopToBottomThenLeftToRight() {
        func code(_ top: CGFloat, _ left: CGFloat, _ text: String) -> ReadBarcodeTool.Code {
            ReadBarcodeTool.Code(top: top, left: left, height: 100, text: text)
        }
        #expect(ReadBarcodeTool.order([code(300, 0, "unten"), code(5, 200, "rechts"), code(10, 0, "links")])
                == ["links", "rechts", "unten"])
    }

    @Test func anEAN13StartingWithZeroCountsAsUPCA() {
        let zero = ReadBarcodeTool.normalise(symbology: .ean13, payload: "0123456789012")
        #expect(zero.type == "upca" && zero.text == "123456789012")
        let other = ReadBarcodeTool.normalise(symbology: .ean13, payload: "4006381333931")
        #expect(other.type == "ean13" && other.text == "4006381333931")
    }

    @Test(arguments: ["Müller", "Straße", "a\nb", "a\tb"])
    func code128TakesOnlyPrintableASCII(text: String) throws {
        #expect(throws: FlowError.self) { try barcode(text, "type=code128") }
        #expect(try scan(try barcode(text, "type=qr"), "type=qr") == text)
    }

    @Test(arguments: [("code128", 200), ("qr", 3000)])
    func aTextTooLongForOneCodeIsRefused(kind: String, length: Int) {
        #expect(throws: FlowError.self) { try barcode(String(repeating: "a", count: length), "type=\(kind)") }
    }

    @Test(arguments: ["ean13", "ean8", "upca", "UPCE"])
    func eanAndUpcCannotBeMade(kind: String) {
        #expect(throws: MakeBarcodeSettingsError.self) { try BarcodeSettings.parseMake("type=\(kind)") }
    }

    @Test func scaleIsDigitsFromOneToSixtyFourAndSizesEveryModule() throws {
        #expect(try BarcodeSettings.parseMake("type=CODE128; scale=64").scale == 64)
        #expect(try BarcodeSettings.parseMake("scale=1").scale == 1)
        for bad in ["0", "65", "+4", "-4", "4.0", "vier", "٤"] {
            #expect(throws: MakeBarcodeSettingsError.self, "\(bad)") { try BarcodeSettings.parseMake("scale=\(bad)") }
        }
        for kind in ["qr", "code128"] {
            let one = try width(try barcode("RE-17", "type=\(kind); scale=1"))
            #expect(try width(try barcode("RE-17", "type=\(kind); scale=3")) == 3 * one, "\(kind)")
        }
    }

    // MARK: - 3: Redact and Align

    @Test func redactTakesAnyCaseAndSpacesAndNothingMeansAll() throws {
        #expect(try RedactRowSettings.parse("only=\" Email , PERSON \"") == [.person, .email])
        #expect(try RedactRowSettings.parse(nil) == nil)
        let resolved = try redactManifest().resolveEngineSettings(nil, rowLabel: "Row 1")
        #expect(resolved["only"] == PrivacyFilterCategory.allCases.map(\.rawValue).joined(separator: ","))
    }

    @Test(arguments: ["only=\"Person,\"", "only=ssn", "only=\"\"", "only=person; only=\"person,,email\"",
                      "only=person, email"])
    func redactRefusesAnEmptyOrUnknownName(settings: String) throws {
        #expect(throws: RedactSettingsError.self) { try RedactRowSettings.parse(settings) }
        let rows = [row("Template", settings: "\"x\""), row("Redact", settings: settings)]
        #expect(try codes(rows) == ["E725"])
    }

    @Test func onlyTheListedKindsAreReplaced() {
        let text = "Anna anna@example.de"
        let spans = [
            PrivacyFilterSpan(category: .person, utf8Start: 0, utf8End: 4, text: "Anna", characterRange: 0..<4),
            PrivacyFilterSpan(category: .email, utf8Start: 5, utf8End: 20, text: "anna@example.de",
                              characterRange: 5..<20),
        ]
        #expect(PrivacyFilterRedactor.redactedText(text, spans: spans, categories: [.person])
                == "<PRIVATE_PERSON> anna@example.de")
        #expect(PrivacyFilterCategory.person.placeholder == "<PRIVATE_PERSON>")
    }

    @Test func alignTakesOneCodeInAnyCaseAndDefaultsToEnglish() throws {
        #expect(try AlignRowRequest.languageCode(settings: nil) == "en")
        #expect(try AlignRowRequest.languageCode(settings: "lang=FR") == "fr")
        let format = try help("Align", "lang").format
        for code in ForcedAlignerEngine.languageCodes {
            #expect(try AlignRowRequest.languageCode(settings: "lang=\(code)") == code)
            #expect(format.contains("`\(code)` "), "\(code)")
        }
    }

    @Test(arguments: ["lang=xx", "lang=\"fr,de\"", "lang=German", "\"Guten Tag\"", "text=Hallo"])
    func alignRefusesAnythingElse(settings: String) {
        let error = #expect(throws: FlowError.self) { try AlignRowRequest.languageCode(settings: settings) }
        if settings == "lang=xx" {
            #expect(String(describing: error).contains("'xx' isn't a language this model supports"))
        }
    }
}
