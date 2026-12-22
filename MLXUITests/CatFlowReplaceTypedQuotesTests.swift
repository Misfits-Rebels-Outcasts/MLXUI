import Testing
import Foundation
@testable import MLXUIKit

/// AS-5 (`RSI/DelegateAddSettingContracts.md`) — owner ruling AS-R10 (Boo, 2026-11-29): "Replace's `find` and `with` fields
/// keep exactly what is typed". Typographic quotes are not straightened there, and (amendment 1) `find` keeps no-break
/// spaces. Every other field, and the Raw settings box, behave as before. "Exactly" means Unicode scalars: `String ==`
/// treats NFC and NFD as equal, so values are compared through `scalars`.
@MainActor
struct CatFlowReplaceTypedQuotesTests {

    private let muellerQuoted = "\u{201E}M\u{00FC}ller\u{201C}"          // „Müller“
    private let schmidtQuoted = "\u{201E}Schmidt\u{201C}"                // „Schmidt“
    private let guillemets = "\u{00AB}\u{202F}M\u{00FC}ller\u{202F}\u{00BB}"   // « Müller » with narrow no-break spaces

    private func editor(_ rows: [Row]) throws -> FlowEditorModel {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("catflow-as5-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return FlowEditorModel(name: "AS5", document: FlowDocument(version: "0.8", rows: rows),
                               workspace: FlowWorkspace(root: root), sampleSourceDir: nil)
    }

    private func row(_ task: String, model: String? = nil, settings: String? = nil) -> Row {
        Row(id: UUID(), task: task, blockKind: nil, model: model, settings: settings,
            refs: [], children: [], clause: nil)
    }

    /// A selected row of `task` with a field already chosen for each of `keys`.
    private func chosen(_ task: String, _ keys: [String], model modelName: String? = nil) throws
        -> (FlowEditorModel, Row) {
        let r = row(task, model: modelName)
        let model = try editor([r])
        model.selectedRowID = r.id
        for key in keys { model.chooseSetting(key, for: r.id) }
        return (model, r)
    }

    private func settings(_ model: FlowEditorModel, _ r: Row) -> String? {
        model.row(withID: r.id)?.settings
    }

    private func value(_ key: String, _ model: FlowEditorModel, _ r: Row) -> String? {
        FlowSettings(settings(model, r)).value(for: key)
    }

    private func scalars(_ s: String?) -> [Unicode.Scalar]? {
        s.map { Array($0.unicodeScalars) }
    }

    private func text(_ value: String) -> Asset {
        Asset(items: [Item(kind: .text, value: value, path: nil, sourceText: nil)])
    }

    private func replaced(_ settings: String, _ input: String) async throws -> String? {
        try await ReplaceTool(settings: settings).run(text(input)) { _ in }.items.first?.value
    }

    // MARK: - 1: the named test

    @Test func typingGermanQuotesIntoFindWritesThemAsTyped() throws {
        let (model, r) = try chosen("Replace", ["find"])

        model.typeSettingField("find", text: muellerQuoted, for: r.id)

        #expect(scalars(settings(model, r)) == scalars("find=\u{201E}M\u{00FC}ller\u{201C}"))
        #expect(settings(model, r)?.unicodeScalars.contains("\u{201E}") == true)
        #expect(settings(model, r)?.unicodeScalars.contains("\u{201C}") == true)
        #expect(scalars(value("find", model, r)) == scalars(muellerQuoted))
    }

    // MARK: - 2: `with`, and the other curly quotes

    @Test func withKeepsTypedQuotesAndStillWritesAnEmptyValue() throws {
        let (model, r) = try chosen("Replace", ["with"])
        #expect(settings(model, r) == "with=\"\"")

        // The token starts as `with=""`, and the writer keeps a quoted token quoted.
        model.typeSettingField("with", text: schmidtQuoted, for: r.id)
        #expect(scalars(settings(model, r)) == scalars("with=\"\u{201E}Schmidt\u{201C}\""))
        #expect(scalars(value("with", model, r)) == scalars(schmidtQuoted))

        let spaced = "\u{201E}Herrn Schmidt\u{201C}"
        model.typeSettingField("with", text: spaced, for: r.id)
        #expect(scalars(settings(model, r)) == scalars("with=\"\u{201E}Herrn Schmidt\u{201C}\""))
        #expect(scalars(value("with", model, r)) == scalars(spaced))

        model.typeSettingField("with", text: "", for: r.id)   // AS-R1
        #expect(settings(model, r) == "with=\"\"")
    }

    @Test(arguments: ["\u{2018}M\u{00FC}ller\u{2019}", "\u{201F}M\u{00FC}ller\u{201D}"])
    func singleAndReversedCurlyQuotesSurviveInFind(typed: String) throws {
        let (model, r) = try chosen("Replace", ["find"])

        model.typeSettingField("find", text: typed, for: r.id)

        #expect(scalars(settings(model, r)) == scalars("find=\(typed)"))
        #expect(scalars(value("find", model, r)) == scalars(typed))
    }

    // MARK: - 3: the writer's quoting is unchanged

    @Test func straightQuotesTypedIntoFindAreContent() throws {
        let (model, r) = try chosen("Replace", ["find"])

        model.typeSettingField("find", text: "\"M\u{00FC}ller\"", for: r.id)

        #expect(scalars(settings(model, r)) == scalars("find=\"\\\"M\u{00FC}ller\\\"\""))
        #expect(scalars(value("find", model, r)) == scalars("\"M\u{00FC}ller\""))
    }

    // MARK: - 4: no normalisation

    @Test func aDecomposedUmlautStaysDecomposed() throws {
        let decomposed = "\u{201E}Mu\u{0308}ller\u{201C}"
        let read = row("Read Text", settings: "notiz.txt")
        let replace = row("Replace")
        let model = try editor([read, replace])
        model.selectedRowID = replace.id
        model.chooseSetting("find", for: replace.id)

        model.typeSettingField("find", text: decomposed, for: replace.id)

        #expect(scalars(value("find", model, replace)) == scalars(decomposed))
        #expect(settings(model, replace)?.unicodeScalars.contains("\u{00FC}") == false)
        let saved = try #require(try CatParser.parse(model.catText).rows.last?.settings)
        #expect(scalars(FlowSettings(saved).value(for: "find")) == scalars(decomposed))
    }

    // MARK: - 5: every other field unchanged

    @Test func onlyReplacesFindAndWithKeepTypedQuotes() throws {
        #expect(TypographicQuotes.keepsTypedQuotes(task: "Replace", key: "find"))
        #expect(TypographicQuotes.keepsTypedQuotes(task: "Replace", key: "with"))
        #expect(!TypographicQuotes.keepsTypedQuotes(task: "Replace", key: "pattern"))
        #expect(!TypographicQuotes.keepsTypedQuotes(task: nil, key: "find"))
        #expect(!TypographicQuotes.keepsTypedQuotes(task: "Join Text", key: "separator"))
        #expect(!TypographicQuotes.keepsTypedQuotes(task: "Extract", key: "find"))
        #expect(!TypographicQuotes.keepsTypedQuotes(task: "Extract", key: "with"))

        var kept: [String] = [], checked = 0
        for task in TaskCatalog.catalog.keys.sorted() {
            for key in RowSettingKeys.keys(for: task) {
                checked += 1
                if TypographicQuotes.keepsTypedQuotes(task: task, key: key) { kept.append("\(task) \(key)") }
            }
        }
        #expect(checked > 40, "only \(checked) keys checked")
        #expect(kept.sorted() == ["Replace find", "Replace with"])
    }

    @Test func patternAndRedactAreStillStraightened() throws {
        let (replaceModel, replace) = try chosen("Replace", ["pattern"])
        replaceModel.typeSettingField("pattern", text: muellerQuoted, for: replace.id)
        #expect(scalars(settings(replaceModel, replace)) == scalars("pattern=\"\\\"M\u{00FC}ller\\\"\""))
        #expect(scalars(value("pattern", replaceModel, replace)) == scalars("\"M\u{00FC}ller\""))

        let typed = "\u{201C}person\u{201D}"
        let (redactModel, redact) = try chosen("Redact", ["only"], model: "Privacy Filter")
        redactModel.typeSettingField("only", text: typed, for: redact.id)
        #expect(settings(redactModel, redact) == "only=\"\\\"person\\\"\"")
        #expect(value("only", redactModel, redact) == TypographicQuotes.straightened(typed))
    }

    // MARK: - 6: the Raw settings box is unchanged

    @Test func theRawSettingsBoxStillStraightens() throws {
        let draft = "find=\(muellerQuoted); with=\"\""
        let straight = "find=\"M\u{00FC}ller\"; with=\"\""
        let read = row("Read Text", settings: "notiz.txt")
        let replace = row("Replace")

        let typed = try editor([read, replace])
        #expect(typed.typeRawSettings(draft, for: replace.id) == nil)
        #expect(scalars(settings(typed, replace)) == scalars(straight))

        let committed = try editor([read, replace])
        committed.rawSettingsDraft = (replace.id, draft)
        #expect(committed.commitRawSettingsDraft() == nil)
        #expect(scalars(settings(committed, replace)) == scalars(straight))
    }

    // MARK: - 7: the file and the run

    @Test func theSavedFileAndTheRunUseTheTypedQuotes() async throws {
        let read = row("Read Text", settings: "notiz.txt")
        let replace = row("Replace")
        let model = try editor([read, replace])
        model.selectedRowID = replace.id
        model.chooseSetting("find", for: replace.id)
        model.typeSettingField("find", text: muellerQuoted, for: replace.id)
        model.chooseSetting("with", for: replace.id)
        model.typeSettingField("with", text: schmidtQuoted, for: replace.id)

        let file = model.catText
        let written = "find=\u{201E}M\u{00FC}ller\u{201C}; with=\"\u{201E}Schmidt\u{201C}\""
        #expect(Data(file.utf8).range(of: Data(written.utf8)) != nil, "\(file)")
        let saved = try #require(try CatParser.parse(file).rows.last?.settings)
        #expect(scalars(FlowSettings(saved).value(for: "find")) == scalars(muellerQuoted))
        #expect(scalars(FlowSettings(saved).value(for: "with")) == scalars(schmidtQuoted))
        #expect(FlowValidator.checkFlow(try CatParser.parseForValidation(file)).isEmpty)

        try model.save()
        let bytes = try Data(contentsOf: try #require(model.savedURL))
        #expect(bytes.range(of: Data("find=\u{201E}M\u{00FC}ller\u{201C}".utf8)) != nil)

        let curly = "Rechnung f\u{00FC}r \(muellerQuoted)"
        #expect(scalars(try await replaced(saved, curly)) == scalars("Rechnung f\u{00FC}r \(schmidtQuoted)"))
        for untouched in ["Rechnung f\u{00FC}r \"M\u{00FC}ller\"", "Rechnung f\u{00FC}r M\u{00FC}ller"] {
            #expect(scalars(try await replaced(saved, untouched)) == scalars(untouched))
        }

        // SM-AS-8: with `with` left empty the match is deleted.
        model.typeSettingField("with", text: "", for: replace.id)
        let emptied = try #require(settings(model, replace))
        #expect(scalars(try await replaced(emptied, curly)) == scalars("Rechnung f\u{00FC}r "))
    }

    // MARK: - 8: undo and redo

    @Test func undoRemovesTheTypedValueAndRedoBringsItBackExactly() throws {
        let (model, r) = try chosen("Replace", ["find"])
        model.typeSettingField("find", text: muellerQuoted, for: r.id)

        model.undo()
        #expect(value("find", model, r) == nil)
        model.redo()
        #expect(scalars(value("find", model, r)) == scalars(muellerQuoted))
    }

    // MARK: - 9: the view is wired to it

    @Test func theTwoValueBindingsCallTypeSettingFieldAndNothingElseMoved() throws {
        let app = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let source = try String(contentsOf: app.appendingPathComponent("MLXUI/Views/Flows/FlowRowInspectorView.swift"),
                                encoding: .utf8)
        func count(_ needle: String) -> Int { source.components(separatedBy: needle).count - 1 }

        #expect(count("TypographicQuotes.straightened") == 0)
        #expect(count("model.typeSettingField(key, text: $0, for: row.id)") == 2)
        #expect(count("typeSettingField(") == 2)
        #expect(count("model.editSettingField(\"separator\", text: Self.unescapedFromDisplay($0), for: row.id)") == 1)
        #expect(count("editSettingField(") == 1)
        #expect(count("model.typeRawSettings($0, for: rowID)") == 1)
        #expect(count(".plainCatTextInput()") == 8)
    }

    // MARK: - Amendment 1: no-break spaces in `find`

    @Test(arguments: ["z.\u{00A0}B.", "Herrn\u{00A0}", "\u{00AB}\u{202F}M\u{00FC}ller\u{202F}\u{00BB}"])
    func findKeepsNoBreakSpaces(typed: String) throws {
        let (model, r) = try chosen("Replace", ["find"])

        model.typeSettingField("find", text: typed, for: r.id)

        #expect(scalars(value("find", model, r)) == scalars(typed))
        #expect(FlowSettings(settings(model, r)).firstBare() == nil)
    }

    @Test(arguments: ["Herrn\u{00A0}Schmidt", "Herrn Schmidt", "\u{00AB}\u{202F}M\u{00FC}ller\u{202F}\u{00BB}"])
    func findReadsBackExactlyAfterEveryKeystroke(word: String) throws {
        let (model, r) = try chosen("Replace", ["find"])
        var typed = String.UnicodeScalarView()

        for scalar in word.unicodeScalars {
            typed.append(scalar)
            model.typeSettingField("find", text: String(typed), for: r.id)

            let now = FlowSettings(settings(model, r))
            #expect(scalars(now.value(for: "find")) == Array(typed), "\(String(typed))")
            #expect(now.firstBare() == nil, "\(String(typed))")
            #expect(now.orderedKeys == ["find"], "\(String(typed))")
        }
    }

    @Test func aFrenchFindWithNoBreakSpacesSurvivesTheFileAndRuns() async throws {
        let read = row("Read Text", settings: "notiz.txt")
        let replace = row("Replace")
        let model = try editor([read, replace])
        model.selectedRowID = replace.id
        model.chooseSetting("find", for: replace.id)
        model.typeSettingField("find", text: guillemets, for: replace.id)
        model.chooseSetting("with", for: replace.id)

        let file = model.catText
        let saved = try #require(try CatParser.parse(file).rows.last?.settings)
        #expect(scalars(FlowSettings(saved).value(for: "find")) == scalars(guillemets))
        #expect(FlowSettings(saved).value(for: "with") == "")
        #expect(FlowSettings(saved).firstBare() == nil)
        #expect(FlowValidator.checkFlow(try CatParser.parseForValidation(file)).isEmpty)
        #expect(scalars(try await replaced(saved, "Facture pour \(guillemets)")) == scalars("Facture pour "))
    }

    @Test func otherFieldsWriteANoBreakSpaceAsBefore() throws {
        let typed = "Herrn\u{00A0}Schmidt"
        for (task, key) in [("Replace", "pattern"), ("Filter", "contains")] {
            let (model, r) = try chosen(task, [key])
            model.typeSettingField(key, text: typed, for: r.id)
            #expect(scalars(settings(model, r)) == scalars("\(key)=Herrn\u{00A0}Schmidt"), "\(task)")
        }
    }

    @Test func theQuotingWriterMatchesReplaceExceptForUnlistedWhitespace() {
        let values: [String?] = [nil, "", " ", "\u{00A0}", "M\u{00FC}ller", "Herrn Schmidt", "a;b"]
        let rows: [String?] = [nil, "find=x", "find=\"x\"; with=y", "with=y"]
        for raw in rows {
            for value in values {
                #expect(scalars(FlowSettingsEditor.replaceQuotingAnyWhitespace(key: "find", value: value, in: raw))
                        == scalars(FlowSettingsEditor.replace(key: "find", value: value, in: raw)),
                        "\(raw ?? "nil") / \(value ?? "nil")")
            }
        }
        // The one difference: quoted, spliced into the last `find=` token or appended.
        let spaced = "a\u{00A0}b"
        func write(_ raw: String?) -> [Unicode.Scalar]? {
            scalars(FlowSettingsEditor.replaceQuotingAnyWhitespace(key: "find", value: spaced, in: raw))
        }
        #expect(write(nil) == scalars("find=\"a\u{00A0}b\""))
        #expect(write("with=y") == scalars("with=y; find=\"a\u{00A0}b\""))
        #expect(write("find=x; find=z;  with=y") == scalars("find=x; find=\"a\u{00A0}b\";  with=y"))
    }

    @Test func onlyReplacesFindQuotesAnyWhitespace() {
        #expect(FlowSettingsEditor.quotesAnyWhitespace(task: "Replace", key: "find"))
        #expect(!FlowSettingsEditor.quotesAnyWhitespace(task: nil, key: "find"))
        var quoting: [String] = []
        for task in TaskCatalog.catalog.keys.sorted() {
            for key in RowSettingKeys.keys(for: task) + ["find"]
            where FlowSettingsEditor.quotesAnyWhitespace(task: task, key: key) {
                quoting.append("\(task) \(key)")
            }
        }
        #expect(Set(quoting) == ["Replace find"])
    }
}
