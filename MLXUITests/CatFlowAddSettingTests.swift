import Testing
import Foundation
@testable import MLXUIKit

/// AS-1 (`RSI/DelegateAddSettingContracts.md`) — *Add a setting…*: an empty field at once and nothing written until it is
/// typed in (AS-R2), the two keys whose empty value is real (AS-R1, SPEC-Q262), field places that hold still during one
/// selection, and the menu for Replace / Redact / Align / Make PDF. All driven through `FlowEditorModel`.
@MainActor
struct CatFlowAddSettingTests {

    private func editor(_ rows: [Row]) throws -> FlowEditorModel {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("catflow-as1-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return FlowEditorModel(name: "AS1", document: FlowDocument(version: "0.8", rows: rows),
                               workspace: FlowWorkspace(root: root), sampleSourceDir: nil)
    }

    private func row(_ task: String, settings: String? = nil) -> Row {
        Row(id: UUID(), task: task, blockKind: nil, model: nil, settings: settings,
            refs: [], children: [], clause: nil)
    }

    private func settings(_ model: FlowEditorModel, _ r: Row) -> String? {
        model.row(withID: r.id)?.settings
    }

    private func text(_ values: [String]) -> Asset {
        Asset(items: values.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
    }

    // MARK: - AS-R2: a field at once, nothing written until typed

    @Test func choosingAKeyShowsAFieldAndLeavesDocumentAndUndoAlone() throws {
        for (task, key) in [("Replace", "find"), ("HTTP Get", "url"), ("Align", "lang"), ("Redact", "only")] {
            let r = row(task)
            let model = try editor([r])
            let before = model.document

            model.chooseSetting(key, for: r.id)

            #expect(model.settingFieldKeys(for: r.id) == [key], "\(task)")
            #expect(model.document == before, "\(task)")
            #expect(settings(model, r) == nil, "\(task)")
            #expect(model.undoStack.isEmpty, "\(task)")
        }
    }

    @Test func anEmptyReportFromAPendingFieldIsNotAnEdit() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)

        model.editSettingField("find", text: "", for: r.id)
        model.editSettingField("find", text: "   ", for: r.id)

        #expect(settings(model, r) == nil)
        #expect(model.undoStack.isEmpty)
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func typingWritesTheKeyAndValue() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)

        model.editSettingField("find", text: "M", for: r.id)
        model.editSettingField("find", text: "Müller", for: r.id)

        #expect(settings(model, r) == "find=Müller")
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func clearingRemovesTheTokenButKeepsTheField() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)
        model.editSettingField("find", text: "Müller", for: r.id)

        model.editSettingField("find", text: "", for: r.id)

        #expect(!FlowSettingsEditor.hasToken(key: "find", in: settings(model, r)))
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func aKeyAlreadyOnTheRowAlsoKeepsItsFieldWhenCleared() throws {
        let r = row("HTTP Get", settings: "url=https://example.de")
        let other = row("Replace")
        let model = try editor([r, other])

        model.editSettingField("url", text: "", for: r.id)

        #expect(!FlowSettingsEditor.hasToken(key: "url", in: settings(model, r)))
        #expect(model.settingFieldKeys(for: r.id) == ["url"])
        model.selectedRowID = other.id
        model.selectedRowID = r.id
        #expect(model.settingFieldKeys(for: r.id) == [])
    }

    @Test func deselectingDropsAnEmptyFieldAndKeepsAFilledOne() throws {
        let r = row("Replace")
        let other = row("Redact")
        let model = try editor([r, other])
        model.chooseSetting("find", for: r.id)
        model.editSettingField("find", text: "Straße", for: r.id)
        model.chooseSetting("pattern", for: r.id)
        #expect(model.settingFieldKeys(for: r.id) == ["find", "pattern"])

        model.selectedRowID = other.id
        #expect(model.settingsFields == nil)
        #expect(model.settingFieldKeys(for: other.id) == [])

        model.selectedRowID = r.id
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func clearingTheSelectionEndsThePendingState() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)

        model.selectedRowID = nil

        #expect(model.settingsFields == nil)
    }

    @Test func selectionChangesMadeByEditsEndThePendingStateToo() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)

        model.add(task: "Redact")                   // selects the new row, whatever tab the pane is on
        #expect(model.selectedRowID != r.id)
        #expect(model.settingsFields == nil)

        model.undo()                                // restores the old selection
        #expect(model.selectedRowID == r.id)
        #expect(model.settingFieldKeys(for: r.id) == [])
    }

    @Test func reselectingTheSameRowKeepsThePendingField() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)

        model.selectedRowID = r.id

        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    @Test func pendingStateNeverReachesAnotherRow() throws {
        let a = row("Replace")
        let b = row("Replace", settings: "find=Bäcker")
        let model = try editor([a, b])
        model.chooseSetting("pattern", for: a.id)
        model.selectedRowID = b.id
        #expect(model.settingFieldKeys(for: b.id) == ["find"])
        model.chooseSetting("pattern", for: b.id)

        // A late report from row A's field lands on row A only, and leaves B's fields as they were.
        let fieldsOfB = model.settingsFields
        model.editSettingField("pattern", text: "dates", for: a.id)

        #expect(settings(model, a) == "pattern=dates")
        #expect(settings(model, b) == "find=Bäcker")
        #expect(model.settingsFields == fieldsOfB)
        #expect(model.settingFieldKeys(for: b.id) == ["find", "pattern"])
    }

    @Test func choosingOnARowThatIsNotSelectedDoesNothing() throws {
        let a = row("Replace")
        let b = row("Join Text")
        let model = try editor([a, b])

        model.chooseSetting("separator", for: b.id)

        #expect(settings(model, b) == nil)
        #expect(model.settingsFields == nil)
    }

    @Test func choosingAKeyThatIsAlreadyThereDoesNothing() throws {
        let r = row("Replace", settings: "find=Müller; with=Meier")
        let model = try editor([r])

        model.chooseSetting("find", for: r.id)
        model.chooseSetting("with", for: r.id)
        model.chooseSetting("pattern", for: r.id)
        model.chooseSetting("pattern", for: r.id)

        #expect(settings(model, r) == "find=Müller; with=Meier")
        #expect(model.settingFieldKeys(for: r.id) == ["find", "with", "pattern"])
        #expect(model.undoStack.isEmpty)
    }

    @Test func undoingATypedValueLeavesAnEmptyField() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("find", for: r.id)
        model.editSettingField("find", text: "Maß", for: r.id)

        model.undo()

        #expect(settings(model, r) == nil)
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
    }

    // MARK: - Stable places

    @Test func displayKeysKeepsRememberedPlacesAndAppendsNewOnes() {
        let keys = SettingsFieldSession.displayKeys(
            order: ["query", "top_k", "gone", "site"], held: ["top_k", "site"],
            onRow: ["recency", "query", "timeout"])
        #expect(keys == ["query", "top_k", "site", "recency", "timeout"])
        #expect(SettingsFieldSession.displayKeys(order: [], held: [], onRow: ["b", "a"]) == ["b", "a"])
    }

    @Test func clearingAndRetypingAMiddleKeyDoesNotMoveIt() throws {
        let r = row("Web Search", settings: "query=Brot; top_k=5; recency=week")
        let model = try editor([r])
        let expected = ["query", "top_k", "recency"]

        model.editSettingField("top_k", text: "", for: r.id)
        #expect(FlowSettings(settings(model, r)).orderedKeys == ["query", "recency"])
        #expect(model.settingFieldKeys(for: r.id) == expected)

        model.editSettingField("top_k", text: "7", for: r.id)
        #expect(FlowSettings(settings(model, r)).orderedKeys == ["query", "recency", "top_k"])   // the token moved ...
        #expect(model.settingFieldKeys(for: r.id) == expected)                                  // ... the field didn't
    }

    @Test func pendingFieldsKeepTheOrderChosenWhateverOrderTheyAreTypedIn() throws {
        let r = row("Web Search", settings: "query=Brot")
        let model = try editor([r])
        model.chooseSetting("site", for: r.id)
        model.chooseSetting("recency", for: r.id)
        let expected = ["query", "site", "recency"]
        #expect(model.settingFieldKeys(for: r.id) == expected)

        model.editSettingField("recency", text: "week", for: r.id)
        #expect(model.settingFieldKeys(for: r.id) == expected)
        model.editSettingField("site", text: "example.fr", for: r.id)
        #expect(model.settingFieldKeys(for: r.id) == expected)
        model.editSettingField("query", text: "", for: r.id)
        #expect(model.settingFieldKeys(for: r.id) == expected)
    }

    // MARK: - AS-R1: `with` and `separator`

    @Test func onlyTheTwoRulingPairsKeepAnEmptyValue() {
        #expect(FlowSettingsEditor.keepsEmptyValue(task: "Replace", key: "with"))
        #expect(FlowSettingsEditor.keepsEmptyValue(task: "Join Text", key: "separator"))
        #expect(!FlowSettingsEditor.keepsEmptyValue(task: "Replace", key: "find"))
        #expect(!FlowSettingsEditor.keepsEmptyValue(task: "Replace", key: "separator"))
        #expect(!FlowSettingsEditor.keepsEmptyValue(task: "Join Text", key: "with"))
        #expect(!FlowSettingsEditor.keepsEmptyValue(task: nil, key: "with"))
    }

    @Test func exceptionKeysAreWrittenEmptyOnChooseAndOnClear() throws {
        for (task, key) in [("Replace", "with"), ("Join Text", "separator")] {
            let r = row(task)
            let model = try editor([r])

            model.chooseSetting(key, for: r.id)
            #expect(settings(model, r) == "\(key)=\"\"")
            #expect(model.undoStack.count == 1)

            model.editSettingField(key, text: "und", for: r.id)
            #expect(FlowSettings(settings(model, r)).value(for: key) == "und")

            model.editSettingField(key, text: "", for: r.id)
            #expect(settings(model, r) == "\(key)=\"\"")
            #expect(model.settingFieldKeys(for: r.id) == [key])
        }
    }

    @Test func undoingTheChoiceOfAnExceptionKeyRemovesItsField() throws {
        let r = row("Replace")
        let model = try editor([r])
        model.chooseSetting("with", for: r.id)

        model.undo()

        #expect(settings(model, r) == nil)
        #expect(model.settingFieldKeys(for: r.id) == [])
        model.editSettingField("with", text: "", for: r.id)       // the torn-down field reporting back
        #expect(settings(model, r) == nil)
    }

    @Test func theRemoveControlDeletesTheSettingAndItsField() throws {
        let r = row("Replace", settings: "find=Müller; with=\"\"")
        let model = try editor([r])

        model.removeSettingField("with", for: r.id)

        #expect(settings(model, r) == "find=Müller;")
        #expect(model.settingFieldKeys(for: r.id) == ["find"])
        model.editSettingField("with", text: "", for: r.id)       // the removed field reporting back
        #expect(!FlowSettingsEditor.hasToken(key: "with", in: settings(model, r)))
        #expect(model.undoStack.count == 1)

        model.undo()
        #expect(settings(model, r) == "find=Müller; with=\"\"")
        #expect(model.settingFieldKeys(for: r.id) == ["find", "with"])
    }

    @Test func theRemoveControlDeletesEveryCopyOfARepeatedKey() throws {
        let r = row("Join Text", settings: "separator=\"a\"; separator=\"b\"")
        let model = try editor([r])

        model.removeSettingField("separator", for: r.id)

        #expect(!FlowSettingsEditor.hasToken(key: "separator", in: settings(model, r)))
        #expect(model.settingFieldKeys(for: r.id) == [])
        #expect(model.undoStack.count == 1)
    }

    @Test func whitespaceValuesSurviveOnExceptionKeys() throws {
        let r = row("Join Text")
        let model = try editor([r])
        model.chooseSetting("separator", for: r.id)

        for value in [" ", "   ", "\n", "\t", "\u{00A0}", " und "] {
            model.editSettingField("separator", text: value, for: r.id)
            #expect(FlowSettings(settings(model, r)).value(for: "separator") == value,
                    "\(value.debugDescription) → \(settings(model, r) ?? "nil")")
        }
        model.editSettingField("separator", text: " ", for: r.id)
        #expect(settings(model, r) == "separator=\" \"")
    }

    @Test func theExceptionWriterNeverWritesAValuelessKeyAndSplicesOnlyItsToken() {
        #expect(FlowSettingsEditor.replaceKeepingEmpty(key: "with", value: "", in: nil) == "with=\"\"")
        #expect(FlowSettingsEditor.replaceKeepingEmpty(key: "with", value: "", in: "with=") == "with=\"\"")
        #expect(FlowSettingsEditor.replaceKeepingEmpty(key: "with", value: "x", in: nil) == "with=x")
        #expect(FlowSettingsEditor.replaceKeepingEmpty(key: "with", value: "", in: "find=Müller;  with=\"a b\"")
                == "find=Müller;  with=\"\"")
    }

    @Test func spTwoStillRemovesEveryOtherEmptyValue() throws {
        #expect(FlowSettingsEditor.replace(key: "with", value: "", in: "with=x") == "")
        #expect(FlowSettingsEditor.replace(key: "separator", value: " ", in: "separator=x") == "")
        #expect(FlowSettingsEditor.replace(key: "find", value: "", in: nil) == "")

        let r = row("Replace", settings: "find=Müller; with=x")
        let model = try editor([r])
        model.editSettingField("find", text: "   ", for: r.id)
        #expect(!FlowSettingsEditor.hasToken(key: "find", in: settings(model, r)))
        #expect(FlowSettings(settings(model, r)).value(for: "with") == "x")
    }

    // MARK: - End to end: the saved file and the run

    @Test func replaceWithAnEmptyWithSurvivesTheFileAndDeletesTheMatch() async throws {
        let read = row("Read Text", settings: "notiz.txt")
        let replace = row("Replace")
        let model = try editor([read, replace])
        model.selectedRowID = replace.id
        model.chooseSetting("find", for: replace.id)
        model.editSettingField("find", text: "Müller", for: replace.id)
        model.chooseSetting("with", for: replace.id)

        let file = model.catText
        #expect(file.contains("find=Müller; with=\"\""), "\(file)")
        let reparsed = try CatParser.parse(file)
        let saved = try #require(reparsed.rows.last?.settings)
        #expect(FlowSettings(saved).has("with"))
        #expect(FlowSettings(saved).value(for: "with") == "")
        #expect(FlowValidator.checkFlow(try CatParser.parseForValidation(file)).isEmpty)

        let out = try await ReplaceTool(settings: saved).run(text(["Rechnung für Müller"])) { _ in }
        #expect(out.items.first?.value == "Rechnung für ")
    }

    @Test func joinTextWithAnEmptySeparatorJoinsWithNothing() async throws {
        let read = row("Read Text", settings: "notiz.txt")
        let join = row("Join Text")
        let model = try editor([read, join])
        model.selectedRowID = join.id
        model.chooseSetting("separator", for: join.id)

        let reparsed = try CatParser.parse(model.catText)
        let saved = try #require(reparsed.rows.last?.settings)
        #expect(saved == "separator=\"\"")

        let out = try await JoinTextTool(settings: saved).run(text(["Grüße", "Bonjour"])) { _ in }
        #expect(out.items.first?.value == "GrüßeBonjour")
    }

    // MARK: - The four rows added to the menu

    @Test func theFourRowsOfferExactlyWhatTheirReadersAccept() throws {
        // AS-3 (AS-R3): Redact and Align are model rows, so their keys come with the model.
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
        func menu(_ task: String, _ model: String? = nil) -> [String] {
            FlowRowInspectorView.knownSettingKeys(for: Row(task: task, model: model), catalog: catalog)
        }
        #expect(menu("Replace") == ["find", "pattern", "with"])
        #expect(menu("Redact", "Privacy Filter") == ["only"])
        #expect(menu("Align", "Qwen3 Aligner 0.6B") == ["lang"])
        #expect(menu("Make PDF") == ["page", "title"])

        // No offered key is refused by its own row.
        _ = try ReplaceSettings.parse("find=Müller; with=\"\"")
        _ = try ReplaceSettings.parse("pattern=emails; with=x")
        #expect(try RedactRowSettings.parse("only=email") == [.email])
        #expect(try AlignRowRequest.languageCode(settings: "lang=fr") == "fr")
        let pdf = try MakePdfSettings.parse("page=a4; title=Rechnung")
        #expect(pdf.page == "a4" && pdf.title == "Rechnung")
    }
}
