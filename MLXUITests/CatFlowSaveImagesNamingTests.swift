import Testing
import Foundation
@testable import MLXUIKit

/// FX-1 (SH-F19, SH-F20; SPEC-Q265): `Save Images` refuses a `naming` that doesn't make a plain file name, before it
/// creates, copies or trashes anything. Every test works in its own temporary folder.
@Suite(.serialized)
struct CatFlowSaveImagesNamingTests {

    nonisolated static let flow = "f"

    private struct Fixture {
        /// Holds `flows/` (the workspace root) and `quelle/` (the pictures to save).
        let base: URL
        let workspace: FlowWorkspace
        let flowDirectory: URL
    }

    private func fixture() throws -> Fixture {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx1-\(UUID().uuidString)")
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let flowDirectory = workspace.directory(for: Self.flow)
        try FileManager.default.createDirectory(at: flowDirectory, withIntermediateDirectories: true)
        return Fixture(base: base, workspace: workspace, flowDirectory: flowDirectory)
    }

    private func teardown(_ fixture: Fixture) { try? FileManager.default.removeItem(at: fixture.base) }

    @discardableResult
    private func put(_ path: String, _ contents: String, in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: url)
        return url
    }

    private func pictures(_ names: [String], in fixture: Fixture) throws -> [Item] {
        try names.map {
            Item(kind: .image, value: nil, path: try put("quelle/\($0)", "picture \($0)", in: fixture.base),
                 sourceText: nil)
        }
    }

    @discardableResult
    private func save(_ settings: String, _ items: [Item], in fixture: Fixture) async throws -> Asset {
        try await SaveImagesTool(workspace: fixture.workspace, flowID: Self.flow, settings: settings)
            .run(Asset(items: items)) { _ in }
    }

    /// Everything under `directory`: each path with its bytes, or nil for a folder.
    private func snapshot(_ directory: URL) -> [String: Data?] {
        let paths = (FileManager.default.enumerator(atPath: directory.path)?.allObjects as? [String]) ?? []
        return Dictionary(uniqueKeysWithValues: paths.map {
            ($0, FileManager.default.contents(atPath: directory.appendingPathComponent($0).path))
        })
    }

    private func refusal(_ name: String) -> FlowError {
        .invalidSettings(row: "Save Images", setting: "naming",
                         detail: "\"\(name)\" isn't allowed: it must be a plain file name, e.g. `bild_{n}{ext}`")
    }

    /// The flow's folder with its flow, a documents folder, and a file wherever one of the bad names would land.
    private func withDecoys() throws -> Fixture {
        let made = try fixture()
        try put("flow.cat", "mlxflow 0.8", in: made.flowDirectory)
        try put("docs/Brief.txt", "Guten Tag", in: made.flowDirectory)
        try put("sub/1.png", "decoy in a subfolder", in: made.flowDirectory)
        try put("aus/behalten.png", "decoy in the folder", in: made.flowDirectory)
        try put("x.png", "decoy beside the flow's folder", in: made.workspace.root)
        try put("x.png", "decoy above the flows", in: made.base)
        return made
    }

    /// `(naming, the name it makes for the first picture)`.
    nonisolated static let badNames: [(String, String)] = [
        ("./../x{ext}", "./../x.png"),
        ("/../x{ext}", "/../x.png"),
        ("../x{ext}", "../x.png"),
        ("sub/{n}{ext}", "sub/1.png"),
        ("/bild{n}{ext}", "/bild1.png"),
        ("./bild{n}{ext}", "./bild1.png"),
        // A `/` followed by a combining mark is one `Character`; the file system still reads a separator.
        ("../\u{301}x", "../\u{301}x"),
        ("", ""),
        (".", "."),
        ("..", ".."),
    ]

    @Test(arguments: badNames)
    func aNameThatIsNotAPlainFileNameIsRefusedAndNothingChanges(naming: String, made: String) async throws {
        for folder in ["", "aus; ", "neu; "] {
            let fixture = try withDecoys()
            defer { teardown(fixture) }
            let items = try pictures(["eins.png", "zwei.png"], in: fixture)
            let before = snapshot(fixture.base)
            let settings = "\(folder)naming=\"\(naming)\""
            await #expect(throws: refusal(made), "\(settings)") {
                try await save(settings, items, in: fixture)
            }
            let after = snapshot(fixture.base)
            #expect(after == before, "\(settings): \(after.keys.sorted())")
            #expect(!after.keys.contains { $0.contains(".trash") }, "\(settings): \(after.keys.sorted())")
        }
    }

    /// Every name is checked before the first write: `{ext}` alone is a name for the first picture and empty for the second.
    @Test func aLaterBadNameStopsTheRowBeforeTheFirstWrite() async throws {
        let fixture = try withDecoys()
        defer { teardown(fixture) }
        let items = try pictures(["eins.png", "ohne"], in: fixture)
        let before = snapshot(fixture.base)
        await #expect(throws: refusal("")) {
            try await save("neu; naming={ext}", items, in: fixture)
        }
        #expect(snapshot(fixture.base) == before)
    }

    /// The check reads the name after the placeholders are filled in: `..{ext}` is `..` for a picture with no file type.
    @Test func aBadNameMadeByAPlaceholderIsRefused() async throws {
        let fixture = try withDecoys()
        defer { teardown(fixture) }
        let items = try pictures(["ohne"], in: fixture)
        let before = snapshot(fixture.base)
        await #expect(throws: refusal("..")) {
            try await save("naming=..{ext}", items, in: fixture)
        }
        #expect(snapshot(fixture.base) == before)
    }

    @Test func theRefusalReadsAsWritten() {
        #expect(String(describing: refusal(""))
                == "Save Images's naming setting is malformed — \"\" isn't allowed: it must be a plain file name, "
                + "e.g. `bild_{n}{ext}`, then run again.")
    }

    /// `(settings, the files written into the folder)`.
    nonisolated static let goodNames: [(String, [String])] = [
        ("aus", ["item_1.png", "item_2.jpg"]),
        ("aus; naming=bild_{n}{ext}", ["bild_1.png", "bild_2.jpg"]),
        ("aus; naming={name}-web{ext}", ["eins-web.png", "zwei-web.jpg"]),
        ("aus; naming=\"Rechnung für Müller {n}{ext}\"",
         ["Rechnung für Müller 1.png", "Rechnung für Müller 2.jpg"]),
        ("aus; naming=..{n}{ext}", ["..1.png", "..2.jpg"]),
    ]

    @Test(arguments: goodNames)
    func aPlainNameIsWrittenAsBefore(settings: String, written: [String]) async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let items = try pictures(["eins.png", "zwei.jpg"], in: fixture)
        let out = try await save(settings, items, in: fixture)
        #expect(out.items.first?.value == "saved 2 image(s) to aus")
        let folder = fixture.flowDirectory.appendingPathComponent("aus")
        let found = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(found.map(\.precomposedStringWithCanonicalMapping).sorted() == written.sorted())
        for (name, source) in zip(written, ["eins.png", "zwei.jpg"]) {
            #expect(try String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8)
                    == "picture \(source)", "\(name)")
        }
    }

    /// Unchanged: a picture that can't be read still fails in its turn, after the ones before it were saved.
    @Test func aMissingPictureStillFailsInItsTurn() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let first = try pictures(["eins.png"], in: fixture)
        let gone = Item(kind: .image, value: nil, path: fixture.base.appendingPathComponent("quelle/fehlt.png"),
                        sourceText: nil)
        await #expect(throws: FlowError.fileReadFailed(row: "Save Images", path: "fehlt.png")) {
            try await save("aus", first + [gone], in: fixture)
        }
        #expect(snapshot(fixture.flowDirectory).keys.sorted() == ["aus", "aus/item_1.png"])

        let unsaved = Item(kind: .image, value: "x", path: nil, sourceText: nil)
        await #expect(throws: FlowError.missingInlineValue(row: "Save Images", kind: .image)) {
            try await save("zwei", first + [unsaved], in: fixture)
        }
        #expect(FileManager.default.fileExists(
            atPath: fixture.flowDirectory.appendingPathComponent("zwei/item_1.png").path))
    }

    @Test func theBundledFlowThatSavesImagesStillChecksClean() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["MLXUI/Resources/BasicGallery", "MLXUI/Resources/Gallery", "MLXUI/Resources/Workspaces"] {
            let directory = repository.appendingPathComponent(folder)
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                guard text.contains("Save Images") else { continue }
                users.append(file)
                let issues = FlowValidator.checkFlow(try CatParser.parseForValidation(text),
                                                     registry: CuratedManifest.installedFlowRegistry())
                #expect(issues.map(\.code) == [], "\(file)")
            }
        }
        #expect(users == ["21-PhotoWebPrep.cat"])
    }

    @MainActor @Test func theHelpSaysTheRowRefusesSuchAName() throws {
        let help = try #require(SettingHelpCatalog.help(for: Row(task: "Save Images"), key: "naming",
                                                        catalog: try CatFlowModelRowSettingKeysTests.catalog()))
        #expect(help.howTheRowUsesIt.hasSuffix("Before it saves anything, the row checks every name: if one is empty, "
            + "`.` or `..`, or holds a `/`, the row refuses it, names it, and writes nothing."))
        try #require(help.knownIssues.count == 3)
        #expect(help.knownIssues[0]
                == "Without `{n}` or `{name}`, every picture gets the same name and only the last one stays in the "
                + "folder; the others end up in `.trash`.")
        #expect(help.knownIssues[1].hasPrefix("A `\\n` or `\\t` typed"))
        #expect(help.knownIssues[2]
                == "If two photos have exactly the same content but different file names, and a step such as Resize "
                + "or Watermark runs on them before Save Images, both come out with the first one's name. Without "
                + "`{n}` in the name, only one stays in the folder and the other goes to `.trash`.")
    }
}
