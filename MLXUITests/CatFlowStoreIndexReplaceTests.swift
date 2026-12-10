import Testing
import Foundation
@testable import MLXUIKit

/// FX-2 (SH-F21; SPEC-Q266): `Store Index` replaces only an index, an empty folder or a file at `name`. A name that is the
/// flow's own folder, or a folder that holds something other than an index, is refused before anything moves. Every test
/// works in its own temporary folder.
@Suite(.serialized)
struct CatFlowStoreIndexReplaceTests {

    nonisolated static let flow = "f"

    private struct Fixture {
        let base: URL
        let workspace: FlowWorkspace
        let flowDirectory: URL
    }

    private func fixture() throws -> Fixture {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx2-\(UUID().uuidString)")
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

    /// Every path under `directory` with its bytes (nil for a folder). Symbolic links are listed, not followed.
    private func snapshot(_ directory: URL) -> [String: Data?] {
        // The `.vectors-*` folders are this suite's own input blobs, written by `index` after the "before" snapshot.
        let paths = ((FileManager.default.enumerator(atPath: directory.path)?.allObjects as? [String]) ?? [])
            .filter { !$0.split(separator: "/").contains { $0.hasPrefix(".vectors-") } }
        return Dictionary(uniqueKeysWithValues: paths.map {
            ($0, FileManager.default.contents(atPath: directory.appendingPathComponent($0).path))
        })
    }

    private func hasTrash(_ directory: URL) -> Bool {
        snapshot(directory).keys.contains { $0 == ".trash" || $0.contains("/.trash") || $0.hasPrefix(".trash/") }
    }

    private func trashed(_ directory: URL, prefix: String, suffix: String) -> Bool {
        snapshot(directory).keys.contains { $0.hasPrefix(".trash/\(prefix).") && $0.hasSuffix(suffix) }
    }

    @discardableResult
    private func index(_ settings: String, chunks: [String] = ["Guten Tag", "Bonjour le monde"],
                       in fixture: Fixture) async throws -> Asset {
        let blobs = fixture.flowDirectory.appendingPathComponent(".vectors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        let items = try chunks.enumerated().map { offset, _ in
            let url = blobs.appendingPathComponent("v\(offset).npy")
            try NpyCodec.save([Float(offset), 1], to: url)
            return Item(kind: .vector, value: nil, path: url, sourceText: nil)
        }
        let texts = Asset(items: chunks.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
        return try await StoreIndexTool(workspace: fixture.workspace, flowID: Self.flow, settings: settings)
            .run(inputs: [texts, Asset(items: items)])
    }

    private func failure(_ body: () async throws -> Void) async -> String {
        do {
            try await body()
            return "no error"
        } catch {
            return String(describing: error)
        }
    }

    private func hasIndex(_ directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent("manifest.json").path)
            && FileManager.default.fileExists(atPath: directory.appendingPathComponent("vectors.bin").path)
            && FileManager.default.fileExists(atPath: directory.appendingPathComponent("chunks.jsonl").path)
    }

    // MARK: - the flow's own folder

    @Test(arguments: [".", "./", "./."])
    func aNameThatMeansTheFlowsFolderIsRefusedByNameAndNothingMoves(name: String) async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try put("flow.cat", "mlxflow 0.8\n1. Template \"Hallo\"\n", in: fixture.flowDirectory)
        try put("dokumente/brief.txt", "Sehr geehrte Damen und Herren", in: fixture.flowDirectory)
        let before = snapshot(fixture.base)

        let message = await failure { try await index(name, in: fixture) }

        #expect(message.contains("name setting is malformed"), "\(message)")
        #expect(message.contains("\"\(name)\""), "\(message)")
        #expect(message.contains("isn't an index"), "\(message)")
        #expect(snapshot(fixture.base) == before)
        #expect(!hasTrash(fixture.base))
        #expect(try Data(contentsOf: fixture.flowDirectory.appendingPathComponent("flow.cat"))
                == Data("mlxflow 0.8\n1. Template \"Hallo\"\n".utf8))
    }

    @Test func theRefusalMessageIsExactlyThis() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let message = await failure { try await index(".", in: fixture) }
        #expect(message == String(describing: FlowError.invalidSettings(
            row: "Store Index", setting: "name",
            detail: "\".\" would replace a folder that isn't an index: pick a new name such as `wissen.index`")),
                "\(message)")
    }

    @Test func aSymbolicLinkToTheFlowsFolderIsRefusedAndNothingMoves() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try put("flow.cat", "behalten", in: fixture.flowDirectory)
        try FileManager.default.createSymbolicLink(at: fixture.flowDirectory.appendingPathComponent("schleife"),
                                                   withDestinationURL: fixture.flowDirectory)
        let message = await failure { try await index("schleife", in: fixture) }

        #expect(message != "no error")
        #expect(try String(contentsOf: fixture.flowDirectory.appendingPathComponent("flow.cat"), encoding: .utf8)
                == "behalten")
        #expect(!hasTrash(fixture.base))
        let link = try FileManager.default.destinationOfSymbolicLink(
            atPath: fixture.flowDirectory.appendingPathComponent("schleife").path)
        #expect(link == fixture.flowDirectory.path)
    }

    // MARK: - a folder that isn't an index

    @Test func aFolderHoldingADocumentIsRefusedAndStaysUntouched() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try put("dokumente/brief.txt", "Sehr geehrte Damen und Herren", in: fixture.flowDirectory)
        let before = snapshot(fixture.base)

        let message = await failure { try await index("dokumente", in: fixture) }

        #expect(message.contains("name setting is malformed"), "\(message)")
        #expect(message.contains("\"dokumente\""), "\(message)")
        #expect(snapshot(fixture.base) == before)
        #expect(!hasTrash(fixture.base))
    }

    @Test func aFolderHoldingOnlyAHiddenFolderIsRefused() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try FileManager.default.createDirectory(
            at: fixture.flowDirectory.appendingPathComponent("archive/.versteckt"), withIntermediateDirectories: true)
        try put("archive/.versteckt/note.txt", "caché", in: fixture.flowDirectory)
        let before = snapshot(fixture.base)

        let message = await failure { try await index("archive", in: fixture) }

        #expect(message.contains("name setting is malformed"), "\(message)")
        #expect(snapshot(fixture.base) == before)
        #expect(!hasTrash(fixture.base))
    }

    // MARK: - what is still replaced

    @Test func aFolderHoldingOnlyDSStoreIsReplacedLikeAnEmptyOne() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try put("wissen.index/.DS_Store", "\0", in: fixture.flowDirectory)

        try await index("wissen.index", in: fixture)

        #expect(hasIndex(fixture.flowDirectory.appendingPathComponent("wissen.index")))
        #expect(trashed(fixture.flowDirectory, prefix: "wissen.index", suffix: "/.DS_Store"),
                "\(snapshot(fixture.flowDirectory).keys.sorted())")
    }

    @Test func anEmptyFolderIsReplaced() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try FileManager.default.createDirectory(at: fixture.flowDirectory.appendingPathComponent("leer.index"),
                                                withIntermediateDirectories: true)

        try await index("leer.index", in: fixture)

        #expect(hasIndex(fixture.flowDirectory.appendingPathComponent("leer.index")))
        #expect(snapshot(fixture.flowDirectory).keys.contains { $0.hasPrefix(".trash/leer.index.") })
    }

    @Test func anExistingIndexIsReplacedThroughTrash() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try await index("wissen.index", chunks: ["Erste Fassung"], in: fixture)
        try await Task.sleep(for: .milliseconds(5))

        try await index("wissen.index", chunks: ["Zweite Fassung", "Troisième version"], in: fixture)

        let directory = fixture.flowDirectory.appendingPathComponent("wissen.index")
        let chunks = try String(contentsOf: directory.appendingPathComponent("chunks.jsonl"), encoding: .utf8)
        #expect(chunks.contains("Zweite Fassung") && !chunks.contains("Erste Fassung"))
        #expect(trashed(fixture.flowDirectory, prefix: "wissen.index", suffix: "/manifest.json"))
        #expect(trashed(fixture.flowDirectory, prefix: "wissen.index", suffix: "/chunks.jsonl"))
    }

    @Test func aNewNameIsWritten() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let result = try await index("archiv/dokumente.index", in: fixture)

        let directory = fixture.flowDirectory.appendingPathComponent("archiv/dokumente.index")
        #expect(hasIndex(directory))
        #expect(result.items.first?.path?.standardizedFileURL == directory.standardizedFileURL)
        #expect(!hasTrash(fixture.base))
    }

    /// Out of scope for FX-2: an existing FILE at `name` behaves as before: it goes to `.trash` and the index is written.
    @Test func anExistingFileAtTheNameKeepsTodaysBehaviour() async throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        try put("wissen.index", "kein Ordner", in: fixture.flowDirectory)

        try await index("wissen.index", in: fixture)

        #expect(hasIndex(fixture.flowDirectory.appendingPathComponent("wissen.index")))
        let trashedFiles = snapshot(fixture.flowDirectory).filter { $0.key.hasPrefix(".trash/wissen.index.") }
        #expect(trashedFiles.count == 1)
        #expect(trashedFiles.values.first == Data("kein Ordner".utf8))
    }

    // MARK: - the bundled flows

    nonisolated static let bundled: [(folder: String, file: String, name: String)] = [
        ("Gallery", "16-IngestFolder.cat", "library.index"),
        ("Gallery", "35-WebIngest.cat", "webdocs.index"),
        ("Gallery", "51-InboxIngest.cat", "library.index"),
        ("Workspaces", "ask_your_docs--Ingest.cat", "library.index"),
    ]

    private func bundledText(_ folder: String, _ file: String) throws -> String {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try String(contentsOf: repository.appendingPathComponent("MLXUI/Resources/\(folder)/\(file)"),
                          encoding: .utf8)
    }

    @Test func everyBundledFlowWithAStoreIndexRowStillChecksClean() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["BasicGallery", "Gallery", "Workspaces"] {
            let directory = repository.appendingPathComponent("MLXUI/Resources/\(folder)")
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                guard text.contains("Store Index") else { continue }
                users.append(file)
                let issues = FlowValidator.checkFlow(try CatParser.parseForValidation(text),
                                                     registry: CuratedManifest.installedFlowRegistry())
                #expect(issues.map(\.code) == [], "\(file)")
            }
        }
        #expect(users.sorted() == CatFlowStoreIndexReplaceTests.bundled.map(\.file).sorted(), "\(users)")
    }

    @Test(arguments: CatFlowStoreIndexReplaceTests.bundled.map { "\($0.folder)/\($0.file)/\($0.name)" })
    func aBundledFlowsNameWritesIntoAFreshFolderAndReplacesItsOwnIndex(entry: String) async throws {
        let parts = entry.split(separator: "/").map(String.init)
        let (folder, file, name) = (parts[0], parts[1], parts[2])
        // The name the flow writes on its Store Index row is the one this test uses.
        let text = try bundledText(folder, file)
        let row = try #require(text.split(separator: "\n").first { $0.contains("Store Index") })
        #expect(row.split(separator: " ").last.map(String.init) == name, "\(file): \(row)")

        let fixture = try fixture()
        defer { teardown(fixture) }

        try await index(name, chunks: ["Erste Fassung"], in: fixture)
        let directory = fixture.flowDirectory.appendingPathComponent(name)
        #expect(hasIndex(directory), "\(file)")
        #expect(!hasTrash(fixture.base), "\(file)")
        try await Task.sleep(for: .milliseconds(5))

        try await index(name, chunks: ["Zweite Fassung"], in: fixture)
        #expect(hasIndex(directory), "\(file)")
        #expect(try String(contentsOf: directory.appendingPathComponent("chunks.jsonl"), encoding: .utf8)
                    .contains("Zweite Fassung"))
        #expect(trashed(fixture.flowDirectory, prefix: name, suffix: "/manifest.json"), "\(file)")
    }

    // MARK: - the help

    @MainActor @Test func theHelpSaysTheRowRefusesSuchAName() throws {
        let help = try #require(SettingHelpCatalog.help(for: Row(task: "Store Index"), key: "name",
                                                        catalog: try CatFlowModelRowSettingKeysTests.catalog()))
        #expect(help.howTheRowUsesIt.contains("The row refuses a name that means the flow's own folder, such as `.`, "
            + "or a folder that isn't an index"))
        #expect(help.knownIssues.isEmpty)
    }
}
