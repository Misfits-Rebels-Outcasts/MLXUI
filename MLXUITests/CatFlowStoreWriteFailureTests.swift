import Testing
import Foundation
import SQLite3
@testable import MLXUIKit

/// FX-3 (SH-F22, SH-F23): a JSON `replace` puts the new record at the end instead of writing over the record after the
/// match, and a SQLite statement the store can't prepare fails the row with "couldn't prepare SQL" instead of closing the
/// app, leaving the store as it was. Every test works in its own temporary folder.
@Suite(.serialized)
struct CatFlowStoreWriteFailureTests {

    nonisolated static let flow = "f"

    private struct Fixture {
        let base: URL
        let workspace: FlowWorkspace
        let flowDirectory: URL
    }

    private func fixture() throws -> Fixture {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx3-\(UUID().uuidString)")
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let flowDirectory = workspace.directory(for: Self.flow)
        try FileManager.default.createDirectory(at: flowDirectory, withIntermediateDirectories: true)
        return Fixture(base: base, workspace: workspace, flowDirectory: flowDirectory)
    }

    private func teardown(_ fixture: Fixture) { try? FileManager.default.removeItem(at: fixture.base) }

    @discardableResult
    private func write(_ columns: [String], _ rows: [[Any?]], _ settings: String, in fixture: Fixture) throws -> Asset {
        let blobs = fixture.base.appendingPathComponent("eingabe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        let input = Asset(items: [try TableTool.tableItem(columns: columns, rows: rows, in: blobs)])
        return try StoreTool.storeWrite(inputs: [input], settings: settings, workspace: fixture.workspace,
                                        flowID: Self.flow)
    }

    private func failure(_ body: () throws -> Void) -> String {
        do {
            try body()
            return "no error"
        } catch {
            return String(describing: error)
        }
    }

    private let cannotPrepare = String(describing: FlowError.stageFailure(row: "Store Write",
                                                                           message: "couldn't prepare SQL"))

    // MARK: - JSON replace

    private static let seed = """
    {"bestand": [{"id": 1, "stadt": "Köln", "menge": 3},
                 {"id": 2, "stadt": "Bonn", "menge": 12},
                 {"id": 3, "stadt": "Trier", "menge": 20}]}
    """

    private func records(_ url: URL) throws -> [[String: Any]] {
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        return try #require((object as? [String: Any])?["bestand"] as? [[String: Any]])
    }

    private func same(_ a: [String: Any], _ b: [String: Any]) -> Bool { NSDictionary(dictionary: a).isEqual(to: b) }

    @Test(arguments: [1, 2, 3])
    func aJSONReplaceMovesTheMatchingRecordToTheEndAndLeavesTheOthers(id: Int) throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let file = fixture.flowDirectory.appendingPathComponent("lager.json")
        try Data(Self.seed.utf8).write(to: file)
        let before = try records(file)

        try write(["id", "stadt"], [[id, "Ulm"]], "lager.json; table=bestand; mode=replace; key=id", in: fixture)

        let after = try records(file)
        #expect(after.count == 3)
        let others = before.filter { ($0["id"] as? Int) != id }
        #expect(same(after[0], others[0]) && same(after[1], others[1]), "\(after)")
        #expect(same(after[2], ["id": id, "stadt": "Ulm"]), "the new record only, no old columns: \(after[2])")
    }

    @Test func aJSONReplaceWithNoMatchAppendsAndSeveralRowsFoldInOrder() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let file = fixture.flowDirectory.appendingPathComponent("lager.json")
        try Data(Self.seed.utf8).write(to: file)

        try write(["id", "stadt"], [[9, "Jena"], [1, "Ulm"], [3, "Kiel"]],
                  "lager.json; table=bestand; mode=replace; key=id", in: fixture)

        let after = try records(file)
        #expect(after.compactMap { $0["id"] as? Int } == [2, 9, 1, 3], "\(after)")
        #expect(after.compactMap { $0["stadt"] as? String } == ["Bonn", "Jena", "Ulm", "Kiel"])
    }

    @Test func aJSONUpsertAndInsertAreUnchanged() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let file = fixture.flowDirectory.appendingPathComponent("lager.json")
        try Data(Self.seed.utf8).write(to: file)

        try write(["id", "stadt"], [[2, "Ulm"], [9, "Jena"]], "lager.json; table=bestand; mode=upsert; key=id",
                  in: fixture)
        var after = try records(file)
        #expect(after.compactMap { $0["id"] as? Int } == [1, 2, 3, 9])
        #expect(same(after[1], ["id": 2, "stadt": "Ulm", "menge": 12]), "upsert keeps the other columns in place")

        // Insert never looks at the key: a matching id is added again.
        try write(["id", "stadt"], [[1, "Kiel"]], "lager.json; table=bestand; mode=insert; key=id", in: fixture)
        after = try records(file)
        #expect(after.compactMap { $0["id"] as? Int } == [1, 2, 3, 9, 1])
        #expect(same(after[4], ["id": 1, "stadt": "Kiel"]))
    }

    // MARK: - SQLite prepare failures

    private func database(_ fixture: Fixture, name: String = "lager.db",
                          _ statements: String = "CREATE TABLE bestand(id INTEGER, stadt TEXT, menge INTEGER);"
                          + "INSERT INTO bestand VALUES (1,'Köln',3),(2,'Bonn',12),(3,'Trier',20)") throws -> URL {
        let url = fixture.flowDirectory.appendingPathComponent(name)
        var db: OpaquePointer?
        #expect(sqlite3_open(url.path, &db) == SQLITE_OK)
        defer { sqlite3_close(db) }
        #expect(sqlite3_exec(db, statements, nil, nil, nil) == SQLITE_OK, "\(statements)")
        return url
    }

    /// Every row of `table`, ordered by `rowid`, each cell as text (`∅` for NULL).
    private func rows(_ url: URL, table: String = "bestand") -> [[String]] {
        var db: OpaquePointer?
        guard sqlite3_open(url.path, &db) == SQLITE_OK else { return [["open failed"]] }
        defer { sqlite3_close(db) }
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT * FROM \"\(table)\" ORDER BY rowid", -1, &statement, nil) == SQLITE_OK
        else { return [["prepare failed"]] }
        defer { sqlite3_finalize(statement) }
        var out: [[String]] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            out.append((0 ..< sqlite3_column_count(statement)).map { column in
                sqlite3_column_text(statement, column).map { String(cString: $0) } ?? "∅"
            })
        }
        return out
    }

    private let seeded = [["1", "Köln", "3"], ["2", "Bonn", "12"], ["3", "Trier", "20"]]

    @Test(arguments: ["insert", "upsert", "replace"])
    func aColumnTheTableLacksFailsTheRowAndLeavesTheRowsAsTheyWere(mode: String) throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture)

        // `id` 9 matches nothing; `id` 1 matches a row (replace deletes it before the INSERT is prepared).
        for id in [9, 1] {
            let message = failure {
                try write(["id", "zusatz"], [[id, "x"]], "lager.db; table=bestand; mode=\(mode); key=id", in: fixture)
            }
            #expect(message == cannotPrepare, "\(mode) id \(id): \(message)")
            #expect(rows(url) == seeded, "\(mode) id \(id)")
        }
    }

    @Test func aReplaceThatHadAlreadyDeletedTheMatchPutsItBackThroughTheRollback() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture)

        // The first input row replaces row 2 fully; the second names a column the table lacks, so the row fails after
        // the delete and the first replacement have run: all of it is rolled back.
        let message = failure {
            try write(["id", "stadt"], [[2, "Ulm"]], "lager.db; table=bestand; mode=replace; key=id", in: fixture)
            try write(["id", "zusatz"], [[1, "x"]], "lager.db; table=bestand; mode=replace; key=id", in: fixture)
        }
        #expect(message == cannotPrepare, "\(message)")
        #expect(rows(url) == [["1", "Köln", "3"], ["3", "Trier", "20"], ["2", "Ulm", "∅"]],
                "the first write stays, the second is rolled back: \(rows(url))")
    }

    @Test func anUpsertWithOnlyTheKeyColumnFailsWhenARowMatchesAndWritesWhenNoneDoes() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture)

        let message = failure { try write(["id"], [[2]], "lager.db; table=bestand; key=id", in: fixture) }
        #expect(message == cannotPrepare, "\(message)")
        #expect(rows(url) == seeded)

        // No match: the INSERT of the key alone is fine, as before.
        try write(["id"], [[9]], "lager.db; table=bestand; key=id", in: fixture)
        #expect(rows(url) == seeded + [["9", "∅", "∅"]])
    }

    @Test(arguments: ["insert", "upsert", "replace"])
    func aTableNamedLikeAnSQLWordFailsTheRow(mode: String) throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture, name: "wort.db",
                               "CREATE TABLE \"order\"(id INTEGER, stadt TEXT); INSERT INTO \"order\" VALUES (1,'Köln')")

        let message = failure {
            try write(["id", "stadt"], [[1, "Ulm"], [2, "Bonn"]], "wort.db; table=order; mode=\(mode); key=id",
                      in: fixture)
        }
        #expect(message == cannotPrepare, "\(mode): \(message)")
        #expect(rows(url, table: "order") == [["1", "Köln"]], "\(mode)")
    }

    @Test func aFileThatIsNotADatabaseFailsTheRowAndStaysAsItWas() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = fixture.flowDirectory.appendingPathComponent("notiz.db")
        let text = Data("kein Datenbankfile, nur Text, und zwar genug davon, Monsieur.".utf8)
        try text.write(to: url)

        let message = failure { try write(["id"], [[1]], "notiz.db; table=bestand; key=id", in: fixture) }

        #expect(message == cannotPrepare, "\(message)")
        #expect(try Data(contentsOf: url) == text)
    }

    /// A column name with a space never reaches SQLite: the identifier rule refuses it first, with its own message.
    @Test func aColumnNameWithASpaceIsRefusedByTheIdentifierRule() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture)

        let message = failure { try write(["id", "Gesamt Betrag"], [[1, 2]], "lager.db; table=bestand; key=id", in: fixture) }

        #expect(message == "Row Store Write failed: 'Gesamt Betrag' isn't a valid column name", "\(message)")
        #expect(rows(url) == seeded)
    }

    @Test func aSuccessfulSQLiteWriteStillCommits() throws {
        let fixture = try fixture()
        defer { teardown(fixture) }
        let url = try database(fixture)

        try write(["id", "stadt"], [[1, "Ulm"], [9, "Jena"]], "lager.db; table=bestand; key=id", in: fixture)

        #expect(rows(url) == [["1", "Ulm", "3"], ["2", "Bonn", "12"], ["3", "Trier", "20"], ["9", "Jena", "∅"]])
    }

    // MARK: - the bundled flows

    @Test func theBundledFlowsWithAStoreWriteRowStillCheckClean() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["BasicGallery", "Gallery", "Workspaces"] {
            let directory = repository.appendingPathComponent("MLXUI/Resources/\(folder)")
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                guard text.contains("Store Write") else { continue }
                users.append(file)
                let issues = FlowValidator.checkFlow(try CatParser.parseForValidation(text),
                                                     registry: CuratedManifest.installedFlowRegistry())
                #expect(issues.map(\.code) == [], "\(file)")
            }
        }
        #expect(users == ["56-OrderTriageQueue.cat", "58-NightlyLedger.cat"], "\(users)")
    }

    @MainActor @Test func theHelpSaysWhatNowHappens() throws {
        let catalog = try CatFlowModelRowSettingKeysTests.catalog()
        let mode = try #require(SettingHelpCatalog.help(for: Row(task: "Store Write"), key: "mode", catalog: catalog))
        #expect(mode.howTheRowUsesIt.contains("at the end of the table"))
        #expect(mode.knownIssues.isEmpty)
        let key = try #require(SettingHelpCatalog.help(for: Row(task: "Store Write"), key: "key", catalog: catalog))
        #expect(key.knownIssues.isEmpty)
    }
}
