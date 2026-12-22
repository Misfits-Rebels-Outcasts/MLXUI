import Foundation
import Testing
@testable import MLXUIKit

/// CH-9 (GitHub issue #15 decision 9, SPEC-Q279) — the `Forecast` row in AI Workflows: the four tables (`TaskCatalog`,
/// `TaskModels`, the derived pool, `CatalogBridge`), the MLXUI-authored curated manifest, the four decision-9 settings and
/// their refusals, and `RealExecutor.runModel`'s `.forecast` branch.
///
/// No weights: the branch's one engine call goes through `RealExecutor.forecast`, a test-injected closure (the `askLaya`
/// seam), so the forecast is deterministic and the 478 MB checkpoint is never loaded. The issue's Summary flow is run end
/// to end on `MLXUITests/Fixtures/chronos-sales.csv`.
@MainActor
struct Chronos2WorkflowWiringTests {

    private static let display = "Chronos-2"
    private static let hfID = "amazon/chronos-2"
    private static let cardID = "amazon--chronos-2"
    private static let manifestFile = "chronos-2.json"
    private static let fixtureName = "chronos-sales.csv"
    /// CH-2's pin, named by the manifest's notes (decision 9).
    private static let pinnedRevision = "29ec3766d36d6f73f0696f85560a422f50e8498c"
    private static let horizon = 6

    private var repoRoot: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    }

    private func loadCatalog() throws -> [ModelEntry] {
        let url = repoRoot.appendingPathComponent("MLXUI/Resources/browser.json")
        return try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url)).domains.flatMap { $0.allModels }
    }

    private func registry() -> ModelRegistry {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        return registry
    }

    private func claimableIDs(_ catalog: [ModelEntry]) -> Set<String> {
        let registry = registry()
        return Set(catalog.filter { registry.bestModule(for: $0) != nil }.map(\.id))
    }

    private func fixtureURL() -> URL {
        repoRoot.appendingPathComponent("MLXUITests/Fixtures/\(Self.fixtureName)")
    }

    /// The fixture's `month,sales` table as `Read CSV` would produce it (header + coerced cells).
    private func salesTable(in blobDirectory: URL) throws -> (columns: [String], rows: [TableTool.Row]) {
        let text = try String(contentsOf: fixtureURL(), encoding: .utf8)
        let raw = TableTool.parseCSV(text, delimiter: ",").filter { !$0.isEmpty }
        let header = raw[0]
        let rows = raw.dropFirst().map { row in row.map { TableTool.coerce($0) as Any? } }
        return (header, rows)
    }

    private func tableAsset(in blobDirectory: URL) throws -> Asset {
        let table = try salesTable(in: blobDirectory)
        return Asset(items: [try TableTool.tableItem(columns: table.columns, rows: table.rows, in: blobDirectory)])
    }

    private func textAsset(_ text: String = "not a table") -> Asset {
        Asset(items: [Item(kind: .text, value: text, path: nil, sourceText: nil)])
    }

    private func temporaryBlobDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-wiring-\(UUID().uuidString)/blobs")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    // MARK: - The stub engine

    /// What the executor's `forecast` seam was called with.
    private final class ForecastSeen: @unchecked Sendable {
        private let lock = NSLock()
        private var calls: [(modelID: String, request: ForecastRequest)] = []
        func note(_ modelID: String, _ request: ForecastRequest) {
            lock.lock(); calls.append((modelID, request)); lock.unlock()
        }
        var observed: [(modelID: String, request: ForecastRequest)] {
            lock.lock(); defer { lock.unlock() }; return calls
        }
        var callCount: Int { observed.count }
        var last: (modelID: String, request: ForecastRequest)? { observed.last }
    }

    /// `[horizon][21]` in `ForecastRequest.modelQuantileLevels` order: the p10 band at 300+, the median at 310+, the p90
    /// band at 320+, each one higher per future step so the output rows are distinguishable.
    private nonisolated static func stubQuantiles(horizon: Int) -> [[Double]] {
        (0..<horizon).map { step in
            var row = [Double](repeating: 0, count: ForecastRequest.modelQuantileLevels.count)
            row[2] = 300 + Double(step)    // 0.1
            row[10] = 310 + Double(step)   // 0.5
            row[18] = 320 + Double(step)   // 0.9
            return row
        }
    }

    private nonisolated static func stubForecast(_ request: ForecastRequest) -> Chronos2Forecast {
        Chronos2Forecast(history: request.values,
                         quantiles: stubQuantiles(horizon: request.horizon),
                         horizon: request.horizon,
                         quantileLevels: request.quantileLevels,
                         droppedPointCount: request.droppedPointCount)
    }

    private func executor(catalog: [ModelEntry], installed: Set<String>, seen: ForecastSeen,
                          workspace: FlowWorkspace? = nil, flowID: String = "chronos-wiring",
                          blobDirectory: URL? = nil) throws -> RealExecutor {
        let blob: URL
        if let blobDirectory {
            blob = blobDirectory
        } else {
            blob = try temporaryBlobDirectory()
        }
        return RealExecutor(
            workspace: workspace ?? FlowWorkspace(root: blob.deletingLastPathComponent()),
            flowID: flowID,
            blobDirectory: blob,
            makeModelStage: { _, _ in
                throw StageError.unsupportedModel(id: "no stage", kind: .forecast)
            },
            installedModelIDs: installed,
            catalog: catalog,
            forecast: { modelID, request in
                seen.note(modelID, request)
                return Self.stubForecast(request)
            })
    }

    // MARK: - Table 1: the task (decision 9)

    @Test func theForecastRowIsACatalogModelTaskInTheDataFamily() throws {
        let desc = try #require(TaskCatalog.get("Forecast"))
        #expect(desc.accepts == .single(.table))
        #expect(desc.gives == .single(.table))
        #expect(desc.taskClass == .model)
        #expect(desc.refKind == .engine)
        #expect(desc.refName == "engines.forecast.forecast")
        #expect(TaskFamilies.family(of: "Forecast") == "Data")
        #expect(CatParser.taskNames.contains("Forecast"), "the parser's single-word list must know it")
        #expect(TaskModels.runnerKind(forTask: "Forecast") == .forecast)
        #expect(TaskModels.isServedByExecutor("Forecast"), "engines.forecast. is on the served allow-list")
    }

    @Test func theForecastRowParsesFromACatFile() throws {
        let doc = try CatParser.parse("""
        mlxflow 0.8
        1. Read CSV   sales.csv
        2. Forecast   Chronos-2; target=sales; time=month; horizon=6
        3. Chart      kind=line; x=month; y=p50
        """)
        let row = try #require(doc.rows.first { $0.task == "Forecast" })
        #expect(row.model == Self.display)
        #expect(row.settings?.contains("target=sales") == true)
        #expect(row.settings?.contains("time=month") == true)
        #expect(row.settings?.contains("horizon=6") == true)
        #expect(row.refs.isEmpty && !row.chainBreak, "the row is fed by the row above, as the Summary flow writes it")
    }

    // MARK: - Table 2/3: the kind, the prefix and the pool (decision 9)

    @Test func chronosIsTheForecastDefaultAndTheTaskIsAvailable() throws {
        let catalog = try loadCatalog()
        let claimable = claimableIDs(catalog)
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        #expect(card.id == Self.cardID)
        #expect(card.runnerKind == .forecast)
        #expect(card.displayName == Self.display)
        #expect(ModelSupport.unsupportedReason(for: card) == nil)
        #expect(claimable.contains(Self.cardID), "the module claims the card, so it derives")

        let desc = try #require(TaskCatalog.get("Forecast"))
        #expect(TaskAvailability.state(for: desc, catalog: catalog, claimableModelIDs: claimable) == .available)

        let derived = TaskModels.derivedModels(for: "Forecast", catalog: catalog, claimableModelIDs: claimable)
        #expect(derived.map(\.id) == [Self.cardID])
        #expect(TaskModels.models(forTask: "Forecast") == [Self.display])
        #expect(TaskModels.seededModels(forTask: "Forecast") == [Self.display])
        #expect(TaskModels.defaultModel(forTask: "Forecast", catalog: catalog,
                                       claimableModelIDs: claimable) == Self.display)
    }

    /// The append moved no other task's seed: the new pool entry is `Forecast`-only, the card derives for no other task,
    /// and every other task's default still equals the first runnable name its own pool seeds (the pool order is what
    /// `defaultModel(forTask:)` walks — so an accidental append to another pool would fail here).
    @Test func appendingTheForecastPoolMovesNoOtherTasksDefault() throws {
        let catalog = try loadCatalog()
        let claimable = claimableIDs(catalog)
        let modelTasks = TaskCatalog.allTasks().map(\.name)
            .filter { TaskModels.runnerKind(forTask: $0) != nil }
        #expect(modelTasks.contains("Forecast"))

        for task in modelTasks where task != "Forecast" {
            #expect(!TaskModels.models(forTask: task).contains(Self.display),
                    "\(task)'s pool must not name Chronos-2")
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
            #expect(!derived.contains { $0.modelEntry?.id == Self.cardID },
                    "\(task) must not offer Chronos-2")
            let expected = TaskModels.models(forTask: task)
                .first { name in derived.contains { $0.displayName == name } }
                ?? derived.first?.displayName
            #expect(TaskModels.defaultModel(forTask: task, catalog: catalog,
                                            claimableModelIDs: claimable) == expected,
                    "\(task)'s seed moved")
            #expect(TaskModels.defaultModel(forTask: task, catalog: catalog,
                                            claimableModelIDs: claimable) != Self.display,
                    "\(task)'s seed became Chronos-2")
        }

        // The seeds the rest of the catalog is built around, named so a regression here is readable (decision 9: the
        // append is last, so none of these moves).
        #expect(TaskModels.defaultModel(forTask: "Generate", catalog: catalog, claimableModelIDs: claimable) == "Ministral 3B")
        #expect(TaskModels.defaultModel(forTask: "Classify", catalog: catalog, claimableModelIDs: claimable) == "Laya 0.4B")
        #expect(TaskModels.defaultModel(forTask: "Transcribe", catalog: catalog, claimableModelIDs: claimable) == "Whisper Tiny")
        #expect(TaskModels.defaultModel(forTask: "Redact", catalog: catalog, claimableModelIDs: claimable) == "Privacy Filter")
        #expect(TaskModels.defaultModel(forTask: "Align", catalog: catalog, claimableModelIDs: claimable) == "Qwen3 Aligner 0.6B")
    }

    // MARK: - Table 4: the bridge (decision 9, appended last)

    @Test func theBridgeResolvesTheNameTheCatWrites() throws {
        let catalog = try loadCatalog()
        let entry = try #require(CatalogBridge.entry(for: Self.display))
        #expect(entry.pinnedID == Self.hfID)
        #expect(entry.candidates == [Self.hfID])
        #expect(entry.equivalence == .same)
        #expect(entry.manifestFile == Self.manifestFile)
        #expect(entry.modelType == nil)
        #expect(CatalogBridge.entries.last?.display == Self.display, "the row is appended last (trap 12)")

        switch CatalogBridge.resolve(Self.display, catalog: catalog) {
        case .runnable(let slot, let equivalence, let note):
            #expect(slot.modelEntry?.hfModelId == Self.hfID)
            #expect(slot.modelEntry?.runnerKind == .forecast)
            #expect(equivalence == .same)
            #expect(note == nil)
        case .notRunnable(let display, let reason, _):
            Issue.record("\(display) should resolve: \(reason)")
        }
        #expect(CatalogBridge.entry(forCandidate: Self.hfID, modelType: .forecast)?.display == Self.display)
        #expect(CatalogBridge.entries.filter { $0.candidates.contains(Self.hfID) }.count == 1)
    }

    // MARK: - The curated manifest (decision 9)

    @Test func theManifestLoadsFromTheAppBundleAndDeclaresTheFourSettings() throws {
        let manifest = try #require(CuratedManifest.load(manifestFile: Self.manifestFile),
                                    "chronos-2.json must ship in the app bundle")
        #expect(manifest.id == Self.hfID)
        #expect(manifest.display == Self.display)
        #expect(manifest.kind == "local")
        #expect(manifest.engine == "mlx-forecast")
        #expect(manifest.tasks == ["Forecast"])
        #expect(manifest.settings.keys.sorted() == ["horizon", "quantiles", "target", "time"])
        #expect(manifest.settings["target"]?.type == "string")
        #expect(manifest.settings["time"]?.type == "string")
        #expect(manifest.settings["horizon"]?.type == "number")
        #expect(manifest.settings["horizon"]?.min == 1)
        #expect(manifest.settings["horizon"]?.max == 1_024)
        #expect(manifest.settings["quantiles"]?.defaultValue?.settingString == "0.1,0.5,0.9")

        let raw = try String(contentsOf: repoRoot.appendingPathComponent(
            "MLXUI/Resources/CatFlow/models/\(Self.manifestFile)"), encoding: .utf8)
        #expect(raw.contains("\"license\": \"apache-2.0\""))
        #expect(raw.contains(Self.pinnedRevision), "the manifest names the pinned revision")
        #expect(raw.contains("SPEC-Q279"))
    }

    @Test func manifestResourcesMatchTheCatalogEntry() throws {
        let manifest = try #require(CuratedManifest.load(manifestFile: Self.manifestFile))
        let card = try #require(try loadCatalog().first { $0.hfModelId == Self.hfID })
        #expect(manifest.resources?.ramGB == card.ramGB)
        #expect(manifest.resources?.diskGB == card.downloadSizeGB)
    }

    // MARK: - The row path (decision 9)

    @Test func theRowWritesTheDecisionFiveTableWithoutTheHistory() async throws {
        let catalog = try loadCatalog()
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        let blob = try temporaryBlobDirectory()
        let seen = ForecastSeen()
        let exec = try executor(catalog: catalog, installed: [card.id], seen: seen)
        let table = try tableAsset(in: blob)

        let output = try await exec.execute(
            path: "2",
            row: Row(task: "Forecast", model: Self.display,
                     settings: "target=sales; time=month; horizon=6"),
            inputs: [table], transcript: nil, context: nil, usedFlowContent: nil)

        let call = try #require(seen.last)
        #expect(call.modelID == Self.cardID, "the branch loads the row's catalog card")
        #expect(call.request.targetColumn == "sales")
        #expect(call.request.timeColumn == "month")
        #expect(call.request.horizon == 6)
        #expect(call.request.quantileLevels == [0.1, 0.5, 0.9])
        #expect(call.request.values.count == 12)

        let item = try #require(output.items.first)
        #expect(item.kind == .table)
        let path = try #require(item.path)
        let result = try TableTool.readTable(from: path)
        #expect(result.columns == ["month", "p10", "p50", "p90"], "decision 5's columns, and no history")
        #expect(result.rows.count == 6, "one row per future step")
        // The time column continues the history: 2024-12 → 2025-01.
        #expect(result.rows.first?[0] as? String == "2025-01")
        #expect(result.rows.last?[0] as? String == "2025-06")
        // Values are in the target column's units, as Doubles, no rounding.
        #expect(TableTool.number(result.rows[0][1]) == 300)
        #expect(TableTool.number(result.rows[0][2]) == 310)
        #expect(TableTool.number(result.rows[0][3]) == 320)
        #expect(TableTool.number(result.rows[5][2]) == 315)
    }

    @Test func aRowNeedsExactlyOneTableInput() async throws {
        let catalog = try loadCatalog()
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        let seen = ForecastSeen()
        let exec = try executor(catalog: catalog, installed: [card.id], seen: seen)
        let blob = try temporaryBlobDirectory()
        let row = Row(task: "Forecast", model: Self.display, settings: "target=sales; horizon=6")

        for inputs in [[], [try tableAsset(in: blob), try tableAsset(in: blob)]] as [[Asset]] {
            do {
                _ = try await exec.execute(path: "2", row: row, inputs: inputs,
                                           transcript: nil, context: nil, usedFlowContent: nil)
                Issue.record("\(inputs.count) inputs must be refused")
            } catch let error as FlowError {
                guard case .badInputCardinality(let path, let expected, let got) = error else {
                    Issue.record("expected badInputCardinality, got \(error)")
                    continue
                }
                #expect(path == "2")
                #expect(expected == "a table input")
                #expect(got == inputs.count)
            }
        }

        // A non-table item refuses with a plain sentence, never a crash.
        do {
            _ = try await exec.execute(path: "2", row: row, inputs: [textAsset()],
                                       transcript: nil, context: nil, usedFlowContent: nil)
            Issue.record("a text input must be refused")
        } catch {
            let sentence = String(describing: error)
            #expect(sentence.contains("2"))
            #expect(sentence.contains("table input"))
        }
        #expect(seen.callCount == 0, "no refusal may reach the engine")
    }

    /// The refusal list decision 9 names, each with a sentence naming the row and the offending thing. The table is the
    /// fixture's, so `target=nope` has somewhere to be wrong. No refusal reaches the engine.
    @Test func everyBadSettingIsRefusedByItsOwnNameBeforeAnyEngineWork() async throws {
        let catalog = try loadCatalog()
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        let seen = ForecastSeen()
        let exec = try executor(catalog: catalog, installed: [card.id], seen: seen)
        let blob = try temporaryBlobDirectory()

        let cases: [(settings: String, offending: String)] = [
            ("horizon=6; time=month", "target="),                 // missing target= (required)
            ("target=sales; time=month", "horizon="),              // missing horizon= (required)
            ("target=sales; horizon=0", "1 to 1024"),              // horizon too small
            ("target=sales; horizon=1025", "1 to 1024"),           // horizon too large
            ("target=nope; horizon=6", "nope"),                    // unknown column
            ("target=sales; horizon=6; quantiles=0.33", "0.33"),   // unsupported level
            ("target=sales; horizon=6; foo=1", "foo"),             // unknown key
            ("target=unit sales; horizon=6", "`sales` on its own"), // an unquoted name with a space
        ]
        for (settings, offending) in cases {
            do {
                _ = try await exec.execute(
                    path: "2", row: Row(task: "Forecast", model: Self.display, settings: settings),
                    inputs: [try tableAsset(in: blob)], transcript: nil, context: nil, usedFlowContent: nil)
                Issue.record("\(settings) must fail the row")
            } catch {
                let sentence = String(describing: error)
                #expect(sentence.contains("Row 2"), "the sentence names the row: \(sentence)")
                #expect(sentence.contains(offending), "the sentence names `\(offending)`: \(sentence)")
            }
        }
        #expect(seen.callCount == 0, "a bad setting is refused before any model work (decision 7)")
    }

    @Test func theUnknownKeyRefusalListsTheFourSettings() async throws {
        let catalog = try loadCatalog()
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        let seen = ForecastSeen()
        let exec = try executor(catalog: catalog, installed: [card.id], seen: seen)
        do {
            _ = try await exec.execute(
                path: "2", row: Row(task: "Forecast", model: Self.display,
                                    settings: "target=sales; horizon=6; speed=2"),
                inputs: [try tableAsset(in: try temporaryBlobDirectory())],
                transcript: nil, context: nil, usedFlowContent: nil)
            Issue.record("speed= must be refused")
        } catch {
            let sentence = String(describing: error)
            #expect(sentence.contains("speed"))
            #expect(sentence.contains("target="))
            #expect(sentence.contains("horizon="))
            #expect(sentence.contains("time="))
            #expect(sentence.contains("quantiles="))
        }
        #expect(seen.callCount == 0)
    }

    // MARK: - The issue's Summary flow, end to end

    /// The Summary flow, run through the real interpreter with the stub engine and the fixture CSV:
    ///
    ///     1. Read CSV          sales.csv
    ///     2. Forecast          Chronos-2; target=sales; time=month; horizon=6
    ///     3. Chart             kind=line; x=month; y=p50
    ///     4. Save Image        sales-forecast.png
    ///     5. Table to Text (2) format=csv
    ///     6. Save Text         sales-forecast.csv
    ///
    /// Done when the chart PNG exists and the saved CSV's header is decision 5's `month,p10,p50,p90`.
    @Test func theSummaryFlowWritesTheChartAndTheForecastCSV() async throws {
        let catalog = try loadCatalog()
        let card = try #require(catalog.first { $0.hfModelId == Self.hfID })
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-flow-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let flowID = "chronos-summary"
        let workspace = FlowWorkspace(root: root)
        let flowDirectory = workspace.directory(for: flowID)
        try FileManager.default.createDirectory(at: flowDirectory, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: fixtureURL(),
                                         to: flowDirectory.appendingPathComponent("sales.csv"))

        let seen = ForecastSeen()
        let blob = try temporaryBlobDirectory()
        let exec = try executor(catalog: catalog, installed: [card.id], seen: seen,
                                workspace: workspace, flowID: flowID, blobDirectory: blob)

        let doc = try CatParser.parse("""
        mlxflow 0.8
        1. Read CSV               sales.csv
        2. Forecast               Chronos-2; target=sales; time=month; horizon=6
        3. Chart                  kind=line; x=month; y=p50
        4. Save Image             sales-forecast.png

        5. Table to Text   (2)    format=csv
        6. Save Text              sales-forecast.csv
        """)

        let context = FlowRunner.RunContext(flowID: flowID, workspace: workspace,
                                           blobDirectory: blob, executor: exec)
        var failure: String?
        for await event in FlowRunner().run(doc, context: context) {
            if case .failed(_, let error) = event { failure = "\(error)" }
        }
        if let failure { print("CHRONOSFLOW failure: \(failure)") }
        #expect(failure == nil, "\(failure ?? "")")

        let call = try #require(seen.last, "the Forecast row ran through the stub engine")
        #expect(call.modelID == Self.cardID)
        #expect(call.request.horizon == 6)

        // The chart: a real image item written to the flow's folder.
        let chartURL = try workspace.resolve("sales-forecast.png", flowID: flowID)
        #expect(FileManager.default.fileExists(atPath: chartURL.path), "the Summary flow saves the chart")
        let chartData = try Data(contentsOf: chartURL)
        #expect(chartData.count > 0)

        // The CSV: Table to Text (2) renders the forecast table; Save Text writes it.
        let csvURL = try workspace.resolve("sales-forecast.csv", flowID: flowID)
        let csv = try String(contentsOf: csvURL, encoding: .utf8)
        let lines = csv.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        #expect(lines.first == "month,p10,p50,p90", "decision 5's columns: \(csv)")
        #expect(lines.count == 1 + Self.horizon, "one data row per future step: \(csv)")
        guard lines.count >= 1 + Self.horizon else { return }
        #expect(lines[1].hasPrefix("2025-01,"), "the time column continues the history: \(csv)")
        #expect(lines[6].hasPrefix("2025-06,"))
    }

    // MARK: - The spec mark (decision 9)

    /// The issue asks for the Swift task row and the executor branch to be marked `// SPEC-Q279`, the `FA-R2` check's shape.
    @Test func theCatalogRowAndTheExecutorBranchCarryTheMark() throws {
        let sites = [
            ("MLXUI/FlowKit/TaskCatalog.swift", #"TaskDescriptor("Forecast""#),
            ("MLXUI/FlowKit/RealExecutor.swift", #"if desc.refName == "engines.forecast.forecast""#),
        ]
        for (file, anchor) in sites {
            let source = try String(contentsOf: repoRoot.appendingPathComponent(file), encoding: .utf8)
            let lines = source.components(separatedBy: "\n").filter { $0.contains(anchor) }
            #expect(lines.count == 1, "\(file): expected exactly one line with \(anchor)")
            #expect(lines.allSatisfy { $0.contains("// SPEC-Q279") },
                    "\(file): the Forecast line lacks `// SPEC-Q279`")
        }
    }
}
