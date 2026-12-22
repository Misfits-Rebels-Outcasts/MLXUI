import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// CH-7 (GitHub issue #15) — the module wiring (SDK claim, registry, stage), the Forecast Run screen's view model
/// (decision 8: columns, horizon, band, chart data, the decision 5 table, Export CSV, the truncation note, one-sentence
/// errors) and the gated real-weights probe. Every non-gated test drives `ForecastRunModel` through a stub engine step,
/// so none of them needs the checkpoint.
@MainActor
struct Chronos2ModuleTests {

    // MARK: - The catalog

    private func catalog() throws -> BrowserData {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(
            BrowserData.self, from: Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json")))
    }

    private func chronosEntry() throws -> ModelEntry {
        let all = try catalog().domains.flatMap { $0.allModels }
        return try #require(all.first { $0.hfModelId == "amazon/chronos-2" })
    }

    private func depthEntry() throws -> ModelEntry {
        let all = try catalog().domains.flatMap { $0.allModels }
        return try #require(all.first { $0.family == "depth-anything" })
    }

    private func chatEntry() throws -> ModelEntry {
        let all = try catalog().domains.flatMap { $0.allModels }
        return try #require(all.first { $0.runnerKind == .llm })
    }

    /// A minimal hand-built entry, for the claim cases the catalog does not contain.
    private func entry(family: String, modelType: ModelType, source: ModelSource = .mlx) -> ModelEntry {
        ModelEntry(
            id: "x--\(family)", family: family, displayName: family, paramSize: "0.12B", paramCountB: 0.12,
            modelType: modelType, source: source, format: "mlx-fp32", platforms: ["macOS 14+"],
            minMacOSVersion: "14.0", hfRepo: "x", hfModelId: "x/\(family)", ramGB: 1, downloadSizeGB: 1,
            contextWindow: nil, license: "apache-2.0", licenseUrl: nil, description: nil, summary: nil,
            descriptionSource: nil, architecture: nil, languages: nil, lastUpdated: nil, taskTags: nil,
            benchmarks: nil, speedTokensPerSec: nil, speedHardware: nil, speedEstimated: nil,
            communityDownloads: nil, communityLikes: nil, variants: nil)
    }

    // MARK: - The SDK claim (Trap 11) and the registry

    @Test func sdkClaimsTheChronosEntryExactly() throws {
        let entry = try chronosEntry()
        #expect(Chronos2SDK().claim(entry) == .exact)
        #expect(Chronos2UI().claim(entry) == .exact)
    }

    /// Trap 11: claim by family, never by architecture. The checkpoint's `model_type` is `t5`; every other combination
    /// (wrong family, wrong kind, wrong source) must be refused.
    @Test func sdkDoesNotClaimAnotherFamilyKindOrSource() throws {
        #expect(Chronos2SDK().claim(try depthEntry()) == .no)
        #expect(Chronos2SDK().claim(try chatEntry()) == .no)
        #expect(Chronos2SDK().claim(entry(family: "chronos-2", modelType: .llm)) == .no,
                "the family is right but the kind is not `.forecast`")
        #expect(Chronos2SDK().claim(entry(family: "chronos-2", modelType: .forecast, source: .coreml)) == .no,
                "only the MLX source")
        #expect(Chronos2SDK().claim(entry(family: "chronos", modelType: .forecast)) == .no,
                "the family must be exactly `chronos-2`, not a prefix")
        #expect(Chronos2SDK().claim(entry(family: "chronos-2", modelType: .forecast)) == .exact)
    }

    @Test func registryResolvesTheEntryToTheChronosModule() throws {
        let entry = try chronosEntry()
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: entry)?.descriptor.id == "chronos-2")
        #expect(Chronos2Module.descriptor.packageLicense == "Apache-2.0")
        #expect(Chronos2Module.descriptor.modelTypes == [.forecast])
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    /// The Run sheet opens when `makeStage` succeeds (`MLXUIApp.RunSheetHost`), and `run` refuses with one plain
    /// sentence because a forecast is a table → table transform and `MediaKind` has no table case.
    @Test func makeStageSucceedsAndRunRefusesOnePlainSentence() async throws {
        let entry = try chronosEntry()
        let stage = try Chronos2SDK().makeStage(for: entry, config: .default)
        #expect(stage.accepts == .text && stage.produces == .text)
        #expect(stage.name == "Chronos-2")
        #expect(stage.id == "forecast.\(entry.id)")
        await #expect(throws: Chronos2StageError.notATable) {
            _ = try await stage.run(.text("not a table"), progress: { _ in })
        }
        let sentence = try #require(Chronos2StageError.notATable.errorDescription)
        #expect(sentence.contains("table"))
        #expect(sentence.contains("Forecast"))
    }

    // MARK: - Decision 8's caption

    @Test func theCaptionIsVerbatim() {
        #expect(ForecastRunModel.caption
                == "A forecast is an estimate, not a promise. The shaded band is where the model expects the value to fall most of the time.")
    }

    // MARK: - Seams and helpers

    /// The stub engine: 21 known quantiles per step, `step * 100 + levelIndex + 0.25`, so a cell reveals its level and
    /// the `+ 0.25` proves the CSV write keeps a non-integer `Double`.
    private func stubStep() -> ForecastRunModel.Step {
        { request, _ in
            ForecastRunModelTestsSupport.forecast(for: request)
        }
    }

    private func makeRunModel(step: ForecastRunModel.Step? = nil) -> ForecastRunModel {
        let model = ForecastRunModel(
            modelID: "amazon--chronos-2", displayName: "Chronos-2",
            modelDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("no-such-chronos-\(UUID().uuidString)"))
        model.step = step ?? stubStep()
        return model
    }

    private func temporaryFile(named name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory.appendingPathComponent(name)
    }

    private func writeCSV(_ text: String, name: String = "sales.csv") throws -> URL {
        let url = try temporaryFile(named: name)
        try text.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    private let salesCSV = "month,sales\n2024-01,100\n2024-02,120\n2024-03,140\n2024-04,160\n"

    private func readBack(_ url: URL) throws -> (columns: [String], rows: [[Any?]]) {
        let asset = try TableTool.readCSV(settings: nil, from: url)
        let item = try #require(asset.items.first)
        let path = try #require(item.path)
        return try TableTool.readTable(from: path)
    }

    // MARK: - Loading a table

    @Test func aCSVLoadsItsColumnsAndDefaultsTheTargetToANumericColumn() throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        #expect(model.columns == ["month", "sales"])
        #expect(model.rows.count == 4)
        #expect(model.sourceName == "sales.csv")
        #expect(model.targetColumn == "sales", "the first numeric column, not the month")
        #expect(model.timeColumn == nil)
        #expect(model.timeChoices == [nil, "month", "sales"])
        #expect(model.errorMessage == nil)
    }

    /// Decision 8: the pickers only offer columns that exist. An unknown name is ignored, so the model can never send
    /// an unknown column to CH-6's validator.
    @Test func thePickersOnlyOfferColumnsThatExist() throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("not-a-column")
        #expect(model.targetColumn == "sales")
        model.selectTime("not-a-column")
        #expect(model.timeColumn == nil)
        model.selectTarget("month")
        #expect(model.targetColumn == "month")
        model.selectTime("month")
        #expect(model.timeColumn == "month")
        model.selectTime(nil)
        #expect(model.timeColumn == nil)
        #expect(model.canForecast)
    }

    @Test func aDropOfAnotherFileTypeIsRefusedWithASentence() throws {
        let model = makeRunModel()
        model.drop([URL(fileURLWithPath: "/tmp/notes.txt")])
        #expect(model.errorMessage?.contains(".csv") == true)
        #expect(model.columns.isEmpty)
    }

    @Test func startBeforeATableIsOneSentence() {
        let model = makeRunModel()
        #expect(!model.canForecast)
        model.start()
        #expect(model.errorMessage?.contains("Open a .csv file") == true)
        #expect(!model.isRunning)
    }

    // MARK: - One run: the decision 5 table, band and chart

    @Test func aRunBuildsTheTableAndTheChartForTheDefaultBand() async throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        model.selectTime("month")
        model.setHorizon(2)
        await model.runToCompletion()

        #expect(model.errorMessage == nil)
        #expect(!model.isRunning)
        #expect(model.request?.quantileLevels == [0.1, 0.5, 0.9])
        #expect(model.tableColumns == ["month", "p10", "p50", "p90"])
        #expect(model.tableRows.count == 2)
        let firstRow = try #require(model.tableRows.first, "the run must produce the forecast table")
        let secondRow = try #require(model.tableRows.dropFirst().first)
        #expect((firstRow.first ?? nil) as? String == "2024-05", "the time column continues")
        #expect((secondRow.first ?? nil) as? String == "2024-06")

        let chart = try #require(model.chartData)
        #expect(chart.history.count == 4)
        #expect(chart.median.count == 2)
        #expect(chart.band.count == 2)
        #expect(chart.history.map(\.value) == [100, 120, 140, 160], "the chart's history is the request's values")
        let firstMedian = try #require(chart.median.first)
        let secondMedian = try #require(chart.median.dropFirst().first)
        let firstBand = try #require(chart.band.first)
        #expect(firstMedian.value == 10.25, "step 0, median level index 10, +0.25")
        #expect(secondMedian.value == 110.25)
        #expect(firstBand.lower == 2.25, "step 0, p10 level index 2, +0.25")
        #expect(firstBand.upper == 18.25, "step 0, p90 level index 18, +0.25")
        #expect(chart.label(at: 0) == "2024-01")
        #expect(chart.label(at: 4) == "2024-05", "the forecast continues the time axis")
        #expect(chart.label(at: 5) == "2024-06")
        #expect(model.truncationNote == nil)
    }

    @Test func withoutATimeColumnTheFirstColumnIsStep() async throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        model.setHorizon(3)
        await model.runToCompletion()

        #expect(model.tableColumns == ["step", "p10", "p50", "p90"])
        #expect(model.tableRows.count == 3)
        let firstRow = try #require(model.tableRows.first)
        let lastRow = try #require(model.tableRows.last)
        #expect((firstRow.first ?? nil) as? Int == 1)
        #expect((lastRow.first ?? nil) as? Int == 3)
        let chart = try #require(model.chartData)
        #expect(chart.label(at: 4) == "5", "the step index continues after the history")
        #expect(chart.label(at: 6) == "7")
    }

    @Test func theBandPickerMapsToTheModelsQuantileLevels() async throws {
        #expect(ForecastBand.p10p90.levels == [0.1, 0.5, 0.9])
        #expect(ForecastBand.p5p95.levels == [0.05, 0.5, 0.95])
        #expect(ForecastBand.p10p90.label == "p10–p90")
        #expect(ForecastBand.p5p95.label == "p5–p95")

        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        model.setHorizon(2)
        model.selectBand(.p5p95)
        await model.runToCompletion()
        #expect(model.request?.quantileLevels == [0.05, 0.5, 0.95])
        #expect(model.tableColumns == ["step", "p5", "p50", "p95"])
        let chart = try #require(model.chartData)
        let firstBand = try #require(chart.band.first)
        #expect(firstBand.lower == 1.25, "p5 level index 1, +0.25")
        #expect(firstBand.upper == 19.25, "p95 level index 19, +0.25")
    }

    /// The app's reader returns JSON numbers as `NSNumber`, and Swift bridges `NSNumber(1)` to `Bool` — decision 7
    /// rightly refuses booleans, so a `0`/`1` in a CSV must not be mistaken for one. `ForecastRequest` tells the two
    /// apart, for this screen and the flow row alike.
    @Test func aTargetOfZeroesAndOnesIsNotMistakenForBooleans() async throws {
        let model = makeRunModel()
        model.open(try writeCSV("sales\n1\n0\n2\n3\n"))
        #expect(model.targetColumn == "sales")
        let firstCell: Any? = model.rows.first?.first ?? nil
        #expect(firstCell is NSNumber, "the app's reader gives JSON numbers as NSNumber")
        await model.runToCompletion()
        #expect(model.errorMessage == nil)
        #expect(model.request?.values == [1, 0, 2, 3])
        #expect(model.tableRows.count == 12)
    }

    /// A gap in the history is a gap in the chart: the positions are the request's, so the forecast still starts after
    /// the whole series.
    @Test func aGapStaysAGapInTheChart() async throws {
        let model = makeRunModel()
        model.open(try writeCSV("month,sales\n2024-01,100\n2024-02,\n2024-03,140\n2024-04,160\n"))
        model.selectTarget("sales")
        model.setHorizon(1)
        await model.runToCompletion()
        let chart = try #require(model.chartData)
        #expect(model.request?.values.count == 4)
        #expect(chart.history.count == 3)
        #expect(chart.history.map(\.x) == [0, 2, 3])
        #expect(chart.median.first?.x == 4)
    }

    /// A selection change clears the previous result rather than relabelling it.
    @Test func changingASelectionClearsThePreviousResult() async throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        await model.runToCompletion()
        #expect(model.hasResult)
        model.setHorizon(6)
        #expect(!model.hasResult)
        #expect(model.tableRows.isEmpty)
        model.selectBand(.p5p95)
        model.selectTime("month")
        #expect(!model.hasResult)
    }

    // MARK: - Decision 7's truncation note

    @Test func theTruncationNoteAppearsForThe9000ValueFixture() async throws {
        let floats = try Chronos2Fixtures.floats(
            try Chronos2Fixtures.file(for: "d_long", ["input", "context"]))
        #expect(floats.count == 9000)
        var lines = ["sales"]
        lines.reserveCapacity(9001)
        for value in floats { lines.append(value.isFinite ? String(value) : "") }
        let model = makeRunModel()
        model.open(try writeCSV(lines.joined(separator: "\n") + "\n", name: "d-long.csv"))
        #expect(model.columns == ["sales"])
        model.selectTarget("sales")
        model.setHorizon(4)
        await model.runToCompletion()

        #expect(model.errorMessage == nil)
        #expect(model.request?.droppedPointCount == 808)
        let note = try #require(model.truncationNote)
        #expect(note.contains("8,192"))
        #expect(note.contains("last"))
        #expect(model.tableRows.count == 4, "truncation adds no rows to the table")
        #expect(model.chartData?.history.count == model.request?.observedCount)
    }

    // MARK: - Export CSV

    @Test func exportCSVRoundTripsThroughTheAppReader() async throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        model.setHorizon(3)
        await model.runToCompletion()
        #expect(model.hasResult)

        let exportURL = try temporaryFile(named: "sales-forecast.csv")
        let document = try #require(model.exportDocument())
        try Data(document.text.utf8).write(to: exportURL)
        let written = try Data(contentsOf: exportURL)
        let text = try #require(String(data: written, encoding: .utf8))
        #expect(!text.contains("\r\n"), "LF line endings, so TableTool.readCSV can read the file back")

        let back = try readBack(exportURL)
        #expect(back.columns == model.tableColumns)
        #expect(back.rows.count == 3)
        #expect(back.rows.count == model.tableRows.count)
        for (rowIndex, row) in back.rows.enumerated() where rowIndex < model.tableRows.count {
            let expectedRow = model.tableRows[rowIndex]
            #expect(TableTool.number(row.first ?? nil) == Double(rowIndex + 1))
            for index in 1 ..< min(row.count, model.tableColumns.count) where index < expectedRow.count {
                #expect(TableTool.number(row[index]) == TableTool.number(expectedRow[index]),
                        "row \(rowIndex + 1), column \(model.tableColumns[index])")
            }
        }
        // The stub's known quantiles, independently of the model's own table.
        let firstBackRow = try #require(back.rows.first)
        let thirdBackRow = try #require(back.rows.count >= 3 ? back.rows[2] : nil)
        if firstBackRow.count > 2 {
            #expect(TableTool.number(firstBackRow[2]) == 10.25, "p50 of step 1")
        }
        if thirdBackRow.count > 2 {
            #expect(TableTool.number(thirdBackRow[2]) == 210.25, "p50 of step 3")
        }
    }

    @Test func theTableShowsSevenDigitsAndTheExportKeepsThemAll() async throws {
        #expect(ForecastRunModel.tableCellText(123.45678901234) == "123.4568")
        #expect(ForecastRunModel.tableCellText(1234567.0) == "1234567")
        #expect(ForecastRunModel.tableCellText("2024-05") == "2024-05")
        #expect(ForecastRunModel.tableCellText(3) == "3")
        #expect(try ForecastRunModel.csvText(columns: ["p50"], rows: [[123.45678901234]]).contains("123.45678901234"))
    }

    @Test func exportBeforeARunIsOneSentence() throws {
        let model = makeRunModel()
        model.open(try writeCSV(salesCSV))
        #expect(!model.canExport)
        #expect(model.exportDocument() == nil)
        #expect { try model.csvText() } throws: { error in
            (error as? LocalizedError)?.errorDescription?.contains("Run a forecast first") == true
        }
    }

    @Test func suggestedFileNamesMatchTheSource() {
        #expect(ForecastRunModel.suggestedFileName(sourceName: "sales.csv") == "sales-forecast.csv")
        #expect(ForecastRunModel.suggestedFileName(sourceName: nil) == "forecast.csv")
        #expect(ForecastRunModel.suggestedFileName(sourceName: "") == "forecast.csv")
    }

    // MARK: - A cancelled run never touches the next one

    /// Holds each run until the test lets it go, by the run's horizon.
    private actor Gate {
        private var waiting: [Int: CheckedContinuation<Void, Never>] = [:]
        private var opened: Set<Int> = []
        func wait(_ id: Int) async {
            if opened.contains(id) { return }
            await withCheckedContinuation { waiting[id] = $0 }
        }
        func open(_ id: Int) {
            opened.insert(id)
            waiting.removeValue(forKey: id)?.resume()
        }
        func isWaiting(_ id: Int) -> Bool { waiting[id] != nil }
    }

    @Test func aCancelledRunFinishingLateLeavesTheNextRunAlone() async throws {
        let gate = Gate(), finished = Gate()
        let model = ForecastRunModel(modelID: "m", displayName: "Chronos-2",
                                     modelDirectory: FileManager.default.temporaryDirectory) { request, _ in
            await gate.wait(request.horizon)
            await finished.open(request.horizon)
            return ForecastRunModelTestsSupport.forecast(for: request)
        }
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        model.setHorizon(2)
        model.start()
        while !(await gate.isWaiting(2)) { await Task.yield() }

        model.setHorizon(3)          // cancels the first run
        #expect(!model.isRunning)
        let second = Task { await model.runToCompletion() }
        while !(await gate.isWaiting(3)) { await Task.yield() }

        await gate.open(2)           // the first run now finishes, late
        await finished.wait(2)
        for _ in 0 ..< 50 { await Task.yield() }
        #expect(model.isRunning, "the second run is still going")
        #expect(!model.hasResult)
        model.drop([try writeCSV("other\n1\n2\n3\n")])
        #expect(model.columns == ["month", "sales"], "a file dropped during a run is ignored")

        await gate.open(3)
        await second.value
        #expect(!model.isRunning)
        #expect(model.tableRows.count == 3)
    }

    // MARK: - What real CSVs look like

    /// Excel's "CSV UTF-8" starts with a byte-order mark; it must not become part of the first column's name.
    @Test func aByteOrderMarkIsNotPartOfTheFirstColumnName() throws {
        let model = makeRunModel()
        model.open(try writeCSV("\u{FEFF}month,sales\r\n2024-01,100\r\n2024-02,120\r\n2024-03,140\r\n"))
        #expect(model.columns == ["month", "sales"])
        #expect(model.rows.count == 3)
    }

    @Test func aHeaderWithSpacesForecasts() async throws {
        let model = makeRunModel()
        model.open(try writeCSV("month, sales\n2024-01,100\n2024-02,120\n2024-03,140\n"))
        #expect(model.targetColumn == " sales")
        await model.runToCompletion()
        #expect(model.errorMessage == nil)
        #expect(model.request?.targetColumn == " sales")
    }

    // MARK: - Errors are one plain sentence

    @Test func aNonNumericTargetCellShowsTheRefusalSentence() async throws {
        let model = makeRunModel()
        model.open(try writeCSV("month,sales\n2024-01,not-a-number\n2024-02,120\n2024-03,140\n"))
        model.selectTarget("sales")
        await model.runToCompletion()
        let message = try #require(model.errorMessage)
        #expect(message.contains("isn't a number"))
        #expect(message.contains("row 1"))
        #expect(!model.isRunning)
        #expect(model.tableRows.isEmpty)
    }

    @Test func tooFewObservedValuesShowsTheRefusalSentence() async throws {
        let model = makeRunModel()
        model.open(try writeCSV("month,sales\n2024-01,\n2024-02,\n2024-03,\n"))
        model.selectTarget("sales")
        await model.runToCompletion()
        let message = try #require(model.errorMessage)
        #expect(message.contains("at least 3"))
        #expect(!model.isRunning)
    }

    /// A missing install is one plain sentence from the engine, never a crash: the production `step` refuses before any
    /// booking or model work.
    /// A missing install is one plain sentence from the engine, never a crash: the production `step` refuses before any
    /// booking or model work. (A plain `ForecastRunModel`, so the production engine step is in use.)
    @Test func aMissingInstallIsOnePlainSentence() async throws {
        let model = ForecastRunModel(
            modelID: "amazon--chronos-2", displayName: "Chronos-2",
            modelDirectory: FileManager.default.temporaryDirectory
                .appendingPathComponent("no-such-chronos-\(UUID().uuidString)"))
        model.open(try writeCSV(salesCSV))
        model.selectTarget("sales")
        await model.runToCompletion()
        let message = try #require(model.errorMessage)
        #expect(message.contains("not found"))
        #expect(message.contains("Install the model again"))
        #expect(!model.isRunning)
        #expect(model.tableRows.isEmpty)
    }
}

/// The stub engine's forecast, shared by the suite's closures. `step * 100 + levelIndex + 0.25` makes every cell
/// reveal its step and level, and the `.25` proves the writer keeps a non-integer `Double`.
private enum ForecastRunModelTestsSupport {
    nonisolated static func forecast(for request: ForecastRequest) -> Chronos2Forecast {
        let levels = ForecastRequest.modelQuantileLevels
        let quantiles: [[Double]] = (0 ..< request.horizon).map { step in
            levels.enumerated().map { index, _ in Double(step * 100 + index) + 0.25 }
        }
        return Chronos2Forecast(
            history: request.values, quantiles: quantiles, horizon: request.horizon,
            quantileLevels: levels, droppedPointCount: request.droppedPointCount)
    }
}

// MARK: - The gated real-weights probe (Trap 8)

/// Trap 8: the engine's MLX work must build, evaluate and read on one thread with no `await` between (mlx-swift 0.32's
/// arrays can be thread-bound). This suite runs the production path on the main actor — the worst case — and checks a
/// finite result against the checked-in fixture. Opt-in twice over, the `SAMAudioRealLoadTests` pattern: a skipped
/// suite is not evidence.
@Suite(.enabled(if: Chronos2RealLoad.canRun, "needs MLXUI_TEST_CHRONOS=1 and MLXUI_TEST_CHRONOS_DIR"))
@MainActor
struct Chronos2EngineRealLoadTests {

    private func fixtureARequest() throws -> ForecastRequest {
        let (context, _) = try Chronos2Fixtures.input("a")
        let values = try MLXErrorGuard.read(context, as: Float.self)
        let rows: [[Any?]] = values.map { value in [value.isFinite ? Double(value) : nil] }
        return try ForecastRequest(columns: ["sales"], rows: rows, target: "sales", time: nil,
                                   horizon: 12, quantiles: [0.1, 0.5, 0.9])
    }

    @Test func engineForecastsFixtureAOnTheMainActorWithoutAnMLXError() async throws {
        let directory = try #require(Chronos2RealLoad.directory)
        let request = try fixtureARequest()
        #expect(Thread.isMainThread)
        MLXErrorGuard.installFallback()
        MLXErrorGuard.resetFallbackMessage()

        let forecast = try await Chronos2Engine.forecast(request, modelDirectory: directory)

        #expect(MLXErrorGuard.lastFallbackMessage() == nil, "no MLX error escaped the engine")
        #expect(forecast.horizon == 12)
        #expect(forecast.history.count == 36)
        #expect(forecast.quantiles.count == 12)
        #expect(forecast.quantiles.allSatisfy { $0.count == 21 })
        #expect(forecast.quantiles.flatMap { $0 }.allSatisfy { $0.isFinite }, "every quantile is finite")
        #expect(forecast.quantileLevels == ForecastRequest.modelQuantileLevels)
        #expect(forecast.droppedPointCount == 0)
    }

    /// The fixture's p50 at horizon 12, within the stated tolerance: max |Δ| ≤ 1e-3 absolute or 1e-5 × (the reference's
    /// range), whichever is larger (CH-3's tolerance proposal, the figure CH-5's parity suite uses).
    @Test func theP50MatchesTheCheckedInFixtureAtHorizon12() async throws {
        let directory = try #require(Chronos2RealLoad.directory)
        let request = try fixtureARequest()
        let forecast = try await Chronos2Engine.forecast(request, modelDirectory: directory)

        let reference = try Chronos2Fixtures.floats(
            try Chronos2Fixtures.file(for: "a", ["horizons", "12", "quantiles"]))   // [21, 12], level-major
        #expect(reference.count == 21 * 12)
        let medianIndex = try #require(ForecastRequest.modelQuantileLevels.firstIndex(of: 0.5))
        var maximumDelta: Float = 0
        for step in 0 ..< 12 {
            let expected = reference[medianIndex * 12 + step]
            let actual = Float(forecast.quantiles[step][medianIndex])
            maximumDelta = max(maximumDelta, abs(actual - expected))
        }
        let range = (reference.max() ?? 0) - (reference.min() ?? 0)
        let tolerance = max(1e-3, 1e-5 * range)
        let line = String(format: "CHRONOS ENGINE fixture a h=12 p50 max |Δ| = %.3e (tolerance %.3e)",
                          maximumDelta, tolerance)
        print(line)
        Chronos2Fixtures.record(line)
        #expect(maximumDelta <= tolerance, "p50 h=12 max |Δ| \(maximumDelta) > \(tolerance)")
    }

    /// Across an actor hop too: the engine is a self-contained synchronous MLX call, so a detached task's run is finite.
    @Test func engineForecastsAcrossAnActorHop() async throws {
        let directory = try #require(Chronos2RealLoad.directory)
        let request = try fixtureARequest()
        let forecast = try await Task.detached {
            try await Chronos2Engine.forecast(request, modelDirectory: directory)
        }.value
        #expect(forecast.quantiles.flatMap { $0 }.allSatisfy { $0.isFinite })
        #expect(forecast.quantiles.count == 12)
    }
}
