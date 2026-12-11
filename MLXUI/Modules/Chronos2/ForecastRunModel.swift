import Foundation
import AppKit
import CoreFoundation
import UniformTypeIdentifiers

/// The two quantile bands decision 8 offers. The band picker only chooses which of the model's 21 levels are requested
/// (and so which columns the table has and which quantiles the chart shades); it never changes the model.
nonisolated enum ForecastBand: String, CaseIterable, Identifiable, Sendable {
    case p10p90
    case p5p95

    var id: String { rawValue }

    /// What the picker shows.
    var label: String {
        switch self {
        case .p10p90: return "p10–p90"
        case .p5p95: return "p5–p95"
        }
    }

    /// The requested quantile levels, in decision 5's default order (low, median, high).
    var levels: [Double] {
        switch self {
        case .p10p90: return [0.1, 0.5, 0.9]
        case .p5p95: return [0.05, 0.5, 0.95]
        }
    }

    var lowLevel: Double { levels[0] }
    var medianLevel: Double { 0.5 }
    var highLevel: Double { levels[2] }
}

/// Everything the chart draws, pre-computed so the view only maps it to marks and a test can check it without rendering.
nonisolated struct ForecastChartData: Sendable, Equatable {
    nonisolated struct Point: Sendable, Equatable, Identifiable {
        let id: String
        /// Position along the combined history + forecast series.
        let x: Int
        let value: Double
    }

    nonisolated struct BandPoint: Sendable, Equatable, Identifiable {
        let id: String
        let x: Int
        let lower: Double
        let upper: Double
    }

    /// The observed history, one point per non-missing value (`x` counts the whole series, gaps included).
    let history: [Point]
    /// The median (`p50`) forecast, one point per future step.
    let median: [Point]
    /// The shaded band, one span per future step.
    let band: [BandPoint]
    /// The axis label for each `x` position: the time column's value when one was picked, else the step number.
    let labels: [String]

    func label(at x: Int) -> String {
        labels.indices.contains(x) ? labels[x] : ""
    }

    var isEmpty: Bool { median.isEmpty }
}

/// CH-7 — the Chronos-2 Run screen's view model (decision 8). `@MainActor @Observable`; the view only binds to it.
///
/// One place owns the whole screen:
///  * open (or drop) a `.csv` through the app's own reader (`TableTool.readCSV`, so column coercion matches a flow's
///    Read CSV), then pick the target column and, optionally, the time column from the columns that exist;
///  * horizon 1–1,024 (default 12 — the issue names no default) and the p10–p90 / p5–p95 band;
///  * **Forecast** — the model call runs off the main actor through the injected `step`; no Stop (one run is well
///    under a second);
///  * a chart's worth of history / median / band data, the decision 5 table, and the truncation note;
///  * **Export CSV** through the app's own table writer (`TableTool.tableToText(format: "csv")`), which round-trips
///    through `TableTool.readCSV`;
///  * errors are one plain sentence, never a raw dump.
///
/// Tests drive the same class with a stub `step`, so none of the UI tests needs the checkpoint.
@MainActor @Observable
final class ForecastRunModel {

    /// The engine seam. The default runs the production engine on the installed folder; tests inject a stub.
    typealias Step = @Sendable (ForecastRequest, URL) async throws -> Chronos2Forecast

    /// The issue names no horizon default; 12 is a sensible monthly series. `// implementer's call, pending owner confirmation`
    static let defaultHorizon = 12
    static let horizonRange = 1 ... 1024

    /// Decision 8's caption, verbatim.
    static let caption = "A forecast is an estimate, not a promise. The shaded band is where the model expects the "
        + "value to fall most of the time."

    static let readableExtensions: Set<String> = ["csv"]

    let modelID: String
    let displayName: String
    /// The installed checkpoint folder; the engine checks it and reports a plain sentence when it is missing.
    let modelDirectory: URL

    /// The per-run engine seam (see the type note).
    @ObservationIgnored var step: Step

    // MARK: - The loaded table

    private(set) var sourceName: String?
    private(set) var columns: [String] = []
    private(set) var rows: [[Any?]] = []

    // MARK: - Selections (decision 8)

    private(set) var targetColumn: String?
    private(set) var timeColumn: String?
    private(set) var horizon = ForecastRunModel.defaultHorizon
    private(set) var band = ForecastBand.p10p90

    // MARK: - One run's result

    private(set) var forecast: Chronos2Forecast?
    private(set) var request: ForecastRequest?
    private(set) var tableColumns: [String] = []
    private(set) var tableRows: [[Any?]] = []
    private(set) var chartData: ForecastChartData?
    private(set) var truncationNote: String?
    private(set) var errorMessage: String?
    private(set) var isRunning = false

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var accessingScopedResource = false
    @ObservationIgnored private var sourceURL: URL?

    init(modelID: String, displayName: String, modelDirectory: URL,
         step: @escaping Step = { request, directory in
             try await Chronos2Engine.forecast(request, modelDirectory: directory)
         }) {
        self.modelID = modelID
        self.displayName = displayName
        self.modelDirectory = modelDirectory
        self.step = step
    }

    // MARK: - Derived state

    var hasTable: Bool { !columns.isEmpty }

    /// The Time picker's choices: "None" (`nil`) plus every column that exists.
    var timeChoices: [String?] {
        var choices: [String?] = [nil]
        choices.append(contentsOf: columns.map { $0 })
        return choices
    }

    var canForecast: Bool {
        !isRunning && !columns.isEmpty && targetColumn != nil
    }

    var hasResult: Bool { forecast != nil }

    var canExport: Bool { !isRunning && hasResult && !tableColumns.isEmpty }

    /// The truncation note decision 7 asks the Run screen to show; `nil` when nothing was dropped.
    static func truncationSentence(droppedPointCount: Int) -> String? {
        guard droppedPointCount > 0 else { return nil }
        return "This series was longer than 8,192 values, so only its last 8,192 were used."
    }

    // MARK: - Opening a table

    /// Open a `.csv` with the app's own reader (the same `TableTool.readCSV` a flow's Read CSV row uses, so cells are
    /// coerced the same way). A failure is one plain sentence; the previous table is left untouched.
    func open(_ url: URL) {
        reset()
        releaseSource()
        sourceURL = url
        accessingScopedResource = url.startAccessingSecurityScopedResource()
        do {
            let table = try Self.readTable(from: url)
            guard !table.columns.isEmpty else {
                throw ForecastError.message("That CSV has no columns — it needs a header row with a column to forecast.")
            }
            columns = table.columns
            rows = table.rows
            // Default the target to the first column that holds numbers (a `month,sales` CSV should not default to
            // the month); fall back to the first column. `// implementer's call, pending owner confirmation`
            targetColumn = Self.firstNumericColumn(columns: table.columns, rows: table.rows) ?? table.columns.first
            timeColumn = nil
            sourceName = url.lastPathComponent
        } catch {
            errorMessage = Self.sentence(for: error)
        }
    }

    /// Drop one `.csv`. Other types are refused with a sentence rather than silently ignored.
    func drop(_ urls: [URL]) {
        guard let url = urls.first else { return }
        guard Self.readableExtensions.contains(url.pathExtension.lowercased()) else {
            errorMessage = "Drop a .csv file — other file types aren't read here."
            return
        }
        open(url)
    }

    func clear() {
        reset()
        releaseSource()
        columns = []
        rows = []
        targetColumn = nil
        timeColumn = nil
        sourceName = nil
    }

    func teardown() {
        task?.cancel()
        task = nil
        releaseSource()
    }

    /// The CSV read with the app's own tool, on a temporary **copy** of the file.
    ///
    /// `TableTool.readCSV` builds a `.table-scratch` folder beside its input; a sandboxed Run sheet's open panel grants
    /// access to the selected file, not to a new sibling folder, so reading the original in place would fail on a real
    /// user's CSV. The bytes are read first (the granted access), then the app's own reader runs on the copy in the
    /// app's temporary directory, so the parse and cell coercion are exactly a flow's Read CSV. Every failure becomes
    /// one plain sentence.
    nonisolated static func readTable(from url: URL) throws -> (columns: [String], rows: [[Any?]]) {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw ForecastError.message("That file couldn't be read — check that it is a CSV you can open.")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-import-\(UUID().uuidString)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        } catch {
            throw ForecastError.message("That file couldn't be prepared for reading — try again.")
        }
        defer { try? FileManager.default.removeItem(at: directory) }
        // `TableTool.readCSV`'s parser walks `[Character]`, where `\r\n` is one grapheme it does not split on (the same
        // reason `TableTool.parseDelimitedTable` normalises line endings first), so a CRLF CSV — the usual Excel and R
        // export — would never split into rows. Normalise the imported copy to LF so the app's reader sees one table;
        // the parser and `coerce` are still the app's own.
        guard let text = String(data: data, encoding: .utf8) else {
            throw ForecastError.message("That file isn't UTF-8 text — save it as a UTF-8 CSV and try again.")
        }
        let normalized = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let copy = directory.appendingPathComponent("table.csv")
        do {
            try normalized.write(to: copy, atomically: true, encoding: .utf8)
        } catch {
            throw ForecastError.message("That file couldn't be prepared for reading — try again.")
        }
        let asset: Asset
        do {
            asset = try TableTool.readCSV(settings: nil, from: copy)
        } catch {
            throw ForecastError.message(
                "That file couldn't be read as a CSV table — save it as UTF-8 CSV and try again.")
        }
        guard let item = asset.items.first, item.kind == .table, let tableURL = item.path else {
            throw ForecastError.message("That file isn't a CSV table the app can read.")
        }
        do {
            return try TableTool.readTable(from: tableURL)
        } catch {
            throw ForecastError.message("That file isn't a table the app can read — save it as CSV and try again.")
        }
    }

    /// A table cell from the app's reader as the Swift value `ForecastRequest` documents: JSON numbers become `Int` or
    /// `Double`, a JSON `true`/`false` is left as `NSNumber` (decision 7 refuses booleans as target values), and
    /// everything else is passed through. Only `NSNumber` cells change.
    nonisolated static func normalizedCell(_ cell: Any?) -> Any? {
        guard let cell, let number = cell as? NSNumber else { return cell }
        // A real JSON boolean decodes to a CFBoolean-backed number; `cell is Bool` alone cannot tell it apart from a
        // numeric 0 or 1 (Swift bridges `NSNumber(1)` to `Bool`).
        if CFGetTypeID(number) == CFBooleanGetTypeID() { return cell }
        let value = number.doubleValue
        if value.rounded() == value, value >= Double(Int.min), value <= Double(Int.max) {
            return Int(value)
        }
        return value
    }

    /// The first column with a numeric cell in its first rows (the sensible default target), or `nil`.
    nonisolated static func firstNumericColumn(columns: [String], rows: [[Any?]]) -> String? {
        for (index, column) in columns.enumerated() {
            for row in rows.prefix(32) where index < row.count {
                if let cell = row[index], TableTool.number(cell) != nil { return column }
            }
        }
        return nil
    }

    // MARK: - Selections

    /// Pick a target column. Only a column that exists can be selected; an unknown name is ignored (the picker never
    /// offers one, so this is only a guard for a hand-built model).
    func selectTarget(_ column: String?) {
        guard let column else {
            if targetColumn != nil { targetColumn = nil; invalidateResult() }
            return
        }
        guard columns.contains(column) else { return }
        guard column != targetColumn else { return }
        targetColumn = column
        invalidateResult()
    }

    /// Pick the optional time column. `nil` means "None" (the output table's first column is then `step`).
    func selectTime(_ column: String?) {
        guard let column else {
            if timeColumn != nil { timeColumn = nil; invalidateResult() }
            return
        }
        guard columns.contains(column) else { return }
        guard column != timeColumn else { return }
        timeColumn = column
        invalidateResult()
    }

    func setHorizon(_ value: Int) {
        let clamped = min(max(value, Self.horizonRange.lowerBound), Self.horizonRange.upperBound)
        guard clamped != horizon else { return }
        horizon = clamped
        invalidateResult()
    }

    /// Change the band. The next Forecast requests the new levels; the previous result is cleared rather than relabelled.
    func selectBand(_ band: ForecastBand) {
        guard band != self.band else { return }
        self.band = band
        invalidateResult()
    }

    // MARK: - One run

    /// Forecast the selected target. The request is validated by CH-6 before any model work, so every refusal is one
    /// plain sentence and nothing is loaded. The run itself hops off the main actor and books its memory in the engine.
    func start() {
        guard !isRunning else { return }
        invalidateResult()
        guard let targetColumn, columns.contains(targetColumn) else {
            errorMessage = "Open a .csv file and pick the column to forecast first."
            return
        }
        let request: ForecastRequest
        do {
            // The app's table reader round-trips through JSON, so every number arrives as `NSNumber` — and
            // `NSNumber(1)` bridges to `Bool`, which decision 7 rightly refuses. Normalise the cells back to the Swift
            // values `ForecastRequest` documents (Int / Double / String / nil) before CH-6 validates them.
            let normalizedRows = rows.map { row in row.map { Self.normalizedCell($0) } }
            request = try ForecastRequest(columns: columns, rows: normalizedRows, target: targetColumn,
                                          time: timeColumn, horizon: horizon, quantiles: band.levels)
        } catch {
            errorMessage = Self.sentence(for: error)
            return
        }
        self.request = request
        truncationNote = Self.truncationSentence(droppedPointCount: request.droppedPointCount)
        isRunning = true
        let step = self.step
        let directory = modelDirectory
        task = Task {
            do {
                // MLX-ERR-2: a Run UI never reports success for a run in which MLX's fallback fired.
                let produced = try await MLXErrorGuard.guardedRun {
                    // SC-5a: a load made inside a Run window's run is a Run window's (the engine's booking reads this).
                    try await MemoryBudget.RunWindowScope.$holder.withValue(.runWindow) {
                        try await Self.runStep(request, at: directory, step: step)
                    }
                }
                guard !Task.isCancelled else {
                    self.finishWithoutResult()
                    return
                }
                self.apply(produced, to: request)
            } catch {
                if error is CancellationError || Task.isCancelled {
                    self.finishWithoutResult()
                } else {
                    self.errorMessage = Self.sentence(for: error)
                    self.isRunning = false
                }
            }
        }
    }

    /// Start a run and wait for it to finish (the tests' seam). The view calls `start()` and observes the state; awaiting
    /// the run's task avoids a wall-clock poll, which matters when other main-actor work (a real-weights probe) delays it.
    func runToCompletion() async {
        start()
        await task?.value
    }

    /// The step runs on the concurrent pool, so the window keeps drawing and the run never blocks the main actor.
    @concurrent nonisolated private static func runStep(
        _ request: ForecastRequest, at directory: URL, step: Step
    ) async throws -> Chronos2Forecast {
        try await step(request, directory)
    }

    /// Turn one run into the table, chart data and note decision 8 shows.
    private func apply(_ produced: Chronos2Forecast, to request: ForecastRequest) {
        guard produced.quantiles.count == request.horizon,
              produced.quantiles.allSatisfy({ $0.count == ForecastRequest.modelQuantileLevels.count }) else {
            errorMessage = "The forecast came back with the wrong number of steps — try again."
            isRunning = false
            return
        }
        let table = ForecastResult.table(for: request, quantiles: produced.quantiles)
        tableColumns = table.columns
        tableRows = table.rows
        forecast = produced
        chartData = makeChartData(for: request, forecast: produced, band: band)
        isRunning = false
        errorMessage = nil
    }

    private func finishWithoutResult() {
        isRunning = false
    }

    private func reset() {
        task?.cancel()
        task = nil
        isRunning = false
        resetResult()
        errorMessage = nil
    }

    /// Clear the previous run (a selection change invalidates its result; the next Forecast rebuilds it).
    private func invalidateResult() {
        task?.cancel()
        task = nil
        isRunning = false
        resetResult()
        errorMessage = nil
    }

    private func resetResult() {
        forecast = nil
        request = nil
        tableColumns = []
        tableRows = []
        chartData = nil
        truncationNote = nil
    }

    private func releaseSource() {
        if accessingScopedResource { sourceURL?.stopAccessingSecurityScopedResource() }
        accessingScopedResource = false
        sourceURL = nil
    }

    // MARK: - Chart data

    /// The chart's data: observed history, the median forecast, the band between the selected low and high quantiles,
    /// and one axis label per position. The history keeps the request's stepped positions (a gap stays a gap); the
    /// forecast starts right after the last history position.
    private func makeChartData(
        for request: ForecastRequest, forecast: Chronos2Forecast, band: ForecastBand
    ) -> ForecastChartData {
        let levels = ForecastRequest.modelQuantileLevels
        let lowIndex = levels.firstIndex(of: band.lowLevel) ?? 0
        let medianIndex = levels.firstIndex(of: band.medianLevel) ?? (levels.count / 2)
        let highIndex = levels.firstIndex(of: band.highLevel) ?? (levels.count - 1)

        let historyCount = request.values.count
        let labels = axisLabels(for: request, historyCount: historyCount)
        var history: [ForecastChartData.Point] = []
        history.reserveCapacity(request.observedCount)
        for (offset, value) in request.values.enumerated() {
            guard let value else { continue }
            history.append(.init(id: "history-\(offset)", x: offset, value: value))
        }
        let median = (0 ..< request.horizon).map { step in
            ForecastChartData.Point(id: "median-\(step)", x: historyCount + step,
                                    value: forecast.quantiles[step][medianIndex])
        }
        let bandPoints = (0 ..< request.horizon).map { step in
            ForecastChartData.BandPoint(id: "band-\(step)", x: historyCount + step,
                                        lower: forecast.quantiles[step][lowIndex],
                                        upper: forecast.quantiles[step][highIndex])
        }
        return ForecastChartData(history: history, median: median, band: bandPoints, labels: labels)
    }

    /// `x = the time column when chosen, else the step index` (decision 8). The history's labels come from the loaded
    /// table's kept rows; the future's from the validated request's time continuation (CH-6, Trap 6).
    private func axisLabels(for request: ForecastRequest, historyCount: Int) -> [String] {
        guard let timeColumn, let timeIndex = columns.firstIndex(of: timeColumn) else {
            return (1 ... historyCount + request.horizon).map { String($0) }
        }
        // `request.values` is the table's last `values.count` rows, so the labels line up with the request's positions.
        let keptRows = rows.count > historyCount ? Array(rows.suffix(historyCount)) : rows
        var labels = keptRows.map { row -> String in
            guard timeIndex < row.count else { return "" }
            return Self.displayTimeCell(row[timeIndex])
        }
        labels.append(contentsOf: (request.time?.continued(count: request.horizon) ?? [])
            .map { Self.displayTimeCell($0) })
        return labels
    }

    /// A time cell as the axis shows it: an integer as written, a string (month / ISO date) as written.
    nonisolated static func displayTimeCell(_ cell: Any?) -> String {
        guard let cell else { return "" }
        if let value = cell as? Int { return String(value) }
        if let value = cell as? Double { return TableTool.cellText(value) }
        return "\(cell)"
    }

    // MARK: - Export CSV

    /// The decision 5 table as CSV, written the way the app's own `Table to Text format=csv` writes it (so a test can
    /// round-trip the bytes through `TableTool.readCSV` and get the same columns and values back).
    func csvText() throws -> String {
        guard !tableColumns.isEmpty else {
            throw ForecastError.message("Run a forecast first, then export the table.")
        }
        return try Self.csvText(columns: tableColumns, rows: tableRows)
    }

    nonisolated static func csvText(columns: [String], rows: [[Any?]]) throws -> String {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-forecast-\(UUID().uuidString)", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        } catch {
            throw ForecastError.message("The forecast table couldn't be prepared as CSV.")
        }
        defer { try? FileManager.default.removeItem(at: directory) }
        let tableURL = directory.appendingPathComponent("forecast.table.json")
        do {
            try TableTool.writeTable(columns: columns, rows: rows, to: tableURL)
            let asset = try TableTool.tableToText(
                settings: "format=csv", from: Item(kind: .table, value: nil, path: tableURL, sourceText: nil))
            guard let item = asset.items.first, item.kind == .text, let text = item.value else {
                throw ForecastError.message("The forecast table couldn't be written as CSV.")
            }
            // `Table to Text format=csv` writes CRLF (Python's csv.writer); `TableTool.readCSV`'s Character-based parser
            // cannot split a `\r\n` grapheme, so an exported file would not read back. LF is the portable round-trip.
            return text.replacingOccurrences(of: "\r\n", with: "\n")
        } catch let error as ForecastError {
            throw error
        } catch {
            throw ForecastError.message("The forecast table couldn't be written as CSV.")
        }
    }

    /// Write the forecast table to `url` (the testable half of Export CSV).
    func exportCSV(to url: URL) throws {
        let text = try csvText()
        do {
            try text.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            throw ForecastError.message("The forecast table couldn't be saved there. Pick another folder and try again.")
        }
    }

    /// Export CSV… — the same table, through a save panel.
    func exportCSV() {
        guard canExport else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = Self.suggestedFileName(sourceName: sourceName)
        guard panel.runModal() == .OK, let target = panel.url else { return }
        do {
            try exportCSV(to: target)
        } catch {
            errorMessage = Self.sentence(for: error)
        }
    }

    nonisolated static func suggestedFileName(sourceName: String?) -> String {
        guard let sourceName, !sourceName.isEmpty else { return "forecast.csv" }
        let stem = (sourceName as NSString).deletingPathExtension
        return (stem.isEmpty ? "forecast" : "\(stem)-forecast") + ".csv"
    }

    // MARK: - Error voice

    /// One plain sentence, never a raw dump: a module's own written sentence wins, then MLX's guarded sentence, then
    /// the flow error display.
    nonisolated static func sentence(for error: Error) -> String {
        if MLXErrorGuard.isMLXError(error) { return MLXErrorGuard.sentence(for: error) }
        if let localized = error as? LocalizedError, let text = localized.errorDescription, !text.isEmpty {
            return text
        }
        return FlowErrorDisplay.sentence(for: error)
    }
}
