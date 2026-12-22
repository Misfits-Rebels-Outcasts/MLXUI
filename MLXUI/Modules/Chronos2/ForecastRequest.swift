import Foundation

/// Refusals for the Forecast row and the Run screen (issue #15, decisions 5–7). Every sentence is
/// shown as-is: it names the setting or column that is wrong and, for a cell, its 1-based data
/// row. All validation happens here, before any model work.
nonisolated enum ForecastError: Error, LocalizedError, Equatable {
    case message(String)

    var errorDescription: String? {
        switch self {
        case .message(let sentence):
            return sentence
        }
    }

    /// The one plain sentence the Forecast row and the Run screen show for any failure, never a raw dump: MLX's guarded
    /// sentence, an error's own written sentence, then the flow error display.
    static func sentence(for error: any Error) -> String {
        if MLXErrorGuard.isMLXError(error) { return MLXErrorGuard.sentence(for: error) }
        if !(error is StageError), let text = (error as? any LocalizedError)?.errorDescription, !text.isEmpty { return text }
        return FlowErrorDisplay.sentence(for: error)
    }
}

/// A validated forecast request (issue #15, decision 5–7): the target series, the horizon, the
/// requested quantile levels and the optional time column, all checked before the engine runs.
///
/// Built from a `{columns, rows}` table (`TableTool.Row` cells) plus the row's settings strings,
/// or from typed values by the Run screen. Refusals are `ForecastError` sentences; the engine and
/// the UI only ever see a request that passed every check.
nonisolated struct ForecastRequest: Sendable, Equatable {
    /// The table's column names, in order.
    let columns: [String]
    /// The column to forecast.
    let targetColumn: String
    /// The optional time column's name; `nil` when the row has no `time=`.
    let timeColumn: String?
    /// Number of future steps to predict, `1...1024`.
    let horizon: Int
    /// The requested quantile levels, in request order (a subset of `modelQuantileLevels`).
    let quantileLevels: [Double]
    /// The target history **after** truncation; `nil` is a missing observation.
    let values: [Double?]
    /// Observed (non-missing) values in the kept window, at least `minimumObservedValues`.
    let observedCount: Int
    /// Points dropped from the front so the series fits `maximumHistory`.
    let droppedPointCount: Int
    /// The parsed time series; `nil` when `timeColumn == nil`.
    let time: ForecastTime?

    /// The reference's `context_length`: a longer series is cut to its last 8,192 values.
    static let maximumHistory = 8192
    /// Decision 7's minimum observed values. The reference pipeline enforces no minimum of its own
    /// (goldens study of `chronos-forecasting` 2.3.2: `chronos2/dataset.py:164-173` only filters
    /// training/prediction windows, `_prepare_patched_context` accepts any length), so this is the
    /// app's own rule. If a reference minimum is ever found, it changes here only.
    static let minimumObservedValues = 3
    /// Decision 5's levels when the row names none.
    static let defaultQuantileLevels: [Double] = [0.1, 0.5, 0.9]
    static let horizonRange = 1 ... 1024
    /// `amazon/chronos-2`'s `chronos_config.quantiles` (pinned revision
    /// `29ec3766d36d6f73f0696f85560a422f50e8498c`), ascending.
    static let modelQuantileLevels: [Double] = [
        0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
        0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
    ]

    // MARK: - Settings-based construction (the flow executor)

    /// Builds a request from a row's raw settings: `target=` is required, `horizon=` is required
    /// (`1...1024`), `time=` and `quantiles=` are optional (`quantiles` defaults to
    /// `0.1,0.5,0.9`). Absent settings arrive as `nil`; the empty string is treated as absent.
    init(columns: [String], rows: [[Any?]], target: String?, time: String?, horizon: String?, quantiles: String?) throws {
        guard let target, !Self.trimmed(target).isEmpty else { throw Self.missingTargetError() }
        let horizonValue = try Self.parseHorizon(horizon)
        let levels = try Self.parseQuantiles(quantiles)
        try self.init(columns: columns, rows: rows, target: target, time: time, horizon: horizonValue, quantiles: levels)
    }

    // MARK: - Typed construction (the Run screen)

    /// Builds a request from typed values. `horizon` must be `1...1024`; `quantiles` must be a
    /// non-empty subset of `modelQuantileLevels`, each level once, kept in the given order.
    init(columns: [String], rows: [[Any?]], target: String, time: String?, horizon: Int, quantiles: [Double]) throws {
        guard !Self.trimmed(target).isEmpty else { throw Self.missingTargetError() }
        guard Self.horizonRange.contains(horizon) else {
            throw ForecastError.message("Forecast: horizon= must be from 1 to 1024, not \(horizon).")
        }
        let levels = try Self.validateQuantiles(quantiles)

        let targetIndex = try Self.columnIndex(of: target, setting: "target", in: columns)
        let targetName = columns[targetIndex]
        let timeIndex = try time.flatMap { Self.trimmed($0).isEmpty ? nil : $0 }
            .map { try Self.columnIndex(of: $0, setting: "time", in: columns) }

        // The whole target column is checked first: every bad cell is refused by name and row,
        // before truncation hides anything.
        var allValues: [Double?] = []
        allValues.reserveCapacity(rows.count)
        for (offset, row) in rows.enumerated() {
            let rowNumber = offset + 1
            // A row shorter than the column has no cell there; it is the same missing observation
            // as an empty cell.
            // implementer's call, pending owner confirmation.
            let cell: Any? = targetIndex < row.count ? row[targetIndex] : nil
            allValues.append(try Self.targetValue(cell, column: targetName, row: rowNumber))
        }

        let dropped = max(0, allValues.count - Self.maximumHistory)
        let kept = dropped > 0 ? Array(allValues.suffix(Self.maximumHistory)) : allValues
        let observed = kept.reduce(0) { count, value in count + (value == nil ? 0 : 1) }
        guard observed >= Self.minimumObservedValues else {
            throw Self.tooFewObservedError(column: targetName, observed: observed)
        }

        var forecastTime: ForecastTime?
        if let timeIndex {
            let cells: [Any?] = rows.map { row in timeIndex < row.count ? row[timeIndex] : nil }
            forecastTime = try Self.classifyTime(cells, column: columns[timeIndex])
        }

        self.columns = columns
        self.targetColumn = targetName
        self.timeColumn = timeIndex.map { columns[$0] }
        self.horizon = horizon
        self.quantileLevels = levels
        self.values = kept
        self.observedCount = observed
        self.droppedPointCount = dropped
        self.time = forecastTime
    }

    /// The column `name` asks for: the exact name first, then the same name ignoring spaces around either one. A
    /// `month, sales` header gives a column called ` sales`, which no one would think to write with its space.
    private static func columnIndex(of name: String, setting: String, in columns: [String]) throws -> Int {
        let wanted = trimmed(name)
        guard let index = columns.firstIndex(of: name) ?? columns.firstIndex(of: wanted)
                ?? columns.firstIndex(where: { trimmed($0) == wanted }) else {
            throw unknownColumnError(setting: setting, name: wanted, columns: columns)
        }
        return index
    }

    // MARK: - Settings parsing

    private static func parseHorizon(_ raw: String?) throws -> Int {
        let text = trimmed(raw)
        guard !text.isEmpty else {
            throw ForecastError.message(
                "Forecast: horizon= is required — give a whole number of steps from 1 to 1024.")
        }
        guard let value = Int(text) else {
            throw ForecastError.message(
                "Forecast: horizon= '\(text)' isn't a whole number — give a whole number of steps from 1 to 1024.")
        }
        guard horizonRange.contains(value) else {
            throw ForecastError.message("Forecast: horizon= must be from 1 to 1024, not \(value).")
        }
        return value
    }

    /// `quantiles=` is optional (default `0.1,0.5,0.9`). An empty item and a duplicate are refused
    /// rather than guessed at: both would silently change which columns the row produces.
    // implementer's call, pending owner confirmation: refuse an empty item rather than skip it,
    // and refuse a duplicate rather than collapse it.
    private static func parseQuantiles(_ raw: String?) throws -> [Double] {
        guard let raw, !trimmed(raw).isEmpty else { return defaultQuantileLevels }
        var levels: [Double] = []
        for item in raw.split(separator: ",", omittingEmptySubsequences: false) {
            let text = item.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else {
                throw ForecastError.message(
                    "Forecast: quantiles= has an empty level — give a comma-separated subset of the model's 21 levels (for example 0.1,0.5,0.9).")
            }
            guard let level = Double(text) else {
                throw unknownQuantileError(text)
            }
            try appendQuantile(level, original: text, to: &levels)
        }
        guard !levels.isEmpty else {
            throw emptyQuantilesError()
        }
        return levels
    }

    private static func validateQuantiles(_ quantiles: [Double]) throws -> [Double] {
        guard !quantiles.isEmpty else { throw emptyQuantilesError() }
        var levels: [Double] = []
        for level in quantiles {
            try appendQuantile(level, original: levelText(level), to: &levels)
        }
        return levels
    }

    private static func appendQuantile(_ level: Double, original: String, to levels: inout [Double]) throws {
        guard modelQuantileLevels.contains(level) else {
            throw unknownQuantileError(original)
        }
        guard !levels.contains(level) else {
            throw ForecastError.message("Forecast: quantiles= lists \(original) more than once — each level may appear once.")
        }
        levels.append(level)
    }

    // MARK: - Target cells

    /// Is `cell` a real JSON boolean (a `CFBoolean`), not a number that merely bridges to `Bool`?
    ///
    /// `TableTool.readTable` decodes a table with `JSONSerialization`, so every cell is an `NSNumber`; Swift's
    /// bridging answers `is Bool` for **any** `NSNumber` (a `1` or `0` included), which refused ordinary numeric
    /// cells. Only a `CFBoolean` is a boolean: numbers stay numbers, and JSON `true`/`false` are still refused
    /// (decision 7).
    private static func isBoolean(_ cell: Any?) -> Bool {
        guard let cell else { return false }
        // Check the `NSNumber`'s CoreFoundation type first: `cell as? Bool` re-boxes into a fresh `CFBoolean`, so
        // asking it after the bridging would answer `true` for any number.
        if let number = cell as? NSNumber {
            return CFGetTypeID(number) == CFBooleanGetTypeID()
        }
        return cell is Bool
    }

    /// Decision 7: `Int`/`Double` are values, `nil` and an empty or whitespace-only `String` are missing
    /// observations, anything else is refused by column and 1-based data row. `Bool` is explicitly not a number
    /// (see `isBoolean`).
    private static func targetValue(_ cell: Any?, column: String, row: Int) throws -> Double? {
        guard let cell else { return nil }
        guard !isBoolean(cell) else {
            throw nonNumericCellError(column: column, row: row, cell: cell)
        }
        if let integer = cell as? Int {
            return Double(integer)
        }
        if let double = cell as? Double {
            guard double.isFinite else {
                throw nonNumericCellError(column: column, row: row, cell: cell)
            }
            return double
        }
        if let text = cell as? String {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return nil }
            // A numeric string can only reach here from a hand-built or JSON table: `Read CSV`
            // already runs `TableTool.coerce`, so plain numeric text is still a value.
            if let value = Double(trimmed), value.isFinite { return value }
            throw nonNumericCellError(column: column, row: row, cell: cell)
        }
        throw nonNumericCellError(column: column, row: row, cell: cell)
    }

    // MARK: - Time column classification (decision 6, Trap 6)

    /// Classifies the whole time column from its values. One shape must fit every row: integers
    /// with a constant step, ISO dates with a constant step in days, or months advancing exactly
    /// one calendar month each (all bare or all first-of-month). The first row that does not fit is
    /// named in the refusal. `nil` is never a valid time value, even though it is a valid target
    /// cell.
    private static func classifyTime(_ cells: [Any?], column: String) throws -> ForecastTime {
        guard let first = cells.first else {
            // A request has at least `minimumObservedValues` rows, so this is unreachable.
            throw ForecastError.message("Forecast: time= column '\(column)' is empty.")
        }

        // 1. Integers with a constant step.
        if integerTimeValue(first) != nil {
            var values: [Int] = []
            values.reserveCapacity(cells.count)
            for (offset, cell) in cells.enumerated() {
                guard let value = integerTimeValue(cell) else {
                    throw timeCellError(column: column, row: offset + 1, cell: cell)
                }
                values.append(value)
            }
            guard values.count >= 2 else {
                throw ForecastError.message(
                    "Forecast: time= column '\(column)' has only one value — a time column needs at least two to establish a step.")
            }
            let firstStep = values[1].subtractingReportingOverflow(values[0])
            guard !firstStep.overflow else {
                throw irregularTimeStepError(column: column, row: 2)
            }
            let step = firstStep.partialValue
            guard step > 0 else { throw timeNotForwardError(column: column) }
            for (offset, value) in values.dropFirst().enumerated() {
                let difference = value.subtractingReportingOverflow(values[offset])
                guard !difference.overflow, difference.partialValue == step else {
                    throw irregularTimeStepError(column: column, row: offset + 2)
                }
            }
            return .integers(last: values[values.count - 1], step: step)
        }

        // 2. Strings: ISO dates or bare months.
        guard let firstText = timeText(first) else {
            throw timeCellError(column: column, row: 1, cell: first)
        }
        if ForecastTime.isoDayComponents(firstText) != nil {
            return try isoTime(cells, column: column)
        }
        if ForecastTime.bareMonthComponents(firstText) != nil {
            return try bareMonthTime(cells, column: column)
        }
        throw timeCellError(column: column, row: 1, cell: first)
    }

    /// ISO dates. A column whose every value is `YYYY-MM-01` is decision 6's month style first —
    /// the months may happen to sit a constant number of days apart (a leap February can make
    /// Jan→Feb→Mar three 31-day steps), and the decision's month rule is the one to honour.
    private static func isoTime(_ cells: [Any?], column: String) throws -> ForecastTime {
        var days: [(year: Int, month: Int, day: Int)] = []
        var dates: [Date] = []
        days.reserveCapacity(cells.count)
        dates.reserveCapacity(cells.count)
        for (offset, cell) in cells.enumerated() {
            let row = offset + 1
            guard let text = timeText(cell) else {
                throw timeCellError(column: column, row: row, cell: cell)
            }
            guard let parts = ForecastTime.isoDayComponents(text) else {
                // A bare `YYYY-MM` in an ISO column is the mixed-month-style refusal.
                if ForecastTime.bareMonthComponents(text) != nil {
                    throw mixedMonthStyleError(column: column, row: row, text: text)
                }
                throw timeCellError(column: column, row: row, cell: cell)
            }
            guard let date = ForecastTime.date(year: parts.year, month: parts.month, day: parts.day) else {
                throw invalidDateError(column: column, row: row, text: text)
            }
            days.append(parts)
            dates.append(date)
        }
        if days.allSatisfy({ $0.day == 1 }) {
            try requireConsecutiveMonths(days.map { ($0.year, $0.month) }, column: column)
            let last = days[days.count - 1]
            return .months(lastYear: last.year, lastMonth: last.month, dayStyle: .firstOfMonth)
        }
        return try daySteppedTime(days: days, dates: dates, column: column)
    }

    /// Bare months `YYYY-MM`, all the same style, each exactly one calendar month after the last.
    private static func bareMonthTime(_ cells: [Any?], column: String) throws -> ForecastTime {
        var months: [(year: Int, month: Int)] = []
        months.reserveCapacity(cells.count)
        for (offset, cell) in cells.enumerated() {
            let row = offset + 1
            guard let text = timeText(cell) else {
                throw timeCellError(column: column, row: row, cell: cell)
            }
            if let parts = ForecastTime.bareMonthComponents(text) {
                guard ForecastTime.date(year: parts.year, month: parts.month, day: 1) != nil else {
                    throw invalidMonthError(column: column, row: row, text: text)
                }
                months.append(parts)
                continue
            }
            // `YYYY-MM-01` in a bare `YYYY-MM` column is the mixed-style refusal; any other
            // string is simply the wrong format.
            if let iso = ForecastTime.isoDayComponents(text), iso.day == 1 {
                throw mixedMonthStyleError(column: column, row: row, text: text)
            }
            throw timeCellError(column: column, row: row, cell: cell)
        }
        try requireConsecutiveMonths(months, column: column)
        let last = months[months.count - 1]
        return .months(lastYear: last.year, lastMonth: last.month, dayStyle: .bare)
    }

    private static func daySteppedTime(
        days: [(year: Int, month: Int, day: Int)],
        dates: [Date],
        column: String
    ) throws -> ForecastTime {
        guard dates.count >= 2 else {
            throw ForecastError.message(
                "Forecast: time= column '\(column)' has only one value — a time column needs at least two to establish a step.")
        }
        guard let firstStep = ForecastTime.dayDifference(from: dates[0], to: dates[1]) else {
            throw irregularTimeStepError(column: column, row: 2)
        }
        guard firstStep > 0 else { throw timeNotForwardError(column: column) }
        for index in 1 ..< dates.count {
            guard let difference = ForecastTime.dayDifference(from: dates[index - 1], to: dates[index]),
                  difference == firstStep else {
                throw irregularTimeStepError(column: column, row: index + 1)
            }
        }
        return .isoDays(last: ForecastTime.isoString(for: dates[dates.count - 1]),
                        stepDays: firstStep)
    }

    /// Months must go forward exactly one calendar month at a time; the first row that doesn't is
    /// refused. Year boundaries and leap years are calendar arithmetic, never 30-day arithmetic.
    private static func requireConsecutiveMonths(_ months: [(year: Int, month: Int)], column: String) throws {
        guard months.count >= 2 else {
            throw ForecastError.message(
                "Forecast: time= column '\(column)' has only one value — a time column needs at least two to establish a step.")
        }
        for index in 1 ..< months.count {
            let previous = ForecastTime.monthIndex(year: months[index - 1].year, month: months[index - 1].month)
            let current = ForecastTime.monthIndex(year: months[index].year, month: months[index].month)
            guard current == previous + 1 else {
                throw monthStepError(column: column, row: index + 1)
            }
        }
    }

    // MARK: - Cell helpers

    private static func integerTimeValue(_ cell: Any?) -> Int? {
        guard let cell, !isBoolean(cell) else { return nil }
        if let integer = cell as? Int { return integer }
        if let text = timeText(cell), let integer = Int(text) { return integer }
        return nil
    }

    private static func timeText(_ cell: Any?) -> String? {
        guard let cell, let text = cell as? String else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func trimmed(_ value: String?) -> String {
        (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Refusal sentences

    private static func missingTargetError() -> ForecastError {
        .message("Forecast: target= is required — name the column to forecast (for example target=sales).")
    }

    private static func unknownColumnError(setting: String, name: String, columns: [String]) -> ForecastError {
        let listed = columns.isEmpty ? "none" : columns.joined(separator: ", ")
        return .message("Forecast: \(setting)= asks for '\(name)', but the table has no such column (columns: \(listed)).")
    }

    private static func nonNumericCellError(column: String, row: Int, cell: Any) -> ForecastError {
        .message("Forecast: column '\(column)' has \(quoted(cell)) at row \(row), which isn't a number — use a number or leave the cell empty.")
    }

    private static func tooFewObservedError(column: String, observed: Int) -> ForecastError {
        let noun = observed == 1 ? "observed value" : "observed values"
        return .message("Forecast: column '\(column)' has \(observed) \(noun); at least \(minimumObservedValues) are needed.")
    }

    private static func emptyQuantilesError() -> ForecastError {
        .message("Forecast: quantiles= needs at least one level — use a comma-separated subset of the model's 21 levels (for example 0.1,0.5,0.9).")
    }

    private static func unknownQuantileError(_ text: String) -> ForecastError {
        let levels = modelQuantileLevels.map(levelText).joined(separator: ", ")
        return .message("Forecast: quantiles= '\(text)' isn't one of the model's 21 levels — use one of \(levels).")
    }

    private static func timeCellError(column: String, row: Int, cell: Any?) -> ForecastError {
        let shown: String
        if let cell, !(cell is String) {
            shown = "has \(quoted(cell)) at row \(row)"
        } else if let text = cell as? String, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            shown = "has '\(text.trimmingCharacters(in: .whitespacesAndNewlines))' at row \(row)"
        } else {
            shown = "has an empty cell at row \(row)"
        }
        return .message("Forecast: time= column '\(column)' \(shown) — use whole-number steps, ISO dates (YYYY-MM-DD) or months (YYYY-MM or YYYY-MM-01), the same kind on every row.")
    }

    private static func invalidDateError(column: String, row: Int, text: String) -> ForecastError {
        .message("Forecast: time= column '\(column)' has '\(text)' at row \(row), which isn't a real calendar date — use YYYY-MM-DD.")
    }

    private static func invalidMonthError(column: String, row: Int, text: String) -> ForecastError {
        .message("Forecast: time= column '\(column)' has '\(text)' at row \(row), which isn't a real calendar month — use YYYY-MM or YYYY-MM-01.")
    }

    private static func irregularTimeStepError(column: String, row: Int) -> ForecastError {
        .message("Forecast: time= column '\(column)' at row \(row) breaks the constant step — every row must step by the same amount.")
    }

    /// Repeated values, or a newest-first table: the forecast would continue into the past, from the wrong end.
    // implementer's call, pending owner confirmation: refuse rather than re-sort the rows.
    private static func timeNotForwardError(column: String) -> ForecastError {
        .message("Forecast: time= column '\(column)' doesn't go forward at row 2 — put the oldest row first, with a later time on every row.")
    }

    private static func monthStepError(column: String, row: Int) -> ForecastError {
        .message("Forecast: time= column '\(column)' at row \(row) doesn't advance exactly one calendar month — months must go forward one month at a time.")
    }

    private static func mixedMonthStyleError(column: String, row: Int, text: String) -> ForecastError {
        .message("Forecast: time= column '\(column)' has '\(text)' at row \(row) — write every month as YYYY-MM or every month as YYYY-MM-01, not a mix.")
    }

    // MARK: - Formatting helpers

    /// Quotes a non-string cell for a sentence, e.g. `true` or `[1, 2]`.
    private static func quoted(_ cell: Any) -> String {
        "'\(cell)'"
    }

    /// A level written the way the row writes it: `0.01` → `0.01`, `0.1` → `0.1`, `0.5` → `0.5`.
    static func levelText(_ level: Double) -> String {
        let percentage = Int((level * 100).rounded())
        var digits = String(percentage)
        if digits.count < 2 { digits = "0" + digits }
        while digits.count > 1, digits.hasSuffix("0") { digits.removeLast() }
        return "0." + digits
    }
}
