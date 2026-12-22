import Foundation
import Testing
@testable import MLXUIKit

/// CH-6 — decisions 5–7 and Trap 6. `ForecastRequest` validates a `{columns, rows}` table, the
/// target series, the horizon, the quantile levels and the optional time column before any model
/// work, and `ForecastResult` builds the decision 5 output table, continuing the time column
/// without drift. Pure Swift: no weights, no MLX; every date is parsed with a fixed Gregorian
/// calendar in UTC and `en_US_POSIX`.
struct Chronos2ForecastCoreTests {

    // MARK: - Fixtures

    /// A four-row monthly sales table, the shape the Run screen and the `Forecast` row receive.
    private let salesColumns = ["month", "sales"]
    private let salesRows: [[Any?]] = [
        ["2024-01", 100],
        ["2024-02", 120],
        ["2024-03", 140],
        ["2024-04", 160],
    ]

    /// A request over the sales table with the settings the row would carry.
    private func salesRequest(
        target: String? = "sales",
        time: String? = nil,
        horizon: String? = "2",
        quantiles: String? = "0.1,0.5,0.9"
    ) throws -> ForecastRequest {
        try ForecastRequest(
            columns: salesColumns, rows: salesRows, target: target, time: time,
            horizon: horizon, quantiles: quantiles)
    }

    /// A request whose time column is the given cells and whose target is `1...count`.
    private func timeRequest(_ timeCells: [Any?], column: String = "month") throws -> ForecastRequest {
        let rows: [[Any?]] = timeCells.enumerated().map { index, cell in
            [cell, Double(index + 1)]
        }
        return try ForecastRequest(
            columns: [column, "sales"], rows: rows, target: "sales", time: column,
            horizon: "2", quantiles: nil)
    }

    /// 21 values per step: `row[index] = 100 * step + index`, so a cell reveals which model level
    /// it came from.
    private func indexedQuantiles(horizon: Int) -> [[Double]] {
        (0 ..< horizon).map { step in
            (0 ..< ForecastRequest.modelQuantileLevels.count).map { index in
                Double(step * 100 + index)
            }
        }
    }

    /// Cell descriptions for an exact determinism comparison (`Any?` has no `Equatable`).
    private func described(_ rows: [[Any?]]) -> [[String]] {
        rows.map { row in
            row.map { cell in
                guard let cell else { return "nil" }
                return "\(type(of: cell)):\(cell)"
            }
        }
    }

    // MARK: - Constants (decision 5)

    @Test func theModelQuantileLevelsAreThePinnedTwentyOne() {
        let levels = ForecastRequest.modelQuantileLevels
        #expect(levels.count == 21)
        #expect(levels == [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                           0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])
        #expect(levels == levels.sorted(), "the model's levels are ascending")
    }

    @Test func theHistoryLimitsArePinned() {
        #expect(ForecastRequest.maximumHistory == 8192)
        #expect(ForecastRequest.minimumObservedValues == 3)
    }

    // MARK: - Building the series (decision 7)

    @Test func defaultsBuildTheSeriesAndTheDefaultQuantiles() throws {
        let request = try salesRequest()
        #expect(request.columns == salesColumns)
        #expect(request.targetColumn == "sales")
        #expect(request.timeColumn == nil)
        #expect(request.time == nil)
        #expect(request.horizon == 2)
        #expect(request.quantileLevels == [0.1, 0.5, 0.9])
        #expect(request.values == [100, 120, 140, 160])
        #expect(request.observedCount == 4)
        #expect(request.droppedPointCount == 0)
    }

    @Test func aSeriesPastTheHistoryLimitKeepsOnlyItsLast8192Values() throws {
        let rows: [[Any?]] = (1 ... 9000).map { row -> [Any?] in [row] }
        let request = try ForecastRequest(
            columns: ["sales"], rows: rows, target: "sales", time: nil, horizon: "2", quantiles: nil)
        #expect(request.values.count == 8192)
        #expect(request.values.first == 809, "the first 808 points are dropped, never the last")
        #expect(request.values.last == 9000)
        #expect(request.droppedPointCount == 808)
        #expect(request.observedCount == 8192)
    }

    @Test func aConstantSeriesAndATrailingMissingValueBuild() throws {
        var rows: [[Any?]] = Array(repeating: [5], count: 5)
        rows.append([nil])
        let request = try ForecastRequest(
            columns: ["sales"], rows: rows, target: "sales", time: nil, horizon: "1", quantiles: nil)
        #expect(request.values == [5, 5, 5, 5, 5, nil])
        #expect(request.observedCount == 5)
    }

    @Test func emptyStringsAndNilCellsAreMissingObservations() throws {
        let rows: [[Any?]] = [[1], [""], [2], ["   "], [4]]
        let request = try ForecastRequest(
            columns: ["sales"], rows: rows, target: "sales", time: nil, horizon: "1", quantiles: nil)
        #expect(request.values == [1, nil, 2, nil, 4])
        #expect(request.observedCount == 3)
    }

    @Test func aRowShorterThanTheTargetColumnIsAMissingObservation() throws {
        // implementer's call, pending owner confirmation: a ragged row has the same missing cell
        // as an empty one. (Read CSV emits empty fields as `""`, so this only reaches us from a
        // hand-built or JSON table.)
        let rows: [[Any?]] = [Array<Any?>([1]), [], Array<Any?>([3]), Array<Any?>([4])]
        let request = try ForecastRequest(
            columns: ["sales"], rows: rows, target: "sales", time: nil, horizon: "1", quantiles: nil)
        #expect(request.values == [1, nil, 3, 4])
        #expect(request.observedCount == 3)
    }

    @Test func theTablesTypedConstructionKeepsTheRequestedQuantileOrder() throws {
        let request = try ForecastRequest(
            columns: ["sales"], rows: [[1], [2], [3]], target: "sales", time: nil,
            horizon: 4, quantiles: [0.9, 0.1, 0.5])
        #expect(request.quantileLevels == [0.9, 0.1, 0.5])
        #expect(request.horizon == 4)
    }

    @Test func horizonAcceptsOneAndOneThousandTwentyFour() throws {
        for horizon in [1, 16, 17, 1024] {
            let request = try ForecastRequest(
                columns: ["sales"], rows: [[1], [2], [3]], target: "sales", time: nil,
                horizon: horizon, quantiles: [0.5])
            #expect(request.horizon == horizon)
        }
    }

    // MARK: - CSV round trip (decision 7)

    @Test func anEmptyCsvTargetCellIsAMissingObservation() throws {
        let text = "month,sales\n2024-01,100\n2024-02,\n2024-03,120\n2024-04,140\n"
        let raw = TableTool.parseCSV(text, delimiter: ",")
        let header = raw[0]
        let rows: [[Any?]] = raw.dropFirst().map { row in row.map { TableTool.coerce($0) as Any? } }
        // The reader turns an empty field into `String("")`, not nil; it must still read as missing.
        #expect((rows[1][1] as? String) == "")

        let request = try ForecastRequest(
            columns: header, rows: rows, target: "sales", time: "month", horizon: "2", quantiles: nil)
        #expect(request.values == [100, nil, 120, 140])
        #expect(request.observedCount == 3)
        #expect(request.time == ForecastTime.months(lastYear: 2024, lastMonth: 4, dayStyle: .bare))
    }

    @Test func currencyCellsFromTheReaderAreNumbers() throws {
        let rawColumns = [["$5,000"], ["$7,500"], ["$9,000"], ["$10,000"]]
        let rows: [[Any?]] = rawColumns.map { row in row.map { TableTool.coerce($0) as Any? } }
        #expect(rows[0][0] as? Int == 5000)
        let request = try ForecastRequest(
            columns: ["sales"], rows: rows, target: "sales", time: nil, horizon: "2", quantiles: nil)
        #expect(request.values == [5000, 7500, 9000, 10_000])
    }

    // MARK: - Target and series refusals (decisions 5, 7)

    @Test func aMissingTargetIsRefused() {
        let missing = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: nil, time: nil,
                                horizon: "2", quantiles: nil)
        }
        #expect(missing?.errorDescription
            == "Forecast: target= is required — name the column to forecast (for example target=sales).")

        let blank = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "   ", time: nil,
                                horizon: "2", quantiles: nil)
        }
        #expect(blank?.errorDescription
            == "Forecast: target= is required — name the column to forecast (for example target=sales).")
    }

    @Test func anUnknownTargetIsRefusedByName() {
        let error = #expect(throws: ForecastError.self) {
            try salesRequest(target: "nope")
        }
        #expect(error?.errorDescription
            == "Forecast: target= asks for 'nope', but the table has no such column (columns: month, sales).")
    }

    @Test func anUnknownTimeColumnIsRefusedByName() {
        let error = #expect(throws: ForecastError.self) {
            try salesRequest(time: "nope")
        }
        #expect(error?.errorDescription
            == "Forecast: time= asks for 'nope', but the table has no such column (columns: month, sales).")
    }

    @Test func aNonNumericTargetCellNamesItsRow() {
        let rows: [[Any?]] = [[1], [2], [3], [4], [5], [6], ["n/a"], [8]]
        let error = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: rows, target: "sales", time: nil,
                                horizon: "2", quantiles: nil)
        }
        #expect(error?.errorDescription
            == "Forecast: column 'sales' has 'n/a' at row 7, which isn't a number — use a number or leave the cell empty.")
    }

    @Test func aBooleanTargetCellIsNotANumber() {
        let rows: [[Any?]] = [[1], [true], [3], [4]]
        let error = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: rows, target: "sales", time: nil,
                                horizon: "2", quantiles: nil)
        }
        #expect(error?.errorDescription
            == "Forecast: column 'sales' has 'true' at row 2, which isn't a number — use a number or leave the cell empty.")
    }

    @Test func aSeriesBelowTheObservedMinimumIsRefused() {
        let one = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [nil], [""]], target: "sales",
                                time: nil, horizon: "2", quantiles: nil)
        }
        #expect(one?.errorDescription
            == "Forecast: column 'sales' has 1 observed value; at least 3 are needed.")

        let two = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [nil]], target: "sales",
                                time: nil, horizon: "2", quantiles: nil)
        }
        #expect(two?.errorDescription
            == "Forecast: column 'sales' has 2 observed values; at least 3 are needed.")
    }

    // MARK: - Horizon refusals (decision 7)

    @Test func horizonMustBeAWholeNumberFromOneTo1024() {
        let missing = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                time: nil, horizon: nil, quantiles: nil)
        }
        #expect(missing?.errorDescription
            == "Forecast: horizon= is required — give a whole number of steps from 1 to 1024.")

        let text = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                time: nil, horizon: "abc", quantiles: nil)
        }
        #expect(text?.errorDescription
            == "Forecast: horizon= 'abc' isn't a whole number — give a whole number of steps from 1 to 1024.")

        for bad in ["0", "-1", "1025", "1.5"] {
            let error = #expect(throws: ForecastError.self) {
                try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                    time: nil, horizon: bad, quantiles: nil)
            }
            // "1.5" isn't a whole number; the integer cases name the range they missed.
            if bad == "1.5" {
                #expect(error?.errorDescription
                    == "Forecast: horizon= '1.5' isn't a whole number — give a whole number of steps from 1 to 1024.")
            } else {
                #expect(error?.errorDescription
                    == "Forecast: horizon= must be from 1 to 1024, not \(bad).")
            }
        }
    }

    @Test func typedHorizonOutsideTheRangeIsRefused() {
        for bad in [0, 1025] {
            let error = #expect(throws: ForecastError.self) {
                try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                    time: nil, horizon: bad, quantiles: [0.5])
            }
            #expect(error?.errorDescription == "Forecast: horizon= must be from 1 to 1024, not \(bad).")
        }
    }

    // MARK: - Quantile refusals (decision 5)

    @Test func anUnknownQuantileIsRefusedWithTheTwentyOneLevels() {
        let error = #expect(throws: ForecastError.self) {
            try salesRequest(quantiles: "0.33")
        }
        #expect(error?.errorDescription
            == "Forecast: quantiles= '0.33' isn't one of the model's 21 levels — use one of 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99.")
    }

    @Test func aDuplicateQuantileIsRefused() {
        let error = #expect(throws: ForecastError.self) {
            try salesRequest(quantiles: "0.1,0.5,0.1")
        }
        #expect(error?.errorDescription
            == "Forecast: quantiles= lists 0.1 more than once — each level may appear once.")
    }

    @Test func anEmptyQuantileItemIsRefused() {
        let error = #expect(throws: ForecastError.self) {
            try salesRequest(quantiles: "0.1,,0.5")
        }
        #expect(error?.errorDescription
            == "Forecast: quantiles= has an empty level — give a comma-separated subset of the model's 21 levels (for example 0.1,0.5,0.9).")
    }

    @Test func anEmptyTypedQuantileListIsRefused() {
        let error = #expect(throws: ForecastError.self) {
            try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                time: nil, horizon: 2, quantiles: [])
        }
        #expect(error?.errorDescription
            == "Forecast: quantiles= needs at least one level — use a comma-separated subset of the model's 21 levels (for example 0.1,0.5,0.9).")
    }

    // MARK: - Time column continuations (decision 6)

    @Test func integerTimesContinueWithTheSameStep() throws {
        let byOne = try ForecastRequest(columns: ["step", "sales"], rows: [[10, 1], [20, 2], [30, 3]],
                                        target: "sales", time: "step", horizon: "3", quantiles: nil)
        #expect(byOne.time == ForecastTime.integers(last: 30, step: 10))
        #expect(byOne.timeColumn == "step")
        #expect(byOne.time?.continued(count: 2).compactMap { $0 as? Int } == [40, 50])

        let byThree = try ForecastRequest(columns: ["step", "sales"], rows: [[1, 1], [4, 2], [7, 3]],
                                          target: "sales", time: "step", horizon: "2", quantiles: nil)
        #expect(byThree.time == ForecastTime.integers(last: 7, step: 3))
        #expect(byThree.time?.continued(count: 2).compactMap { $0 as? Int } == [10, 13])
    }

    @Test func isoDatesContinueAcrossAYearBoundary() throws {
        let request = try timeRequest(["2023-12-30", "2023-12-31", "2024-01-01"])
        #expect(request.time == ForecastTime.isoDays(last: "2024-01-01", stepDays: 1))
        #expect(request.time?.continued(count: 2).compactMap { $0 as? String }
            == ["2024-01-02", "2024-01-03"])
    }

    @Test func isoDatesContinueAcrossALeapYearFebruary() throws {
        let request = try timeRequest(["2024-02-27", "2024-02-28", "2024-02-29"])
        #expect(request.time == ForecastTime.isoDays(last: "2024-02-29", stepDays: 1))
        #expect(request.time?.continued(count: 2).compactMap { $0 as? String }
            == ["2024-03-01", "2024-03-02"])
    }

    @Test func isoDatesContinueByTheirOwnConstantStep() throws {
        let request = try timeRequest(["2024-01-01", "2024-01-08", "2024-01-15"])
        #expect(request.time == ForecastTime.isoDays(last: "2024-01-15", stepDays: 7))
        #expect(request.time?.continued(count: 2).compactMap { $0 as? String }
            == ["2024-01-22", "2024-01-29"])
    }

    @Test func isoDatesNeverDependOnTheUsersTimeZone() throws {
        // Trap 6: the parse/generate calendar is fixed Gregorian in UTC and en_US_POSIX. A column
        // crossing Europe/Berlin's spring-forward (2024-03-31) must not shift by a day, whichever
        // zone the test host happens to be in.
        #expect(ForecastTime.calendar.identifier == .gregorian)
        #expect(ForecastTime.calendar.timeZone.secondsFromGMT() == 0)
        #expect(ForecastTime.calendar.locale?.identifier == "en_US_POSIX")

        let request = try timeRequest(["2024-03-30", "2024-03-31", "2024-04-01"])
        #expect(request.time == ForecastTime.isoDays(last: "2024-04-01", stepDays: 1))
        #expect(request.time?.continued(count: 2).compactMap { $0 as? String }
            == ["2024-04-02", "2024-04-03"])
    }

    @Test func bareMonthColumnsContinueByCalendarMonthAcrossTheYear() throws {
        let request = try timeRequest(["2023-11", "2023-12", "2024-01"])
        #expect(request.time == ForecastTime.months(lastYear: 2024, lastMonth: 1, dayStyle: .bare))
        #expect(request.time?.continued(count: 3).compactMap { $0 as? String }
            == ["2024-02", "2024-03", "2024-04"])
    }

    @Test func firstOfMonthColumnsContinueInTheSameStyle() throws {
        let request = try timeRequest(["2023-12-01", "2024-01-01", "2024-02-01"])
        #expect(request.time == ForecastTime.months(lastYear: 2024, lastMonth: 2, dayStyle: .firstOfMonth))
        #expect(request.time?.continued(count: 2).compactMap { $0 as? String }
            == ["2024-03-01", "2024-04-01"])
    }

    @Test func monthColumnsNeverStepByThirtyDays() throws {
        // `YYYY-MM-01` columns are months by decision 6 even when the months happen to sit a
        // constant number of days apart: here 2023-12-01 → 2024-01-01 → 2024-02-01 is three
        // 31-day steps, so a naive day-step classifier would run off into March 3rd.
        let newYear = try timeRequest(["2023-12-01", "2024-01-01", "2024-02-01"])
        #expect(newYear.time == ForecastTime.months(lastYear: 2024, lastMonth: 2, dayStyle: .firstOfMonth))
        #expect(newYear.time?.continued(count: 1).compactMap { $0 as? String } == ["2024-03-01"])

        // Leap-year February is a calendar month, not 29 or 30 days.
        let leap = try timeRequest(["2024-01", "2024-02", "2024-03"])
        #expect(leap.time?.continued(count: 1).compactMap { $0 as? String } == ["2024-04"])
    }

    // MARK: - Time column refusals (decision 6, Trap 6)

    @Test func integerTimesMustStepEvenly() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest([1, 2, 4])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' at row 3 breaks the constant step — every row must step by the same amount.")
    }

    @Test func isoDatesMustStepEvenly() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-01-01", "2024-01-03", "2024-01-04"])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' at row 3 breaks the constant step — every row must step by the same amount.")
    }

    /// A repeated value, or a newest-first table, would continue into the past from the wrong end.
    @Test(arguments: [[3, 2, 1], [1, 1, 1], ["2024-03-31", "2024-03-30", "2024-03-29"],
                      ["2024-01-31", "2024-01-31", "2024-01-31"]] as [[any Sendable]])
    func timesMustGoForward(cells: [any Sendable]) {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest(cells.map { $0 as Any? })
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' doesn't go forward at row 2 — put the oldest row first, with a later time on every row.")
    }

    @Test func aColumnIsFoundByItsExactNameFirstThenIgnoringSpaces() throws {
        let rows: [[Any?]] = [[1, 10, 100], [2, 20, 200], [3, 30, 300]]
        func target(_ name: String, in columns: [String]) throws -> [Double?] {
            try ForecastRequest(columns: columns, rows: rows, target: name, time: nil, horizon: 1, quantiles: [0.5]).values
        }
        #expect(try target("sales", in: ["month", " sales", "sales"]) == [100, 200, 300])
        #expect(try target(" sales", in: ["month", " sales", "sales"]) == [10, 20, 30])
        #expect(try target("sales", in: ["month", " sales ", "cost"]) == [10, 20, 30])
        let timed = try ForecastRequest(columns: [" month", "sales", "x"], rows: rows, target: "sales", time: "month",
                                        horizon: 1, quantiles: [0.5])
        #expect(timed.timeColumn == " month")
        #expect(timed.time?.continued(count: 1).first as? Int == 4)
    }

    @Test func anEmptyTimeCellIsRefusedNamingItsRow() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest([10, nil, 30])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has an empty cell at row 2 — use whole-number steps, ISO dates (YYYY-MM-DD) or months (YYYY-MM or YYYY-MM-01), the same kind on every row.")
    }

    @Test func aWrongFormatTimeCellIsRefusedNamingItsRow() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-01-01", "2024-01-02", "Jan 3"])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has 'Jan 3' at row 3 — use whole-number steps, ISO dates (YYYY-MM-DD) or months (YYYY-MM or YYYY-MM-01), the same kind on every row.")
    }

    @Test func anImpossibleCalendarDateIsRefusedNamingItsRow() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-01-31", "2024-02-01", "2024-02-30"])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has '2024-02-30' at row 3, which isn't a real calendar date — use YYYY-MM-DD.")
    }

    @Test func mixedTimeKindsAreRefusedNamingTheFirstOddRow() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest([10, 20, "thirty"])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has 'thirty' at row 3 — use whole-number steps, ISO dates (YYYY-MM-DD) or months (YYYY-MM or YYYY-MM-01), the same kind on every row.")
    }

    @Test func aBooleanTimeCellIsNotAnInteger() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest([true, 2, 3])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has 'true' at row 1 — use whole-number steps, ISO dates (YYYY-MM-DD) or months (YYYY-MM or YYYY-MM-01), the same kind on every row.")
    }

    @Test func monthsMustAdvanceOneCalendarMonthAtATime() {
        let skipped = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-01", "2024-03", "2024-04"])
        }
        #expect(skipped?.errorDescription
            == "Forecast: time= column 'month' at row 2 doesn't advance exactly one calendar month — months must go forward one month at a time.")

        let backwards = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-02", "2024-01", "2023-12"])
        }
        #expect(backwards?.errorDescription
            == "Forecast: time= column 'month' at row 2 doesn't advance exactly one calendar month — months must go forward one month at a time.")
    }

    @Test func mixedMonthStylesAreRefused() {
        let error = #expect(throws: ForecastError.self) {
            try timeRequest(["2024-01", "2024-02-01", "2024-03-01"])
        }
        #expect(error?.errorDescription
            == "Forecast: time= column 'month' has '2024-02-01' at row 2 — write every month as YYYY-MM or every month as YYYY-MM-01, not a mix.")
    }

    // MARK: - The output table (decision 5)

    @Test func theTableHasStepFollowedByTheDefaultQuantileColumns() throws {
        let request = try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                          time: nil, horizon: "3", quantiles: nil)
        let table = ForecastResult.table(for: request, quantiles: indexedQuantiles(horizon: 3))
        #expect(table.columns == ["step", "p10", "p50", "p90"])
        #expect(table.rows.count == 3)
        #expect(table.rows.map { $0[0] as? Int } == [1, 2, 3])
        // The columns carry the model's levels, not the request's order.
        #expect(table.rows.map { $0[1] as? Double } == [2, 102, 202])
        #expect(table.rows.map { $0[2] as? Double } == [10, 110, 210])
        #expect(table.rows.map { $0[3] as? Double } == [18, 118, 218])
        #expect(table.rows[0][1] as? Double != nil, "quantile cells are Swift Doubles, not Ints")
    }

    @Test func theTableContinuesTheTimeColumn() throws {
        let request = try ForecastRequest(
            columns: ["month", "sales"],
            rows: [["2024-01", 1], ["2024-02", 2], ["2024-03", 3]],
            target: "sales", time: "month", horizon: "3", quantiles: "0.1,0.9")
        let table = ForecastResult.table(for: request, quantiles: indexedQuantiles(horizon: 3))
        #expect(table.columns == ["month", "p10", "p90"])
        #expect(table.rows.map { $0[0] as? String } == ["2024-04", "2024-05", "2024-06"])
        #expect(table.rows.map { $0[1] as? Double } == [2, 102, 202])
    }

    @Test func allTwentyOneLevelsGetColumnsInTheRequestedOrder() throws {
        let requested = Array(ForecastRequest.modelQuantileLevels.reversed())
        let request = try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                          time: nil, horizon: 1, quantiles: requested)
        let table = ForecastResult.table(for: request, quantiles: indexedQuantiles(horizon: 1))
        #expect(table.columns.count == 22)
        #expect(table.columns == ["step", "p99", "p95", "p90", "p85", "p80", "p75", "p70", "p65",
                                  "p60", "p55", "p50", "p45", "p40", "p35", "p30", "p25", "p20",
                                  "p15", "p10", "p5", "p1"])
        #expect(table.rows[0].dropFirst().compactMap { $0 as? Double }
            == (0 ..< 21).map { Double(20 - $0) })
    }

    @Test func aSubsetOfLevelsStillReadsTheModelsLevels() throws {
        let request = try ForecastRequest(columns: ["sales"], rows: [[1], [2], [3]], target: "sales",
                                          time: nil, horizon: 1, quantiles: [0.9, 0.1])
        let table = ForecastResult.table(for: request, quantiles: indexedQuantiles(horizon: 1))
        #expect(table.columns == ["step", "p90", "p10"])
        // Model indices: 0.9 is 18, 0.1 is 2.
        #expect(table.rows[0].dropFirst().compactMap { $0 as? Double } == [18, 2])
    }

    @Test func theTableIsDeterministic() throws {
        let request = try ForecastRequest(columns: ["step", "sales"],
                                          rows: [[1, 1], [3, 2], [5, 3]],
                                          target: "sales", time: "step", horizon: "3", quantiles: nil)
        let quantiles = indexedQuantiles(horizon: 3)
        let first = ForecastResult.table(for: request, quantiles: quantiles)
        let second = ForecastResult.table(for: request, quantiles: quantiles)
        #expect(first.columns == second.columns)
        #expect(described(first.rows) == described(second.rows))
    }

    // MARK: - Cells that came back from the on-disk table format

    /// `TableTool.readTable` decodes a table with `JSONSerialization`, so every cell is an `NSNumber`; Swift's
    /// bridging says `is Bool` for **any** `NSNumber`, so a naive boolean check refused ordinary `1`/`0` cells (the
    /// flow path and the Run screen both read tables this way). Numbers must stay numbers, and a real JSON boolean
    /// is still not a number (decision 7).
    @Test func jsonRoundTrippedNumbersStayNumbersAndJSONBooleansAreRefused() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chronos-nsnumber-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let tableURL = directory.appendingPathComponent("table.table.json")
        try TableTool.writeTable(columns: ["step", "sales"], rows: [[1, 1], [2, 0], [3, 310]], to: tableURL)
        let (columns, rows) = try TableTool.readTable(from: tableURL)
        let request = try ForecastRequest(columns: columns, rows: rows, target: "sales", time: "step",
                                          horizon: 2, quantiles: [0.1, 0.5, 0.9])
        #expect(request.values == [1, 0, 310])
        #expect(request.time == .integers(last: 3, step: 1))
        #expect(request.observedCount == 3)

        let booleanURL = directory.appendingPathComponent("boolean.table.json")
        try TableTool.writeTable(columns: ["step", "sales"], rows: [[1, true], [2, false], [3, true]],
                                 to: booleanURL)
        let (booleanColumns, booleanRows) = try TableTool.readTable(from: booleanURL)
        #expect(throws: ForecastError.self) {
            _ = try ForecastRequest(columns: booleanColumns, rows: booleanRows, target: "sales", time: "step",
                                    horizon: 2, quantiles: [0.1, 0.5, 0.9])
        }
    }
}
