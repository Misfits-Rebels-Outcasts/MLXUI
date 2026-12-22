import Foundation

/// SPEC-Q279 (GitHub issue #15 decision 9, owner ruling 2026-11-19): the `Forecast` row's settings.
///
/// Four settings: `target=` and `horizon=` are required, `time=` and `quantiles=` are optional. **Any other key or a
/// bare token is refused by name, never ignored**; `ForecastRequest` then applies decisions 5–7 to the values.
nonisolated enum ForecastRowRequest {
    /// AS-1: the *Add a setting…* menu offers exactly these; `make` refuses any other key and reads each one.
    static let acceptedSettings = ["target", "horizon", "time", "quantiles"]

    /// The validated request for one row and its table. `path` is the row the refusal sentence names.
    static func make(settings: String?, columns: [String], rows: [TableTool.Row], path: String) throws -> ForecastRequest {
        let flow = FlowSettings(settings)
        let takes = "it takes target=, horizon=, time= and quantiles="
        if let unknown = flow.orderedKeys.first(where: { !acceptedSettings.contains($0) }) {
            throw FlowError.stageFailure(row: path, message: "Forecast doesn't take a `\(unknown)` setting — \(takes).")
        }
        // `target=unit sales` splits at the space, so the leftover word is the usual sign of a missing pair of quotes.
        if let bare = flow.firstBare() {
            throw FlowError.stageFailure(
                row: path,
                message: "Forecast doesn't take `\(bare)` on its own — \(takes); put a name with spaces in quotes, "
                    + "like target=\"unit sales\".")
        }
        do {
            return try ForecastRequest(columns: columns, rows: rows,
                                       target: flow.value(for: "target"),
                                       time: flow.value(for: "time"),
                                       horizon: flow.value(for: "horizon"),
                                       quantiles: flow.value(for: "quantiles"))
        } catch let error as ForecastError {
            throw FlowError.stageFailure(row: path, message: ForecastError.sentence(for: error))
        }
    }
}

nonisolated extension RealExecutor {
    /// The `Forecast` row: exactly one table in, `ForecastRowRequest`, then the injected `forecast` seam. The output is
    /// the decision-5 quantile table only, without the history (decision 9). Every refusal names the row.
    func runForecast(_ model: ModelEntry, row: Row, inputs: [Asset], path: String) async throws -> Asset {
        guard inputs.count == 1 else {
            throw FlowError.badInputCardinality(row: path, expected: "a table input", got: inputs.count)
        }
        guard let item = inputs[0].items.first, item.kind == .table, let tablePath = item.path else {
            throw FlowError.badInputCardinality(row: path, expected: "a table input", got: inputs[0].items.count)
        }

        let table: (columns: [String], rows: [TableTool.Row])
        do {
            table = try TableTool.readTable(from: tablePath)
        } catch let error as FlowError {
            throw error
        } catch {
            throw FlowError.stageFailure(row: path, message: "Forecast couldn't read the table input.")
        }
        let request = try ForecastRowRequest.make(settings: row.settings, columns: table.columns, rows: table.rows,
                                                  path: path)

        let result: Chronos2Forecast
        do {
            result = try await forecast(model.id, request)
        } catch let error as CancellationError {
            throw error   // a stopped run isn't a failed row
        } catch {
            throw FlowError.stageFailure(row: path, message: ForecastError.sentence(for: error))
        }

        let output = ForecastResult.table(for: request, quantiles: result.quantiles)
        do {
            return Asset(items: [try TableTool.tableItem(columns: output.columns, rows: output.rows, in: blobDirectory)])
        } catch {
            throw FlowError.writeFailed(row: path, path: "the forecast table")
        }
    }
}
