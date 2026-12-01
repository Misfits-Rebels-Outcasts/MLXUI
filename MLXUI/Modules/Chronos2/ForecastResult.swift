import Foundation

/// Turns a model's quantile output into the decision 5 table (issue #15, decisions 5–6).
nonisolated enum ForecastResult {
    /// Builds the forecast table for a validated request.
    ///
    /// - `quantiles` is `[horizon][21]`, already inverse-transformed into the target column's
    ///   units, with the levels ascending exactly as `ForecastRequest.modelQuantileLevels` orders
    ///   them (the reference does not re-order crossing quantiles).
    /// - The first column is the continued time column (or `step`, `1...horizon`, with no time
    ///   column); then one column per **requested** level, in request order, named `p` + the
    ///   percentage (`p1`, `p5`, `p10`, … `p99`).
    /// - Quantile cells are Swift `Double`s in the target column's units, with no rounding, so
    ///   `Table to Text` / CSV writes the full value.
    ///
    /// The function is pure, so two calls with the same request and quantiles produce equal tables.
    static func table(for request: ForecastRequest, quantiles: [[Double]]) -> (columns: [String], rows: [[Any?]]) {
        var columns: [String] = [request.time == nil ? "step" : (request.timeColumn ?? "step")]
        columns.append(contentsOf: request.quantileLevels.map(columnName(forLevel:)))

        // A request only ever carries levels that are in the model's list; the nearest-level
        // fallback keeps a hand-built request from indexing out of bounds.
        let levelIndices: [Int?] = request.quantileLevels.map { level in
            ForecastRequest.modelQuantileLevels.firstIndex(of: level)
                ?? nearestLevelIndex(to: level)
        }
        let timeValues = request.time?.continued(count: request.horizon)
            ?? (0 ..< request.horizon).map { ($0 + 1) as Any }

        var rows: [[Any?]] = []
        rows.reserveCapacity(request.horizon)
        for step in 0 ..< request.horizon {
            var row: [Any?] = []
            // `continued` returns exactly `horizon` values for every real column; the numeric
            // fallback only covers an unrepresentable date step.
            row.append(step < timeValues.count ? timeValues[step] : (step + 1))
            let source = step < quantiles.count ? quantiles[step] : []
            for index in levelIndices {
                if let index, index < source.count {
                    row.append(source[index])
                } else {
                    // The engine guarantees the [horizon][21] shape; a missing cell is NaN rather
                    // than a silently invented number.
                    row.append(Double.nan)
                }
            }
            rows.append(row)
        }
        return (columns, rows)
    }

    /// `0.01` → `p1`, `0.05` → `p5`, `0.1` → `p10`, `0.15` → `p15`, `0.5` → `p50`, `0.99` → `p99`.
    private static func columnName(forLevel level: Double) -> String {
        "p" + String(Int((level * 100).rounded()))
    }

    private static func nearestLevelIndex(to level: Double) -> Int {
        var bestIndex = 0
        var bestDistance = Double.infinity
        for (index, candidate) in ForecastRequest.modelQuantileLevels.enumerated() {
            let distance = abs(candidate - level)
            if distance < bestDistance {
                bestDistance = distance
                bestIndex = index
            }
        }
        return bestIndex
    }
}
