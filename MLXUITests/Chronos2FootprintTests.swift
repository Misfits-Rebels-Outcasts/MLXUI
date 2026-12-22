import Darwin
import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// CH-8 — the footprint measurement for Chronos-2. It **measures**; it does not change the catalog's `ramGB` (the
/// maintainers set that from their own run).
///
/// Shape: `DepthAnythingFootprintTests` / the DeepFilterNet harness — `phys_footprint`
/// (`task_info(TASK_VM_INFO)`, what Activity Monitor and jetsam count) sampled every 20 ms through the whole Run
/// path: request construction, the installed-checkpoint load, the forward pass, and the decision-5 table.
///
/// Skipped unless the weights are installed **and** `MLXUI_TEST_CHRONOS_FOOTPRINT=1`
/// (`TEST_RUNNER_MLXUI_TEST_CHRONOS_FOOTPRINT=1` on the xcodebuild line).
///
/// One line per phase: `CHRONOSFOOTPRINT phase=… horizon=… patches=… peakGB=… peakMiB=… baselineMiB=…
/// mlxPeakGB=… wall=…`.
@Suite(.serialized)
struct Chronos2FootprintTests {
    static let env = ProcessInfo.processInfo.environment

    static var enabled: Bool {
        Chronos2RealLoad.canRun
            && (env["MLXUI_TEST_CHRONOS_FOOTPRINT"] ?? env["TEST_RUNNER_MLXUI_TEST_CHRONOS_FOOTPRINT"]) == "1"
    }

    /// The three phases decision 7's worst case and the issue's CH-8 names.
    static let phases = ["a-h12", "b-h64", "worst-h1024"]

    /// A request from a checked-in fixture case, as the Run screen would build it: one row per sample, `nil` for a
    /// missing value, an integer time column when the case has none.
    static func request(caseName: String, target: String, time: String?, horizon: Int) throws -> ForecastRequest {
        let (context, mask) = try Chronos2Fixtures.input(caseName)
        let values = try MLXErrorGuard.read(context, as: Float.self)
        let observed = try MLXErrorGuard.read(mask, as: Float.self)
        var columns = [target]
        if let time { columns.insert(time, at: 0) }
        var rows: [[Any?]] = []
        rows.reserveCapacity(values.count)
        for index in 0 ..< values.count {
            let cell: Any? = observed[index] > 0 ? Double(values[index]) : nil
            rows.append(time == nil ? [cell] : [index + 1, cell])
        }
        return try ForecastRequest(columns: columns, rows: rows, target: target, time: time,
                                   horizon: horizon, quantiles: [0.1, 0.5, 0.9])
    }

    /// The worst case decision 7 allows: 8,192 values (the full context) at horizon 1,024 (64 output patches).
    static func worstCaseRequest() throws -> ForecastRequest {
        var values: [Any?] = []
        values.reserveCapacity(8_192)
        for index in 0 ..< 8_192 {
            // Deterministic trend + weekly season: every value observed, so the context is never masked out.
            let trend = 1_000.0 + Double(index) * 0.5
            let season = 25.0 * sin(Double(index % 7) / 7.0 * 2 * .pi)
            values.append(trend + season)
        }
        return try ForecastRequest(columns: ["value"], rows: values.map { [$0] }, target: "value",
                                   time: nil, horizon: 1_024, quantiles: [0.1, 0.5, 0.9])
    }

    static func request(phase: String) throws -> ForecastRequest {
        switch phase {
        case "a-h12": return try request(caseName: "a", target: "sales", time: "step-month", horizon: 12)
        case "b-h64": return try request(caseName: "b", target: "orders", time: "day", horizon: 64)
        case "worst-h1024": return try worstCaseRequest()
        default: throw Chronos2Error.badInput("unknown footprint phase \(phase)")
        }
    }

    @Test(.enabled(if: Chronos2FootprintTests.enabled), arguments: Chronos2FootprintTests.phases)
    func footprint(phase: String) async throws {
        let directory = try #require(Chronos2RealLoad.directory)
        let request = try Self.request(phase: phase)
        Memory.clearCache()
        Memory.peakMemory = 0
        let baseline = FootprintTracker.phys()
        let tracker = FootprintTracker()
        tracker.note(baseline)
        let sampler = Task.detached {
            while !Task.isCancelled {
                tracker.note(FootprintTracker.phys())
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        let started = Date()
        // The whole Run path: the engine's booking + load + forward pass + read, then the decision-5 table.
        let forecast = try await Chronos2Engine.forecast(request, modelDirectory: directory)
        let table = ForecastResult.table(for: request, quantiles: forecast.quantiles)
        let wall = Date().timeIntervalSince(started)
        tracker.note(FootprintTracker.phys())
        sampler.cancel()
        #expect(table.rows.count == request.horizon)
        #expect(fallbackVisible(forecast))
        let mib = 1_048_576.0
        let patches = (try? Chronos2Weights.loadConfig(directory: directory))
            .map { $0.outputPatches(for: request.horizon) } ?? 0
        let line = String(
            format: "CHRONOSFOOTPRINT phase=%@ horizon=%d patches=%d peakGB=%.3f peakMiB=%.0f baselineMiB=%.0f "
                + "mlxPeakGB=%.3f wall=%.2f",
            phase, request.horizon, patches,
            Double(tracker.runPeak) / 1e9, Double(tracker.runPeak) / mib, Double(baseline) / mib,
            Double(Memory.snapshot().peakMemory) / 1e9, wall)
        print(line)
        // The sandboxed test host cannot write the caller's folder; also append to its temporary directory so the
        // measurement can be collected (the maintainers run this on their own Mac).
        if let data = (line + "\n").data(using: .utf8) {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("CHRONOSFOOTPRINT.txt")
            if let handle = try? FileHandle(forWritingTo: url) {
                handle.seekToEndOfFile()
                handle.write(data)
                try? handle.close()
            } else {
                try? data.write(to: url)
            }
        }
    }

    /// A quick sanity check that the run produced finite numbers (a load or forward mistake shows up here first).
    private func fallbackVisible(_ forecast: Chronos2Forecast) -> Bool {
        forecast.quantiles.allSatisfy { step in
            step.count == forecast.quantileLevels.count && step.allSatisfy(\.isFinite)
        }
    }
}

/// CH-8 — the `.forecast` `ModelLoadProfile` row must not under-book the highest peak this suite measures.
struct Chronos2MemoryBookingTests {
    @Test func theLedgerBooksTheMeasuredWorkingSet() {
        let row = ModelLoadProfile.entry(for: .forecast)
        #expect(row.measured, "the row is measured (CH-8), not the provisional default")
        #expect(row.workingSetBytes == 900_000_000, "the measured working set, rounded up to 0.05 GB")
        #expect(ModelLoadProfile.workingSetBytes(for: .forecast) == row.workingSetBytes)
        // Never under the highest measured peak: 477,930,472 B of files x 1.10 + the working set >= 1.401 GB.
        let files = Int64(477_930_472)
        let booked = ModelWeightCharge.charge(onDiskBytes: files) + row.workingSetBytes
        #expect(booked >= 1_401_000_000, "the booking \(booked) B is under the measured 1.401 GB peak")
    }
}
