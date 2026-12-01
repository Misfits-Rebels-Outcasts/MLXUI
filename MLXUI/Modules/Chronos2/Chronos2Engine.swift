import Foundation
import MLX

/// One forecast run's result (issue #15, decisions 5–7). The binding contract CH-9 and the Run screen use.
nonisolated struct Chronos2Forecast: Sendable, Equatable {
    /// The target history the model saw, after decision 7's truncation; `nil` is a missing observation.
    let history: [Double?]
    /// `[horizon][21]` in the target column's units (the inverse transform is applied), level order =
    /// `quantileLevels`. Crossing quantiles are left as the model produced them (the reference does not re-order).
    let quantiles: [[Double]]
    /// The number of future steps, `1...1024`.
    let horizon: Int
    /// The model's 21 quantile levels, ascending (the reference's `chronos_config.quantiles`).
    let quantileLevels: [Double]
    /// Points dropped from the front so the series fits decision 7's 8,192-value context.
    let droppedPointCount: Int
}

/// CH-7 — the Chronos-2 engine: `ForecastRequest` → the MLX forward pass → `Chronos2Forecast`.
///
/// **Thread-bound MLX arrays (Trap 8, mlx-swift 0.32).** The forward pass builds its input, evaluates and reads the
/// result inside one synchronous [`forecastOnDisk`](forecastOnDisk(_:modelDirectory:)) call with no `await` between
/// them; every array the model hands back is read through `MLXErrorGuard.read` (which evaluates under `withError`
/// first, so a failed array throws instead of segfaulting), and `Memory.clearCache()` releases the buffer cache
/// afterwards. The only asynchronous part of [`forecast`](forecast(_:modelDirectory:budget:step:)) is the memory
/// lease that makes room before the load; the `Step` seam it calls is the synchronous MLX work.
///
/// **The booking (decision 7; CH-8 replaces the provisional row).** One run books
/// `ModelLoadProfile.charge(kind: .forecast, …)` (the safetensors' measured factor, or the catalog fallback when
/// nothing is measurable) plus the `.forecast` row's per-call working set, held on the shared `MemoryBudget` for the
/// length of the run and given back after it — so the `.forecast` model is on the ledger while it is resident.
/// `Chronos2SDK` is `StageBooksOwnWeights`, so `EngineCache` books 0 for the stage and the weights are charged once.
nonisolated enum Chronos2Engine {

    // MARK: - The installed folder

    /// The installed-model directory for a catalog id, mirroring `InstallManager`'s layout
    /// (`Application Support/AI Browser/models/{id}`).
    static func installedModelDirectory(id: String) -> URL {
        ModelStore.shared.directory(forModelID: id)
    }

    static func load(directory: URL) throws -> Chronos2Model.Loaded {
        try Chronos2Model.load(directory: directory)
    }

    // MARK: - The run

    /// The synchronous load + forward pass of one run. Tests pass their own through `forecast(_:modelDirectory:budget:step:)`.
    typealias Step = @Sendable (ForecastRequest, URL) throws -> Chronos2Forecast

    /// What one run books on the shared budget: the `.forecast` row's resident charge. `catalogFallback` is the
    /// catalog's `ramGB` in bytes, used only when the folder has no safetensors to measure.
    static func charge(directory: URL, catalogFallback: Int64? = nil) -> Int64 {
        ModelLoadProfile.charge(kind: .forecast, directory: directory, catalogFallback: catalogFallback)
            + ModelLoadProfile.workingSetBytes(for: .forecast)
    }

    /// The budget's view of the forecaster: nothing stays resident between runs, so there is never anything to evict.
    private nonisolated final class RunBooking: MemoryBudgetParticipant {
        func evictLeastRecentlyUsed() async -> Bool { false }
    }

    nonisolated private static let bookingOwner = RunBooking()

    /// Book `bytes` for one run, **held** (so another load waits for it rather than going over budget) under the
    /// holder the run runs under; the budget may evict other caches' idle engines to make room. Waits at most
    /// `MemoryBudget.defaultMaxWait`, then throws the budget's own `MemoryBudget.WaitError`; a run cancelled while it
    /// waits is a `CancellationError`. The caller ends it with `budget.release(reservation)`.
    private static func book(_ bytes: Int64, for modelDirectory: URL, in budget: MemoryBudget) async throws
        -> (reservation: MemoryBudget.Reservation, hold: MemoryBudget.Hold) {
        let holder = MemoryBudget.RunWindowScope.holder ?? .flow
        // A directory path is a model's identity in every other engine's ledger label; no content ever reaches it.
        let label = modelDirectory.lastPathComponent
        let reservation: MemoryBudget.Reservation
        do {
            reservation = try await budget.reserveBounded(bytes: bytes, for: bookingOwner, label: label,
                                                          maxWait: MemoryBudget.defaultMaxWait,
                                                          pinned: .access(for: holder))
        } catch let error as MemoryBudget.WaitError {
            try Task.checkCancellation()   // a cancelled wait is a cancellation, not a refusal
            throw error
        }
        let hold = budget.hold(reservation, label: label, holder: holder)   // held before it is committed
        budget.commit(reservation)
        return (reservation, hold)
    }

    /// Forecast `request` from the installed checkpoint in `modelDirectory`.
    ///
    /// Refuses a missing install with `Chronos2Error.missingFile`'s plain sentence **before** any booking or load.
    /// Loads the folder, runs the forward pass, slices the quantile head to `request.horizon` and returns
    /// `[horizon][21]` in the target column's units. Throws `MemoryBudget.WaitError` when the run cannot make room,
    /// `CancellationError` for a cancelled wait, and one plain sentence for anything else.
    static func forecast(_ request: ForecastRequest, modelDirectory: URL,
                         budget: MemoryBudget = .shared,
                         step: Step = forecastOnDisk) async throws -> Chronos2Forecast {
        try requireInstalledFiles(in: modelDirectory)
        let bytes = charge(directory: modelDirectory)
        do {
            let booking = try await book(bytes, for: modelDirectory, in: budget)
            // Every exit: the model (a local of `step`) is gone with `step`; return MLX's buffer cache, then give the
            // booking back.
            defer {
                Memory.clearCache()
                budget.release(booking.reservation)
                booking.hold.release()
            }
            return try step(request, modelDirectory)
        } catch let error as CancellationError {
            throw error
        } catch let error as MemoryBudget.WaitError {
            throw error          // the app's standard memory sentence
        } catch let error as ForecastError {
            throw error          // CH-6's refusals, shown as written
        } catch let error as Chronos2Error {
            throw error          // the loader's / forward pass's plain sentence
        } catch let error as StageError {
            throw error
        } catch {
            throw StageError.engineFailure(stage: "Chronos-2", underlying: error)
        }
    }

    /// The refusal before any model work: both published files must be there. The sentence is
    /// `Chronos2Error.missingFile`'s ("… Install the model again."), shown as written by the Run screen.
    private static func requireInstalledFiles(in directory: URL) throws {
        let manager = FileManager.default
        for name in ["config.json", "model.safetensors"]
        where !manager.fileExists(atPath: directory.appendingPathComponent(name).path) {
            throw Chronos2Error.missingFile(name)
        }
    }

    /// The real `Step`: load the published checkpoint, build the `[1, L]` context (NaN where missing) and its `[1, L]`
    /// 1/0 observation mask, run one forward pass for `ceil(horizon / 16)` output patches, then slice and read the head.
    ///
    /// Everything here is synchronous MLX work on the calling thread — build, evaluate, read, with no `await` between
    /// (Trap 8). The read goes through `MLXErrorGuard.read`, so a failed evaluation throws instead of dereferencing a
    /// buffer-less array.
    static func forecastOnDisk(_ request: ForecastRequest, modelDirectory: URL) throws -> Chronos2Forecast {
        // The buffer cache is MLX's, not the model's: release it once the arrays are read (and on every exit).
        defer { Memory.clearCache() }
        let loaded = try load(directory: modelDirectory)
        let config = loaded.config
        let values = request.values
        guard !values.isEmpty else {
            throw Chronos2Error.badInput("there is no history to forecast")
        }
        let length = values.count
        let context = MLXArray(values.map { Float($0 ?? .nan) }).reshaped(1, length)
        let mask = MLXArray(values.map { $0 == nil ? Float(0) : Float(1) }).reshaped(1, length)
        let outputPatches = config.outputPatches(for: request.horizon)
        let output = try MLXErrorGuard.guarded {
            try loaded.model.quantilePredictions(
                context: context, mask: mask, numOutputPatches: outputPatches)
        }
        // `.quantilePreds` is `[1, 21, outputPatches * 16]`; decision 5 wants the first `horizon` steps as
        // `[horizon][21]`. Plain range slices only (no index-after-index gather, Trap 8), read once.
        let head = output.quantilePreds[0..., 0..., 0 ..< request.horizon]
        let flat = try MLXErrorGuard.read(head, as: Float.self)
        guard flat.count == config.numQuantiles * request.horizon else {
            throw Chronos2Error.badInput(
                "the quantile head returned \(flat.count) values, expected \(config.numQuantiles * request.horizon)")
        }
        let quantiles: [[Double]] = (0 ..< request.horizon).map { step in
            (0 ..< config.numQuantiles).map { level in
                Double(flat[level * request.horizon + step])
            }
        }
        return Chronos2Forecast(history: values, quantiles: quantiles, horizon: request.horizon,
                                quantileLevels: config.quantiles, droppedPointCount: request.droppedPointCount)
    }
}
