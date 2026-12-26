import Foundation
import MLX

/// CFM-R11-2 — the RAM-budgeted engine cache.
///
/// Each model row today builds a **fresh** stage from the registry and releases it at the
/// row boundary (`RealExecutor`'s "sequential load/release"), so a flow like
/// `01-SpokenSummary` reloads Whisper, then Qwen3, then Kokoro — the reload-per-row tax
/// R11-1 measured, and the reason MLX's freed-buffer cache grew to **12.3 GB** (journal
/// `2026-118`). This cache keeps a model's stage (the loaded engine) warm across rows within
/// a byte budget, keyed by `(model id, config)` so a different voice/language/maxTokens
/// build their own stage. An LRU evicts the least-recently-used engine first; each entry's
/// footprint is the catalog's `ramGB` (the same figure the preflight's largest-single-row
/// rule uses).
///
/// **Budget policy** (implementer's call, pending owner confirmation — the owner approved building R11-2 but did not pick the budget): a flat fraction of system RAM —
/// `max(4 GB, totalRAM × 0.6)` — which caps the retained pool that ran to 12.3 GB. The
/// same budget sets MLX's own `Memory.cacheLimit`, so freed buffers from evicted engines
/// don't pile up either. The preflight's largest-single-row rule stays the gate that every
/// engine individually fits RAM; the cache is bounded independently.
///
/// **S1-1b:** the byte accounting now lives in a shared `MemoryBudget` that `ModelContainerPool`
/// also reserves from — one budget for the process. An `EngineCache` built with just
/// `budgetBytes:` gets a *private* budget, which behaves exactly as this cache always did
/// (evict own LRU until it fits); `EngineCache.shared` uses `MemoryBudget.shared`.
nonisolated final class EngineCache: @unchecked Sendable, MemoryBudgetParticipant {
    /// Builds a stage for an installed model (the app's registry path).
    typealias Builder = @Sendable (ModelEntry, StageConfig) async throws -> any PipelineStage

    private struct Entry {
        let key: Key
        let model: ModelEntry
        let stage: any PipelineStage
        let bytes: Int64
        let reservation: MemoryBudget.Reservation
    }

    private struct Key: Hashable {
        let id: String
        let config: StageConfig
    }

    private let lock = NSLock()
    private var entries: [Key: Entry] = [:]
    /// Most-recently-used first (index 0). Eviction pops from the end.
    private var recency: [Key] = []
    private let budget: MemoryBudget
    /// S1-1 (T5): when `false`, an LLM stage counts **0** bytes here — `ModelContainerPool` owns
    /// LLM weights, and an LLM stage is now just a closure. Default `true` keeps this cache's
    /// standalone budget policy (and its tests) unchanged; only `shared` opts out.
    private let countsLLMWeights: Bool
    /// SC-2c: where a model's files are, for the real charge (`ModelLoadProfile`). Injectable for tests.
    private let modelDirectory: @Sendable (ModelEntry) -> URL

    /// `lock`/`unlock` are `noasync` — the SDK's push toward async-safe scoped locking.
    /// Wrapping the critical section in this synchronous helper keeps the lock/unlock pair
    /// out of `stage`'s async frame, which is otherwise held only across synchronous work.
    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }

    /// The app-wide cache. Its budget is fixed from system RAM at first access; the builder
    /// is passed per call (the registry isn't available at static-init time).
    static let shared = EngineCache(budget: .shared, countsLLMWeights: false)

    init(budget: MemoryBudget, countsLLMWeights: Bool = true,
         modelDirectory: @escaping @Sendable (ModelEntry) -> URL = { ModelStore.shared.directory(forHFModelID: $0.hfModelId) }) {
        self.budget = budget
        self.countsLLMWeights = countsLLMWeights
        self.modelDirectory = modelDirectory
        Memory.cacheLimit = Int(budget.capacityBytes)
        budget.register(self)
    }

    /// A cache with its own private budget (tests; behaves as the pre-S1-1b cache did).
    convenience init(budgetBytes: Int64, countsLLMWeights: Bool = true,
                     modelDirectory: @escaping @Sendable (ModelEntry) -> URL = { ModelStore.shared.directory(forHFModelID: $0.hfModelId) }) {
        self.init(budget: MemoryBudget(capacityBytes: budgetBytes), countsLLMWeights: countsLLMWeights,
                  modelDirectory: modelDirectory)
    }

    /// The default budget: `max(4 GB, total RAM × 0.6)`.
    static func defaultBudget(totalRAMGB: Double) -> Int64 {
        Int64(max(4, totalRAMGB * 0.6) * 1_073_741_824)
    }

    /// The engine for `model`/`config`: the cached instance when resident, else built via
    /// `builder` and cached. The footprint is reserved from the shared `MemoryBudget` first —
    /// evicting this cache's LRU engines, then the other cache's, until it fits.
    ///
    /// **Not leased** — see `lease(for:…)`. A caller that keeps using the stage after this returns (a flow row)
    /// must lease it, or a later load may evict the engine's reservation while its weights are still in use.
    func stage(for model: ModelEntry, config: StageConfig,
               builder: Builder) async throws -> any PipelineStage {
        try await acquire(for: model, config: config, maxWait: nil, leased: false, holder: nil, booksWeights: true,
                          footprintOverride: nil, builder: builder).stage
    }

    /// SC-2a: `stage(for:)`, leased. The engine is **in use until `hold` is released** (or dropped): LRU eviction
    /// skips it, an explicit `clear()` dooms it (its bytes stay booked until the release), and a build that can
    /// only fit by evicting it waits — at most `maxWait`, then `MemoryBudget.WaitError`.
    func lease(for model: ModelEntry, config: StageConfig, maxWait: Duration = MemoryBudget.defaultMaxWait,
               holder: MemoryBudget.HolderKind? = .flow, booksWeights: Bool = true, footprintOverride: Int64? = nil,
               builder: Builder) async throws -> (stage: any PipelineStage, hold: MemoryBudget.Hold) {
        let got = try await acquire(for: model, config: config, maxWait: maxWait, leased: true, holder: holder,
                                    booksWeights: booksWeights, footprintOverride: footprintOverride, builder: builder)
        return (got.stage, got.hold ?? .inert)
    }

    /// The stage for a flow row: leased, with the lease riding on the returned stage and returned when the row lets
    /// it go (its last use). A stage that books no bytes here (an LLM stage — its weights are leased in the pool by
    /// `LLMEngine`) comes back unwrapped.
    func leasedStage(for model: ModelEntry, config: StageConfig, maxWait: Duration = MemoryBudget.defaultMaxWait,
                     holder: MemoryBudget.HolderKind? = .flow, booksWeights: Bool = true, footprintOverride: Int64? = nil,
                     builder: Builder) async throws -> any PipelineStage {
        let (stage, hold) = try await lease(for: model, config: config, maxWait: maxWait, holder: holder,
                                            booksWeights: booksWeights, footprintOverride: footprintOverride, builder: builder)
        return hold.isInert ? stage : LeasedStage(inner: stage, hold: hold)
    }

    private func acquire(for model: ModelEntry, config: StageConfig, maxWait: Duration?, leased: Bool,
                         holder: MemoryBudget.HolderKind?, booksWeights: Bool, footprintOverride: Int64?,
                         builder: Builder) async throws -> (stage: any PipelineStage, hold: MemoryBudget.Hold?) {
        let key = Key(id: model.id, config: config)
        if let cached = withLock({ () -> (stage: any PipelineStage, hold: MemoryBudget.Hold?)? in
            guard let entry = entries[key] else { return nil }
            touchLocked(key)
            return (entry.stage, leased ? budget.hold(entry.reservation, label: model.id, holder: holder) : nil)
        }) {
            return cached
        }

        // Make room *before* building (peak memory must not briefly hold both).
        let bytes = booksWeights ? (footprintOverride ?? footprint(of: model)) : 0
        let reservation: MemoryBudget.Reservation
        if let maxWait {
            reservation = try await budget.reserveBounded(bytes: bytes, for: self, label: model.id, maxWait: maxWait,
                                                          pinned: .access(for: holder))
        } else {
            reservation = await budget.reserve(bytes: bytes, for: self, label: model.id, pinned: .access(for: holder))
        }

        let stage: any PipelineStage
        do {
            stage = try await builder(model, config)
        } catch {
            budget.release(reservation)
            throw error
        }

        let (result, hold, wasDuplicate) = withLock { () -> (any PipelineStage, MemoryBudget.Hold?, Bool) in
            // Two concurrent callers for one key both build; keep the first, drop the second.
            if let existing = entries[key] {
                touchLocked(key)
                return (existing.stage, leased ? budget.hold(existing.reservation, label: model.id, holder: holder) : nil, true)
            }
            entries[key] = Entry(key: key, model: model, stage: stage, bytes: bytes, reservation: reservation)
            touchLocked(key)
            // held before it is committed (evictable), in the same critical section
            return (stage, leased ? budget.hold(reservation, label: model.id, holder: holder) : nil, false)
        }
        if wasDuplicate { budget.release(reservation) } else { budget.commit(reservation) }
        return (result, hold)
    }

    /// `MemoryBudgetParticipant`: evict the least-recently-used engine that holds memory **and is not in use**
    /// (SC-2a).
    ///
    /// The ledger release is in the **same critical section** as the removal (MB-1): released afterwards, a
    /// concurrent requester could ask this cache in the gap, hear "nothing to evict", see the bytes still booked
    /// and nothing in flight, and take the "proceed over budget" exit. (Lock order is this cache's → the budget's;
    /// the budget never calls a participant while holding its own lock.)
    func evictLeastRecentlyUsed() async -> Bool {
        withLock {
            for key in recency.reversed() {
                guard let entry = entries[key], entry.bytes > 0 else { continue }
                guard budget.releaseIfUnheld(entry.reservation) else { continue }   // in use: not ours to take
                entries.removeValue(forKey: key)
                recency.removeAll { $0 == key }
                return true
            }
            return false
        }
    }

    /// SC-5a / SC-5b: what loading `model` for a Run window or a flow row adds to the ledger that isn't there yet — the
    /// engine if it isn't cached (the kind's real charge, `footprint(of:)` for a stage that books here; `ModelLoadProfile`
    /// for one whose engine books its own weights, the VLM, 0 for its weights when already resident), plus the per-call
    /// working set of a vision model. 0 = the run adds nothing.
    func bytesNeeded(for model: ModelEntry, config: StageConfig, booksWeights: Bool, footprintOverride: Int64? = nil) async -> Int64 {
        if booksWeights { return isCached(model, config: config) ? 0 : (footprintOverride ?? footprint(of: model)) }
        let directory = modelDirectory(model)
        // MC2-4: TranslateGemma's weights live in the shared LLM pool (`ModelContainerPool`), not the VLM pool, so a
        // Run window's load question has to ask that ledger. Its `ModelLoadProfile` row is the `.llm` form: files ×
        // 1.10, no working set (MC2-1).
        if model.runnerKind == .translate {
            let resident = await ModelContainerPool.shared.residentBytes(directory: directory) != nil
            let weights = resident ? 0 : ModelLoadProfile.charge(kind: .translate, directory: directory,
                                                                 catalogFallback: Int64(model.ramGB * 1_073_741_824))
            return weights + ModelLoadProfile.workingSetBytes(for: .translate)
        }
        let resident = await ModelContainerPool.vlm.residentBytes(directory: directory) != nil
        let weights = resident ? 0 : ModelLoadProfile.charge(kind: model.runnerKind, directory: directory,
                                                             catalogFallback: Int64(model.ramGB * 1_073_741_824))
        return weights + ModelLoadProfile.workingSetBytes(for: model.runnerKind)
    }

    /// SC-5a: whether an engine for `model`/`config` is cached (a load for it needs no room).
    func isCached(_ model: ModelEntry, config: StageConfig) -> Bool {
        withLock { entries[Key(id: model.id, config: config)] != nil }
    }

    /// Total cached footprint, in bytes (what each entry booked: the real charge, or the catalog's `ramGB` for a model
    /// whose files can't be measured).
    var totalCachedBytes: Int64 {
        withLock { totalBytesLocked() }
    }

    /// The number of warm engines currently held.
    var count: Int {
        withLock { entries.count }
    }

    /// SC-5c-b: drop one entry and release its reservation (deferred while a hold still has it). A per-run stage's
    /// engine loads its weights inside each call, so nothing stays resident after the run for the entry to account for.
    func discard(_ model: ModelEntry, config: StageConfig) {
        withLock {
            let key = Key(id: model.id, config: config)
            guard let entry = entries.removeValue(forKey: key) else { return }
            recency.removeAll { $0 == key }
            budget.releaseOrDefer(entry.reservation)
        }
    }

    /// Drop every engine (e.g. a "Clear Cache" action) — the next row reloads.
    func clear() {
        withLock {
            let held = entries.values.map(\.reservation)
            entries.removeAll()
            recency.removeAll()
            held.forEach { budget.releaseOrDefer($0) }   // same critical section as the removal (see evictLeastRecentlyUsed); an engine in use is doomed
        }
    }

    // MARK: - Lock-held helpers

    /// What a model books. An LLM stage books 0 when the pool owns its weights; everything else books its **real**
    /// charge (SC-2c, `ModelLoadProfile`: the files on disk × the kind's measured factor), and the catalog's `ramGB`
    /// only when the files aren't there to measure (or, for a kind nobody has measured, as a floor).
    func footprint(of model: ModelEntry) -> Int64 {
        if !countsLLMWeights && model.runnerKind == .llm { return 0 }
        // MP7-4: the staged Klein engine holds one component at a time (about 5.9 GB at 1024 x 1024), not its 16 GB of files x 1.10.
        if let staged = Flux2KleinBooking.bytes(for: model) { return staged }
        if model.hfModelId == GraniteDoclingCheckpoint.repository { return GraniteDoclingCheckpoint.peakBytes }
        if model.hfModelId == RealESRGANCheckpoint.repository { return RealESRGANCheckpoint.peakBytes }
        if model.hfModelId == SVGCheckpoint.repository { return SVGCheckpoint.peakBytes }
        if model.hfModelId == DemucsCheckpoint.repository { return DemucsCheckpoint.peakBytes }
        if model.hfModelId == LaMaCheckpoint.repository { return LaMaCheckpoint.peakBytes }
        if model.hfModelId == DDColorCheckpoint.repository { return DDColorCheckpoint.peakBytes }
        if model.hfModelId == SCUNetCheckpoint.repository { return SCUNetCheckpoint.peakBytes }
        if model.hfModelId == Florence2Checkpoint.repository { return Florence2Checkpoint.peakBytes }
        if model.hfModelId == UVDocCheckpoint.repository { return UVDocCheckpoint.peakBytes }
        return ModelLoadProfile.charge(kind: model.runnerKind, directory: modelDirectory(model),
                                       catalogFallback: Int64(model.ramGB * 1_073_741_824))
    }

    private func totalBytesLocked() -> Int64 {
        entries.values.reduce(0) { $0 + $1.bytes }
    }

    private func touchLocked(_ key: Key) {
        recency.removeAll { $0 == key }
        recency.insert(key, at: 0)
    }
}

/// MP7-4-FIX-1: a stage that knows what one run of it needs, from its own settings (a size or a quantize the catalog's single `ramGB` cannot express).
/// `LeasingStage` books this instead of `EngineCache.footprint(of:)` when it is non-nil.
nonisolated protocol LeaseSized {
    var leaseBytes: Int64? { get }
}

/// SC-2a — a cached stage with its lease riding on it. The lease is returned when the wrapper is dropped, i.e. when
/// the flow row that asked for the stage is done with it (the hold's deinit; `release()` is explicit and idempotent).
nonisolated struct LeasedStage: PipelineStage {
    let inner: any PipelineStage
    let hold: MemoryBudget.Hold

    var id: String { inner.id }
    var name: String { inner.name }
    var accepts: MediaKind { inner.accepts }
    var produces: MediaKind { inner.produces }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try await inner.run(input, progress: progress)
    }
}

// MARK: - SC-2b — Run windows, and the engines the cache doesn't own

/// Marks a `ModelSDK` whose stage is a thin closure over an engine that **books its own weights** in the shared
/// budget when it loads (the VLM pool, the Laya and CLM lease caches). The cache must then book those stages at
/// 0 — as it already does for an LLM stage — or the same weights would be charged twice.
protocol StageBooksOwnWeights {}

/// SC-2b — a stage handed to a **Run window** (the registry-driven sheet for a non-LLM model). It leases the
/// model's engine from `EngineCache` **for each run** (SC-2b-b): acquired when `run` starts, returned in a `defer`
/// when it ends, including on cancel and throw — the same rule as a chat turn. An open, idle window holds nothing:
/// between runs the engine stays cached (warm) and evictable, so a forgotten window can't make chat, flows or the
/// server wait. A Run window and a flow row for the same model and config share one engine: both go through the same
/// cache key.
///
/// There is no pre-load on open: reserving takes the same lease the run does, and nothing about opening a window
/// needs the engine until the user presses Run. A run that has to wait for room throws the `MemoryBudget.WaitError`
/// (after its bound, or at once when cancelled), whose sentence the Run view's existing error bar already shows; the
/// next run simply tries again.
nonisolated final class LeasingStage: PipelineStage, @unchecked Sendable {
    let model: ModelEntry
    let config: StageConfig
    private let cache: EngineCache
    private let probe: any PipelineStage
    private let booksWeights: Bool
    private let maxWait: Duration
    /// SC-5a: asks before a run pushes out a model other apps are being served. `nil` = no question (tests, non-sheet use).
    let confirmer: ServedLoadConfirmer?
    /// SC-5c: a per-run stage. Its per-run settings (seed, voice, speed, steps, prompt) ride on `probe`, which the run
    /// executes; the engine cache is keyed without them (they don't change the weights), so a new seed books no second engine.
    private let perRun: Bool
    private var cacheConfig: StageConfig { perRun ? config.weightsOnly : config }
    private let lock = NSLock()
    private var active = 0

    /// `probe` is the stage the SDK built for `model`/`config` (cheap: engines load on first run). It gives this
    /// stage its identity now, and is the builder's result if the cache doesn't already hold one.
    init(model: ModelEntry, config: StageConfig, probe: any PipelineStage, booksWeights: Bool = true,
         cache: EngineCache = .shared, maxWait: Duration = MemoryBudget.defaultMaxWait,
         confirmer: ServedLoadConfirmer? = nil, perRun: Bool = false) {
        self.perRun = perRun
        self.model = model
        self.config = config
        self.probe = probe
        self.booksWeights = booksWeights
        self.cache = cache
        self.maxWait = maxWait
        self.confirmer = confirmer
    }

    /// SC-5a: what this run needs room for that isn't there yet — the engine if it isn't cached (the kind's real charge,
    /// `EngineCache.footprint` for a stage that books here; `ModelLoadProfile` for one whose engine books its own
    /// weights, the VLM), plus the per-call working set of a vision model. 0 = the run adds nothing to the ledger.
    func bytesNeeded() async -> Int64 {
        await cache.bytesNeeded(for: model, config: cacheConfig, booksWeights: booksWeights, footprintOverride: sizedBytes)
    }

    /// MP7-4-FIX-1: a stage whose memory depends on its own settings (Klein: size and quantize) says what this run books.
    private var sizedBytes: Int64? { (probe as? LeaseSized)?.leaseBytes }

    var id: String { probe.id }
    var name: String { probe.name }
    var accepts: MediaKind { probe.accepts }
    var produces: MediaKind { probe.produces }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        let probe = self.probe
        // SC-7 (gate F): in Dedicated server mode a Run window runs nothing; the sentence reaches the view's error bar.
        if let refusal = RunAdmission.canLoadModel(surface: .runWindow) { throw refusal }
        // SC-5a (gate D): ask before pushing out a model other apps are being served. Cancel = the run doesn't start
        // (a `CancellationError`, which the Run views already treat as "stopped", not as a failure).
        if let confirmer {
            let needed = await bytesNeeded()
            guard await confirmer.confirm(modelName: model.displayName, loadBytes: needed, requester: .runWindow)
            else { throw CancellationError() }
        }
        // every load inside the run is the Run window's, whatever holder the engine itself names
        // BCC-1 (R18): the Run window's MLX buffer pool is capped at the Local Server's 1 GiB for the run (see `ServeMLXMemory.scoped`).
        return try await ServeMLXMemory.shared.scoped { try await MemoryBudget.RunWindowScope.$holder.withValue(.runWindow) {
            let (stage, hold) = try await cache.lease(for: model, config: cacheConfig, maxWait: maxWait,
                                                      holder: .runWindow, booksWeights: booksWeights,
                                                      footprintOverride: sizedBytes) { _, _ in probe }
            lock.lock(); active += 1; lock.unlock()
            defer {
                hold.release()                                     // on return, throw and cancel alike
                if perRun { cache.discard(model, config: cacheConfig) }     // SC-5c-b: nothing resident to account for
                lock.lock(); active -= 1; lock.unlock()
            }
            return try await (perRun ? probe : stage).run(input, progress: progress)
        } }
    }

    /// Whether a run is in progress (and so the engine is leased).
    var isRunning: Bool { lock.lock(); defer { lock.unlock() }; return active > 0 }

    /// SC-5c: a Run window's per-run stage for the six views that used to build their own. `stage` is the one the sheet
    /// handed; `make` builds the stage for this run's settings (`config` carries them for the record — the cache ignores
    /// them). Not a `LeasingStage` (a test, a non-sheet caller): just `make`'s stage.
    static func perRun(_ stage: any PipelineStage, config: StageConfig,
                       make: (StageConfig) -> any PipelineStage) -> any PipelineStage {
        let made = make(config)
        guard let old = stage as? LeasingStage else { return made }
        return LeasingStage(model: old.model, config: config, probe: made, booksWeights: old.booksWeights,
                            cache: old.cache, maxWait: old.maxWait, confirmer: old.confirmer, perRun: true)
    }

    /// A Run view's per-run rebuild (OCR prompt, Whisper language): a stage for the new config (config is part of the
    /// cache key, so a different language/prompt is its own cached engine). Nothing is held between runs, so there is
    /// no lease to hand over. When `stage` is not a `LeasingStage` (a test, a non-sheet caller) this is the SDK's
    /// plain `makeStage`.
    static func rebuilding(_ stage: any PipelineStage, model: ModelEntry, sdk: (any ModelSDK)?,
                           config: StageConfig) -> (any PipelineStage)? {
        guard let sdk, let fresh = try? sdk.makeStage(for: model, config: config) else { return nil }
        guard let old = stage as? LeasingStage else { return fresh }
        return LeasingStage(model: model, config: config, probe: fresh, booksWeights: old.booksWeights,
                            cache: old.cache, maxWait: old.maxWait, confirmer: old.confirmer)
    }
}

/// SC-2b — a per-directory cache of loaded engines on the shared budget, for the engines that are not LLM
/// containers (Laya, CLM). Real bytes (the safetensors under the directory × the measured load factor), a lease
/// per use, held entries skipped by eviction — the same `ResidentPool` the LLM weights live in, so every load is
/// on one ledger.
actor EngineLeaseCache<Engine: Sendable> {
    typealias Lease = ResidentPool<Engine>.Lease
    private let pool: ResidentPool<Engine>
    private let load: @Sendable (URL) async throws -> Engine
    nonisolated let budget: MemoryBudget

    /// Booked on top of `charge(directory:)`, for an engine whose measured peak is far over the decision kind's factor.
    private let workingSetBytes: Int64

    init(budget: MemoryBudget = .shared, workingSetBytes: Int64 = 0, load: @escaping @Sendable (URL) async throws -> Engine) {
        self.budget = budget
        self.pool = ResidentPool(budget: budget)
        self.load = load
        self.workingSetBytes = workingSetBytes
    }

    /// What loading `directory` books: every safetensors file under it (an engine may keep its encoder and heads in
    /// subdirectories) × the decision kind's measured factor (`ModelLoadProfile`); the directory's whole size when it
    /// has none.
    nonisolated static func charge(directory: URL) -> Int64 {
        ModelLoadProfile.charge(kind: .decision, directory: directory, catalogFallback: nil)     // SC-2c: the one table
    }

    /// The engine, **leased**: in use until `release()`. Eviction skips it; a load that can only fit by evicting it
    /// waits (`maxWait`) and then throws `MemoryBudget.WaitError`.
    func lease(for directory: URL, holder: MemoryBudget.HolderKind? = nil,
               maxWait: Duration = MemoryBudget.defaultMaxWait) async throws -> Lease {
        let load = self.load
        return try await pool.lease(for: directory.path, bytes: Self.charge(directory: directory) + workingSetBytes,
                                    maxWait: maxWait, holder: holder) { try await load(directory) }
    }

    /// Unleased (tests, callers that only need the load to have happened).
    func engine(for directory: URL) async throws -> Engine {
        let load = self.load
        return try await pool.value(for: directory.path, bytes: Self.charge(directory: directory) + workingSetBytes) { try await load(directory) }
    }

    /// SC-5a: what a Run window's load of `directory` adds to the ledger — 0 when the engine is already resident.
    func bytesNeeded(directory: URL) async -> Int64 {
        await pool.residentBytes(for: directory.path) != nil ? 0 : Self.charge(directory: directory) + workingSetBytes
    }

    var residentKeys: [String] { get async { await pool.residentKeys } }
    func evict(directory: URL) async { await pool.evict(key: directory.path) }
    func clear() async { await pool.clear() }
}
