import Foundation

/// The loaded guard per model directory, on the shared `MemoryBudget` (the `LayaEngineCache` shape).
actor InjectionGuardEngineCache {
    static let shared = InjectionGuardEngineCache()
    private let cache: EngineLeaseCache<InjectionGuardEngine>

    /// A long text added 2,056 MiB (2.156 GB) at its peak on the real checkpoint (PIG-1, 2026-12-23), of which the decision
    /// kind's factor covers 0.675 GB. The rest, rounded up. Text length doesn't matter: windows run one at a time.
    static let windowBytes: Int64 = 1_500_000_000

    init(budget: MemoryBudget = .shared) {
        cache = EngineLeaseCache(budget: budget, workingSetBytes: Self.windowBytes) { try await InjectionGuardEngine.load(modelDirectory: $0) }
    }

    /// What loading `directory` adds to the ledger (0 when resident).
    func bytesNeeded(directory: URL) async -> Int64 { await cache.bytesNeeded(directory: directory) }

    /// Loads if needed and scores `text`, holding the engine for the length of the call.
    @concurrent nonisolated func check(
        _ text: String, directory: URL, holder: MemoryBudget.HolderKind,
        progress: @Sendable (Double) -> Void = { _ in }
    ) async throws -> InjectionGuardVerdict {
        // The 1 GiB cap on MLX's buffer pool: without it a long text left 1.4 GB of freed buffers behind.
        try await ServeMLXMemory.shared.scoped {
            try await MLXErrorGuard.guardedRun {
                let lease = try await self.lease(for: directory, holder: holder)
                defer { lease.release() }
                return try lease.value.check(text, progress: progress)
            }
        }
    }

    private func lease(
        for directory: URL, holder: MemoryBudget.HolderKind
    ) async throws -> EngineLeaseCache<InjectionGuardEngine>.Lease {
        try await cache.lease(for: directory, holder: holder)
    }
}

/// Text in, `{"label": "safe" | "injection", "score": 0…1}` out.
nonisolated struct InjectionGuardStage: PipelineStage {
    let id: String
    let name: String
    let directory: URL
    var accepts: MediaKind { .text }
    var produces: MediaKind { .text }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .text)
        guard case .text(let text) = input else { throw StageError.kindMismatch(expected: .text, got: input.kind) }
        let verdict = try await InjectionGuardEngineCache.shared.check(
            text, directory: directory, holder: .flow, progress: progress)
        let label = verdict.isInjection ? "injection" : "safe"
        return .text("{\"label\": \"\(label)\", \"score\": \(String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), verdict.score))}")
    }
}

nonisolated struct InjectionGuardSDK: ModelSDK, StageBooksOwnWeights {
    let id = "injection-guard"

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .decision && model.source == .mlx && model.family == InjectionGuardCheckpoint.family ? .exact : .no
    }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        InjectionGuardStage(id: model.id, name: model.displayName,
                            directory: ModelStore.shared.directory(forModelID: model.id))
    }
}
