import Foundation
import SwiftUI

/// The loaded reranker per model directory, on the shared `MemoryBudget` (the `InjectionGuardEngineCache` shape).
actor Qwen3VLRerankEngineCache {
    static let shared = Qwen3VLRerankEngineCache()
    private let cache: EngineLeaseCache<Qwen3VLReranker>

    /// The highest peak on the real checkpoint was 4.98 GB for the whole process (`Qwen3VLRerankSmokeTests`, 2026-12-23: a
    /// 4096 x 4096 image with a caption of thousands of words). The decision factor books 3.17 GB of it (2.64 GB of files x 1.20);
    /// this is the rest, rounded up.
    static let workingSetBytes: Int64 = 1_850_000_000

    init(budget: MemoryBudget = .shared) {
        cache = EngineLeaseCache(budget: budget, workingSetBytes: Self.workingSetBytes) { try await Qwen3VLReranker.load(from: $0) }
    }

    func bytesNeeded(directory: URL) async -> Int64 { await cache.bytesNeeded(directory: directory) }
    func evict(directory: URL) async { await cache.evict(directory: directory) }

    /// Loads if needed and scores one pair, holding the engine for the length of the call.
    @concurrent nonisolated func score(
        query: String, document: Qwen3VLRerankDocument, directory: URL, holder: MemoryBudget.HolderKind
    ) async throws -> Double {
        try await ServeMLXMemory.shared.scoped {
            try await MLXErrorGuard.guardedRun {
                let lease = try await self.lease(for: directory, holder: holder)
                defer { lease.release() }
                try Task.checkCancellation()
                return try lease.value.score(query: query, document: document)
            }
        }
    }

    private func lease(
        for directory: URL, holder: MemoryBudget.HolderKind
    ) async throws -> EngineLeaseCache<Qwen3VLReranker>.Lease {
        try await cache.lease(for: directory, holder: holder)
    }
}

/// Claims Qwen3-VL-Reranker only; every other `.rerank` entry stays with `RerankSDK`.
nonisolated struct Qwen3VLRerankSDK: ModelSDK, StageBooksOwnWeights {
    let id = "qwen3-vl-rerank"

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .rerank && model.source == .mlx && model.family == Qwen3VLRerankCheckpoint.family ? .exact : .no
    }

    /// The same `"query\ncandidate"` text seam as `RerankSDK`.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        let directory = ModelStore.shared.directory(forModelID: model.id)
        return RerankScoringStage(id: model.id, name: model.displayName) { combined in
            let parts = combined.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else {
                throw StageError.engineFailure(stage: "Rerank", underlying: RerankEngineError.malformedScoringInput)
            }
            return String(try await Qwen3VLRerankEngineCache.shared.score(
                query: String(parts[0]), document: .text(String(parts[1])), directory: directory, holder: .flow))
        }
    }
}

/// Qwen3-VL-Reranker 2B: scores how well a text or an image answers a query.
enum Qwen3VLRerankModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "qwen3-vl-rerank",
        displayName: "Qwen3-VL Reranker",
        modalities: ["text", "image"],
        modelTypes: [.rerank],
        backingPackage: "ml-explore/mlx-swift-lm",
        packageLicense: "MIT",
        maintainers: ["Apple MLX"],
        notes: """
        Ranks texts and images by how well they answer a query. Uses the Qwen3-VL backbone shared with Qwen3-VL Embedding \
        and reads the yes and no logits after one pass per item. Claims the pinned mlx-community checkpoint only.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: Qwen3VLRerankSDK(), ui: Qwen3VLRerankUI(), descriptor: descriptor)
    }
}

struct Qwen3VLRerankUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { Qwen3VLRerankSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(Qwen3VLRerankRunView(modelDisplayName: model.displayName, license: model.license, modelID: model.id))
    }
}
