import Foundation
import SwiftUI

/// The loaded engine per model directory, on the shared `MemoryBudget` (the `InjectionGuardEngineCache` shape).
actor DeciderFlashEngineCache {
    static let shared = DeciderFlashEngineCache()
    private let cache: EngineLeaseCache<DeciderFlashEngine>

    /// The highest peak on the real checkpoint was 6.21 GB for the whole process (`DeciderFlashSmokeTests`, 2026-12-23: a text
    /// near 8,192 tokens). The decision factor books 2.87 GB of it (2.39 GB of files x 1.20); this is the rest, rounded up.
    static let workingSetBytes: Int64 = 3_400_000_000

    init(budget: MemoryBudget = .shared) {
        cache = EngineLeaseCache(budget: budget, workingSetBytes: Self.workingSetBytes) { try await DeciderFlashEngine.load(from: $0) }
    }

    func bytesNeeded(directory: URL) async -> Int64 { await cache.bytesNeeded(directory: directory) }
    func evict(directory: URL) async { await cache.evict(directory: directory) }

    /// Loads if needed and answers one question, holding the engine for the length of the call.
    @concurrent nonisolated func answer(
        state: String, question: DeciderFlashQuestion, directory: URL, holder: MemoryBudget.HolderKind
    ) async throws -> LayaAnswer {
        try await ServeMLXMemory.shared.scoped {
            try await MLXErrorGuard.guardedRun {
                let lease = try await self.lease(for: directory, holder: holder)
                defer { lease.release() }
                try Task.checkCancellation()
                return try lease.value.answer(state: state, question: question)
            }
        }
    }

    private func lease(
        for directory: URL, holder: MemoryBudget.HolderKind
    ) async throws -> EngineLeaseCache<DeciderFlashEngine>.Lease {
        try await cache.lease(for: directory, holder: holder)
    }
}

/// Claims Decider Flash only; the other deciders are told apart by family too.
nonisolated struct DeciderFlashSDK: ModelSDK, StageBooksOwnWeights {
    let id = "decider-flash"

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .decision && model.source == .mlx && model.family == DeciderFlashCheckpoint.family ? .exact : .no
    }

    /// The JSON request and answer Clef Flash's stage uses.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        let directory = ModelStore.shared.directory(forModelID: model.id)
        return ClefStage(id: model.id, name: model.displayName) { json in
            let request = try ClefStageRequest(requestJSON: json)
            return try ClefSDK.encode(try await DeciderFlashEngineCache.shared.answer(
                state: ClefAnswer.text(request.state),
                question: DeciderFlashQuestion(
                    type: request.type, instructions: request.instructions, criteria: request.criteria),
                directory: directory, holder: .flow))
        }
    }
}

/// Decider Flash 1.3: answers a choice, score or yes/no question about a text.
enum DeciderFlashModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "decider-flash",
        displayName: "Decider Flash (Decision)",
        modalities: ["text"],
        modelTypes: [.decision],
        backingPackage: "ml-explore/mlx-swift-lm",
        packageLicense: "MIT",
        maintainers: ["Apple MLX", "Perplexity"],
        notes: """
        A 4-bit Qwen3.5-4B backbone with two-way attention and Perplexity's answer head: one pass per question, with a \
        probability per option. Text only; images and Locate are not in this build. Ported from the Apache-2.0 \
        `pplx_decider` source.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: DeciderFlashSDK(), ui: DeciderFlashUI(), descriptor: descriptor)
    }
}

/// Clef Flash's Run screen with this model behind it.
struct DeciderFlashUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { DeciderFlashSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(ClefRunView(
            modelDisplayName: model.displayName, license: model.license, modelID: model.id, backend: Self.backend))
    }

    nonisolated static let backend = ClefRunBackend(
        prompt: "What should Decider Flash decide?",
        loading: "Loading Decider Flash (about 2.4 GB)…",
        bytesNeeded: { await DeciderFlashEngineCache.shared.bytesNeeded(directory: $0) },
        answer: { directory, state, type, instructions, criteria in
            try await DeciderFlashEngineCache.shared.answer(
                state: state, question: DeciderFlashQuestion(type: type, instructions: instructions, criteria: criteria),
                directory: directory, holder: .runWindow)
        })
}
