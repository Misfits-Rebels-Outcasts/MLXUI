import Foundation
import CoreGraphics

/// `image → text` stage backed by `MLXVLM` (via `VLMEngine`). The prompt is fixed at
/// construction (carried in `StageConfig.prompt`, or supplied per-run by the run view),
/// so the stage still satisfies `PipelineStage.run(_ input:)`'s single-`Media` contract.
/// The generator is injectable so the stage's logic is unit-testable without a model —
/// the same seam `ASRStage`/`LLMStage` use.
nonisolated struct VLMStage: PipelineStage {
    let id: String
    let name: String
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }

    /// The question asked about every image this stage runs.
    let prompt: String
    private let generate: @Sendable (CGImage, String) async throws -> String

    /// Designated init with an injectable generator (tests pass a mock).
    init(
        id: String,
        name: String,
        prompt: String,
        generate: @escaping @Sendable (CGImage, String) async throws -> String
    ) {
        self.id = id
        self.name = name
        self.prompt = prompt
        self.generate = generate
    }

    func run(
        _ input: Media,
        progress: @Sendable @escaping (Double) -> Void
    ) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else {
            throw StageError.kindMismatch(expected: .image, got: input.kind)
        }
        progress(0.1)
        let text = try await generate(media.cgImage, prompt)
        progress(1.0)
        return .text(text)
    }
}

extension VLMStage {
    /// The reply limit a Run UI VLM stage uses when nothing says otherwise.
    static let defaultMaxTokens = 512

    /// Stage backed by the real MLX VLM engine, loading the installed model directory.
    /// `modelID` names the stage's own identity (the catalog card, e.g. for cache/UI
    /// purposes) — `hfModelID` is what actually resolves the on-disk directory (MoC-6,
    /// `RSI/DelegateMoCBacklog.md`). These differ exactly once: the `Qwen3.5-9B Vision`
    /// catalog card shares its `hfModelId` with the separate `Qwen3.5-9B` (`llm`) card, one
    /// download between them (`MoC-5`) — for every other model today `modelID`'s own
    /// repo-slug already equals `hfModelID`'s, so this resolves to the identical path it
    /// always has.
    init(modelID: String, hfModelID: String, prompt: String, maxTokens: Int = VLMStage.defaultMaxTokens,
         sampling: ChatGenerationSettings? = nil, modelDirectory: URL? = nil) {
        let dir = modelDirectory ?? VLMEngine.installedModelDirectory(hfModelID: hfModelID)
        let generationSettings = Self.effectiveSampling(hfModelID: hfModelID, sampling: sampling, maxTokens: maxTokens)
        self.init(id: "vlm.\(modelID)", name: "VLM (\(modelID))", prompt: prompt) { image, prompt in
            try await VLMEngine.generate(prompt: prompt, image: image, modelDir: dir, maxTokens: maxTokens,
                                       sampling: generationSettings)
        }
    }

    /// The sampling a stage hands `VLMEngine.generate`. Every model but Qwen3.5 0.8B Vision gets exactly what the caller
    /// passed (nil stays nil). Qwen3.5 0.8B Vision ships no `generation_config.json` and loops on text-heavy images
    /// at the library's defaults, so (PA-Q10, owner, 2026-12-08) flow rows, Home Chat and the Run UI all start from the
    /// model card's values, the caller's non-nil fields win, and the reply is capped at `defaultMaxTokens`.
    static func effectiveSampling(hfModelID: String, sampling: ChatGenerationSettings?, maxTokens: Int) -> ChatGenerationSettings? {
        guard hfModelID == Qwen35VisionCheckpoint.repository else { return sampling }
        var settings = sampling ?? .none
        if let card = ModelGenerationDefaults.cardDefaults(forRepository: hfModelID) {
            settings = settings.filling(from: card)
        }
        settings.maxTokens = min(settings.maxTokens ?? maxTokens, defaultMaxTokens)
        return settings
    }
}
