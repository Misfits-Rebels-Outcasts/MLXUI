import Foundation

/// `ModelSDK` for NuExtract3. Claims `.extract` + `.mlx` + the `nuextract` family only: the checkpoint has the same
/// architecture string as the Qwen3.5 vision models, so it is never claimed by architecture.
///
/// `StageBooksOwnWeights`: the engine leases its container from `ModelContainerPool.vlm`, so the `EngineCache` must not book
/// the weights a second time.
nonisolated struct NuExtractSDK: ModelSDK, StageBooksOwnWeights {
    let id = "nuextract"

    func claim(_ model: ModelEntry) -> ClaimScore {
        guard model.runnerKind == .extract, model.source == .mlx,
              model.family.lowercased() == NuExtractCheckpoint.family else { return .no }
        return .exact
    }

    /// A stage built without a template (the Run sheet's first one) refuses with a sentence; it never guesses the fields.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        NuExtractStage(modelDirectory: NuExtractEngine.modelDirectory(for: model.id), id: model.id, name: model.displayName,
                       template: config.extractionTemplate, instructions: config.extractionInstructions)
    }
}
