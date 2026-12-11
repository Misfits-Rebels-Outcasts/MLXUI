import Foundation

/// `ModelSDK` for Chronos-2 time-series forecasting.
///
/// Trap 11: claim **by family, never by architecture** — the checkpoint's `config.json` says `model_type: t5`, and a
/// T5 family claim would take every T5 model. So: `.forecast` kind + `source == .mlx` + family exactly `chronos-2`, at
/// `.exact`; everything else is `.no`. No other SDK claims the `forecast` kind, and this one claims nothing else.
///
/// `StageBooksOwnWeights` (decision 7): the engine books each run's memory on the shared budget itself, so
/// `EngineCache` books 0 for the stage (the "make room?" question asks for the files' charge, not the catalog figure).
nonisolated struct Chronos2SDK: ModelSDK, StageBooksOwnWeights {
    let id = "chronos-2"

    func claim(_ model: ModelEntry) -> ClaimScore {
        guard model.runnerKind == .forecast,
              model.source == .mlx,
              model.family.lowercased() == "chronos-2" else {
            return .no
        }
        return .exact
    }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        // Cheap: the stage holds the installed folder's path; the engine loads it per run.
        Chronos2Stage(modelID: model.id)
    }
}
