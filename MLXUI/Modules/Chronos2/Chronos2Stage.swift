import Foundation

/// The one plain refusal `Chronos2Stage.run` throws: a forecast is a table → table transform, and `MediaKind` has no
/// table case, so there is no `Media` input a Forecast stage can accept. See the `Chronos2Stage` note.
nonisolated enum Chronos2StageError: Error, LocalizedError, Equatable {
    case notATable

    var errorDescription: String? {
        switch self {
        case .notATable:
            return "A forecast runs from a table of values, not from text, audio or an image — open the Chronos-2 Run "
                + "screen (or use the Forecast row in AI Workflows) to pick a column and forecast it."
        }
    }
}

/// CH-7 — the Chronos-2 stage. It exists so the registry-driven Run sheet can hand the model's Run screen a stage
/// (`MLXUIApp.RunSheetHost` opens the sheet only when `sdk.makeStage(for:config:)` succeeds); the real run is
/// [`forecast(_:)`](forecast(_:)) below, which the Run screen and CH-9's `Forecast` flow row call directly.
///
/// `run(_ input: Media, …)` cannot be the real path: a forecast's input is a `{columns, rows}` table and the app's
/// `MediaKind` has only `.text` / `.audio` / `.image` / `.embedding` (the `Align` row precedent). So `run` throws a
/// single plain sentence explaining that a forecast runs from a table; nothing should ever route a `Media` through it.
nonisolated struct Chronos2Stage: PipelineStage {
    /// The installed folder (`config.json` + `model.safetensors`).
    let modelDirectory: URL
    let id: String
    let name: String

    /// Identity only — no `Media` carries a table (see the type note).
    var accepts: MediaKind { .text }
    var produces: MediaKind { .text }

    init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
        self.id = "forecast.\(modelDirectory.lastPathComponent)"
        self.name = "Chronos-2"
    }

    init(modelID: String) {
        self.init(modelDirectory: Chronos2Engine.installedModelDirectory(id: modelID))
    }

    /// CH-9's and the Run screen's entry point: forecast one validated request from this model's installed folder.
    /// The engine books the run's memory on the shared budget, loads the folder and reads the quantiles back.
    func forecast(_ request: ForecastRequest) async throws -> Chronos2Forecast {
        try await Chronos2Engine.forecast(request, modelDirectory: modelDirectory)
    }

    /// Convenience for callers that only know the catalog id (the same run as the instance method).
    static func forecast(_ request: ForecastRequest, modelID: String) async throws -> Chronos2Forecast {
        try await Chronos2Stage(modelID: modelID).forecast(request)
    }

    /// There is no table `MediaKind`; a forecast runs from a table through `forecast(_:)`. Refused as one sentence so a
    /// misrouted row or view shows what to do instead of a raw error dump.
    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        throw Chronos2StageError.notATable
    }
}
