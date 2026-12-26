import Foundation
import SwiftUI

/// Cohere Transcribe 2 Nano: speech to text in 14 languages, with a time for every word on its Run screen.
enum CohereTranscribeModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "cohere-transcribe",
        displayName: "Cohere Transcribe 2 (ASR, MLX)",
        modalities: ["audio", "text"],
        modelTypes: [.asr],
        backingPackage: "Misfits-Rebels-Outcasts/mlx-audio-swift",
        packageLicense: "MIT",
        maintainers: ["mlx-audio-swift contributors", "Cohere"],
        notes: "Speech to text with word times through mlx-audio-swift's CohereTranscribe2Model. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: CohereTranscribeSDK(), ui: CohereTranscribeUI(), descriptor: descriptor)
    }
}

nonisolated struct CohereTranscribeSDK: ModelSDK {
    let id = "cohere-transcribe"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .asr && model.source == .mlx && model.hfModelId == CohereTranscribeCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    /// Plain text in the language the model hears. A row's `lang` is always filled in (English when the person wrote none), so it
    /// can't be told from a choice and isn't passed on.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        CohereTranscribeStage(modelID: model.id)
    }
}

/// `audio → text`. The text is the transcript, or `TimedTranscript` as JSON when `timesWords` is on, for the Run screen.
nonisolated struct CohereTranscribeStage: PipelineStage {
    typealias Transcribe = @Sendable ([Float], @Sendable @escaping (Double) -> Void) async throws -> TimedTranscript

    let id: String
    let name = CohereTranscribeCheckpoint.display
    var accepts: MediaKind { .audio }
    var produces: MediaKind { .text }
    private let timesWords: Bool
    private let transcribe: Transcribe

    init(modelID: String, language: String? = nil, timesWords: Bool = false, directory: URL? = nil, transcribe: Transcribe? = nil) {
        id = "cohere-transcribe.\(modelID)"
        self.timesWords = timesWords
        self.transcribe = transcribe ?? { samples, progress in
            try await CohereTranscribeEngine.transcribe(
                samples, modelDirectory: directory ?? ModelStore.shared.directory(forModelID: modelID),
                language: language, timesWords: timesWords, progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .audio)
        guard case let .audio(buffer) = input else { throw StageError.kindMismatch(expected: .audio, got: input.kind) }
        let samples = try AudioResampler.resample(buffer, to: CohereTranscribeEngine.sampleRate).samples
        let transcript = try await MLXErrorGuard.guardedRun { try await transcribe(samples, progress) }
        guard timesWords else { return .text(transcript.text) }
        return .text(String(decoding: try JSONEncoder().encode(transcript), as: UTF8.self))
    }
}

struct CohereTranscribeUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { CohereTranscribeSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(CohereTranscribeRunView(entry: model) { language in
            LeasingStage.perRun(stage, config: StageConfig(language: language)) { _ in
                CohereTranscribeStage(modelID: model.id, language: language, timesWords: true)
            }
        })
    }
}
