import Foundation
import SwiftUI

/// MOSS Transcribe: one pass writes the words, the speakers and the times.
enum MossTranscribeModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "moss-transcribe",
        displayName: "MOSS Transcribe (who said what)",
        modalities: ["audio", "text"],
        modelTypes: [.asr],
        backingPackage: "Misfits-Rebels-Outcasts/mlx-audio-swift",
        packageLicense: "MIT",
        maintainers: ["mlx-audio-swift contributors", "OpenMOSS"],
        notes: """
        Speech to text with speaker labels and times through mlx-audio-swift's MossTranscribeDiarizeModel. Claims the pinned \
        entry only.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: MossTranscribeSDK(), ui: MossTranscribeUI(), descriptor: descriptor)
    }
}

nonisolated struct MossTranscribeSDK: ModelSDK {
    let id = "moss-transcribe"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .transcript && model.source == .mlx && model.hfModelId == MossTranscribeCheckpoint.repository
            ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        MossTranscribeStage(modelID: model.id, writesLines: config.flowTask == "Transcribe")
    }
}

/// `audio → text`. There is no `Media` case for a transcript with speakers, so the text is `SpokenTranscript` as JSON
/// for the Run screen, or one line per turn (`rowText`) for a `Transcribe` row.
nonisolated struct MossTranscribeStage: PipelineStage {
    typealias Transcribe = @Sendable ([Float], @Sendable @escaping (Double) -> Void) async throws -> SpokenTranscript

    let id: String
    let name = MossTranscribeCheckpoint.display
    var accepts: MediaKind { .audio }
    var produces: MediaKind { .text }
    private let writesLines: Bool
    private let transcribe: Transcribe

    init(modelID: String, writesLines: Bool = false, transcribe: Transcribe? = nil) {
        self.writesLines = writesLines
        id = "moss-transcribe.\(modelID)"
        self.transcribe = transcribe ?? { samples, progress in
            try await MossTranscribeEngine.transcribe(
                samples, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .audio)
        guard case let .audio(buffer) = input else { throw StageError.kindMismatch(expected: .audio, got: input.kind) }
        let samples = try AudioResampler.resample(buffer, to: MossTranscribeEngine.sampleRate).samples
        _ = try MossTranscribeEngine.check(sampleCount: samples.count)
        let transcript = try await MLXErrorGuard.guardedRun { try await transcribe(samples, progress) }
        if writesLines { return .text(transcript.rowText) }
        return .text(String(decoding: try JSONEncoder().encode(transcript), as: UTF8.self))
    }
}

struct MossTranscribeUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { MossTranscribeSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(MossTranscribeRunView(entry: model, stage: stage))
    }
}
