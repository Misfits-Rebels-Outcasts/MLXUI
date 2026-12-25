import Foundation
import SwiftUI

/// Silero VAD: finds the parts of a recording where someone is speaking.
enum SileroVADModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "silero-vad",
        displayName: "Silero VAD (where people speak)",
        modalities: ["audio", "text"],
        modelTypes: [.vad],
        backingPackage: "Misfits-Rebels-Outcasts/mlx-audio-swift",
        packageLicense: "MIT",
        maintainers: ["mlx-audio-swift contributors", "Silero Team"],
        notes: "Speech detection through mlx-audio-swift's SileroVAD on 16 kHz mono sound. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: SileroVADSDK(), ui: SileroVADUI(), descriptor: descriptor)
    }
}

nonisolated struct SileroVADSDK: ModelSDK {
    let id = "silero-vad"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .vad && model.source == .mlx && model.hfModelId == SileroVADCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        SileroVADStage(modelID: model.id)
    }
}

/// `audio → text`: a `SpeechActivity` as JSON.
nonisolated struct SileroVADStage: PipelineStage {
    typealias Detect = @Sendable ([Float], @Sendable @escaping (Double) -> Void) async throws -> SpeechActivity

    let id: String
    let name = SileroVADCheckpoint.display
    var accepts: MediaKind { .audio }
    var produces: MediaKind { .text }
    private let detect: Detect

    init(modelID: String, detect: Detect? = nil) {
        id = "silero-vad.\(modelID)"
        self.detect = detect ?? { samples, progress in
            try await SileroVADEngine.detect(
                samples, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .audio)
        guard case let .audio(buffer) = input else { throw StageError.kindMismatch(expected: .audio, got: input.kind) }
        let samples = try AudioResampler.resample(buffer, to: SpeechActivity.sampleRate).samples
        try SileroVADEngine.check(sampleCount: samples.count)
        let activity = try await MLXErrorGuard.guardedRun { try await detect(samples, progress) }
        return .text(String(decoding: try JSONEncoder().encode(activity), as: UTF8.self))
    }
}

struct SileroVADUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { SileroVADSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(SileroVADRunView(entry: model, stage: stage))
    }
}
