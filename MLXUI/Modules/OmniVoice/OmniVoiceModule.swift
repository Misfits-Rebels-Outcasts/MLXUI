import SwiftUI

/// OmniVoice: speech in 646 languages, voice cloning and voice design. Run screen only: its weights are non-commercial, so it
/// has its own `.voiceclone` kind, which no workflow task, Model Tool or Local Server route reads.
enum OmniVoiceModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "omnivoice",
        displayName: "OmniVoice",
        modalities: ["text", "audio"],
        modelTypes: [.tts],
        backingPackage: "Misfits-Rebels-Outcasts/mlx-audio-swift",
        packageLicense: "MIT",
        maintainers: ["mlx-audio-swift contributors"],
        notes: """
        Text to speech with a default voice, a voice cloned from a short clip, or a described voice. Weights are CC BY-NC 4.0 \
        (non-commercial). Claims the pinned mlx-community/OmniVoice-bf16 entry only.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: OmniVoiceSDK(), ui: OmniVoiceUI(), descriptor: descriptor)
    }
}

nonisolated struct OmniVoiceSDK: ModelSDK {
    let id = "omnivoice"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .voiceclone && model.source == .mlx && model.hfModelId == OmniVoiceCheckpoint.repository
            ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        OmniVoiceStage(modelID: model.id, template: OmniVoiceRequest(text: "", seed: config.seed ?? 0))
    }
}

/// `text → audio`. The input is the text to speak; everything else comes from `template`.
nonisolated struct OmniVoiceStage: PipelineStage {
    typealias Synthesize = @Sendable (OmniVoiceRequest, @Sendable @escaping (Double) -> Void) async throws -> AudioBuffer

    let id: String
    let name = OmniVoiceCheckpoint.display
    var accepts: MediaKind { .text }
    var produces: MediaKind { .audio }
    private let template: OmniVoiceRequest
    private let synthesize: Synthesize

    init(modelID: String, template: OmniVoiceRequest, synthesize: Synthesize? = nil) {
        id = "omnivoice.\(modelID)"
        self.template = template
        self.synthesize = synthesize ?? { request, progress in
            try await OmniVoiceEngine.synthesize(
                request, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .text)
        guard case let .text(text) = input else { throw StageError.kindMismatch(expected: .text, got: input.kind) }
        var request = template
        request.text = text
        let ready = try request.validated()
        return .audio(try await MLXErrorGuard.guardedRun { try await synthesize(ready, progress) })
    }
}

struct OmniVoiceUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { OmniVoiceSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(OmniVoiceRunView(entry: model, handedStage: stage))
    }
}
