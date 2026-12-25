import SwiftUI

/// OmniVoice: speech in 646 languages, voice cloning and voice design. Its weights are non-commercial, so it has its own
/// `.voiceclone` kind: only its Run screen and the `Speak` row use it (owner, 2026-12-25), and both show the license limit.
/// Chat and the Local Server never do.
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
        let voice = try config.voice.map { OmniVoiceRequest.Voice.design(try OmniVoiceDesign.normalized($0)) }
        return OmniVoiceStage(modelID: model.id, template: OmniVoiceRequest(text: "", voice: voice ?? .standard, seed: config.seed ?? 0))
    }
}

/// The settings of a `Speak` row that names OmniVoice: `voice` (or one value without a key) describes the voice, `seed`
/// makes a run repeatable. Anything else is refused by name before the model loads.
nonisolated enum OmniVoiceRow {
    static func config(_ raw: String?, path: String) throws -> StageConfig {
        let settings = FlowSettings(raw)
        func refusal(_ key: String, _ detail: String) -> FlowError { .invalidSettings(row: path, setting: key, detail: detail) }
        if let other = settings.orderedKeys.first(where: { !["voice", "seed"].contains($0) }) {
            throw refusal(other, "OmniVoice takes only `voice` and `seed`.")
        }
        // Without quotes, a description with spaces is cut at the first one; the rest would be lost without a word.
        let loose = FlowSettings.rawTokens(raw).filter { $0.hasPrefix("\"") || !$0.contains("=") }.count
        guard loose + (settings.has("voice") ? 1 : 0) <= 1 else {
            throw refusal("voice", "put a description of more than one word in quotes, e.g. voice=\"female, low pitch\"")
        }
        var voice: String?
        if let described = settings.value(for: "voice") ?? settings.firstBare() {
            do { voice = try OmniVoiceDesign.normalized(described) } catch OmniVoiceError.unknownTrait(let word) {
                throw refusal("voice", "OmniVoice doesn't know \"\(word)\"; it takes words such as "
                    + OmniVoiceDesign.groups.flatMap { $0.traits.prefix(2) }.joined(separator: ", "))
            } catch { throw refusal("voice", error.localizedDescription) }
        }
        var seed: UInt64?
        if let given = settings.value(for: "seed")?.trimmingCharacters(in: .whitespacesAndNewlines), given.lowercased() != "auto" {
            guard let value = UInt32(given) else { throw refusal("seed", "must be a whole number from 0 to 4294967295, e.g. seed=7") }
            seed = UInt64(value)
        }
        return StageConfig(voice: voice, seed: seed, flowTask: "Speak")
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
