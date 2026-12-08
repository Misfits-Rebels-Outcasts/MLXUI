//
//  GenerationSettingsStore.swift
//  MLXUI — parameter audit, PA-2 (`RSI/DelegatePABacklog.md`).
//
//  Per-model persistence of the Run UI's Generation controls, the resolution order
//  (stored -> the repo's `generation_config.json` -> model card -> built-in) and the text parsing the fields use.
//  Only the bench chat sheet and the image Q&A Run UI read this; rows, the Local Server and the
//  Chat page never do.
//

import Foundation
import MLXLMCommon

/// Which Run UI the settings are for; decides the built-in values the section labels.
nonisolated enum GenerationKind: Sendable {
    case chat, vlm

    /// What the engine samples with when nothing is set (the same constants PA-1 plumbed).
    var builtIn: GenerateParameters {
        switch self {
        case .chat: return ChatGenerationSettings.chatBase
        case .vlm: return GenerateParameters(maxTokens: VLMStage.defaultMaxTokens)
        }
    }
}

nonisolated struct GenerationSettingsStore: @unchecked Sendable {
    private let defaults: UserDefaults
    private let prefix: String

    /// `prefix` keeps one Run UI's keys from colliding with another's (`generation.tts.<id>` for the MLXAudio TTS UI).
    init(defaults: UserDefaults = .standard, prefix: String = "generation") {
        self.defaults = defaults
        self.prefix = prefix
    }

    static func key(for modelID: String, prefix: String = "generation") -> String { "\(prefix).\(modelID)" }

    func load(modelID: String) -> ChatGenerationSettings {
        guard let data = defaults.data(forKey: Self.key(for: modelID, prefix: prefix)),
              let settings = try? JSONDecoder().decode(ChatGenerationSettings.self, from: data)
        else { return .none }
        return settings
    }

    func save(_ settings: ChatGenerationSettings, modelID: String) {
        if settings == .none { reset(modelID: modelID); return }
        guard let data = try? JSONEncoder().encode(settings) else { return }
        defaults.set(data, forKey: Self.key(for: modelID, prefix: prefix))
    }

    func reset(modelID: String) { defaults.removeObject(forKey: Self.key(for: modelID, prefix: prefix)) }

    /// What a Run UI hands the engine: stored ?? the repo's default, per field. Built-ins stay nil so the engine's own
    /// base applies; with nothing stored and no file this is `.none`. `hfModelID` lets a checkpoint that ships no sampling
    /// defaults use the model card's (PA-Q9); nil keeps the old two-layer behaviour.
    func effective(modelID: String, directory: URL, hfModelID: String? = nil) -> ChatGenerationSettings {
        Self.resolve(stored: load(modelID: modelID), modelDefaults: ModelGenerationDefaults.load(directory: directory),
                     cardDefaults: hfModelID.flatMap { ModelGenerationDefaults.cardDefaults(forRepository: $0) })
    }

    /// The defaults layer under the stored values: the repo's `generation_config.json` when it says anything about
    /// sampling, otherwise the model card's. Decided per file, not per field: a repo that ships sampling values of its
    /// own never consults the card table (a file with only `eos_token_id` says nothing, so the card still applies).
    static func defaultsLayer(file: ModelGenerationDefaults, card: ModelGenerationDefaults?) -> (defaults: ModelGenerationDefaults, isCard: Bool) {
        if file.isEmpty, let card { return (card, true) }
        return (file, false)
    }

    static func resolve(stored: ChatGenerationSettings, modelDefaults: ModelGenerationDefaults,
                        cardDefaults: ModelGenerationDefaults? = nil) -> ChatGenerationSettings {
        let d = defaultsLayer(file: modelDefaults, card: cardDefaults).defaults
        func clamp(_ v: Float?, _ r: ClosedRange<Float>) -> Float? { v.map { min(max($0, r.lowerBound), r.upperBound) } }
        func clamp(_ v: Int?, _ r: ClosedRange<Int>) -> Int? { v.map { min(max($0, r.lowerBound), r.upperBound) } }
        // 1.0 (or less) means "off": never install a no-op logits processor.
        let penalty = clamp(stored.repetitionPenalty ?? d.repetitionPenalty, GenerationLimits.repetitionPenalty)
        return ChatGenerationSettings(
            temperature: clamp(stored.temperature ?? d.temperature, GenerationLimits.temperature),
            topP: clamp(stored.topP ?? d.topP, GenerationLimits.topP),
            topK: clamp(stored.topK ?? d.topK, GenerationLimits.topK),
            minP: clamp(stored.minP ?? d.minP, GenerationLimits.minP),
            repetitionPenalty: penalty.flatMap { $0 > 1 ? $0 : nil },
            // An explicit 0 stays 0 (the library treats it as off): it is what lets the user switch a card's 1.5 off.
            presencePenalty: clamp(stored.presencePenalty ?? d.presencePenalty, GenerationLimits.presencePenalty),
            seed: stored.seed,
            maxTokens: clamp(stored.maxTokens ?? d.maxTokens, GenerationLimits.maxTokens))
    }
}

/// Text <-> value for the section's fields. Blank or unreadable = nil (follows the model default).
nonisolated enum GenerationFieldParsing {
    static func float(_ text: String, _ range: ClosedRange<Float>) -> Float? {
        guard let v = Float(text.trimmingCharacters(in: .whitespaces)), v.isFinite else { return nil }
        return min(max(v, range.lowerBound), range.upperBound)
    }

    static func int(_ text: String, _ range: ClosedRange<Int>) -> Int? {
        guard let v = Double(text.trimmingCharacters(in: .whitespaces)), v.isFinite else { return nil }
        let clamped = min(max(v, Double(range.lowerBound)), Double(range.upperBound))
        return Int(clamped)
    }

    /// Digits only; blank, letters, signs and overflow are nil.
    static func seed(_ text: String) -> UInt64? {
        let t = text.trimmingCharacters(in: .whitespaces)
        guard !t.isEmpty, t.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
        return UInt64(t)
    }

    static func digitsOnly(_ text: String) -> String { text.filter { $0.isASCII && $0.isNumber } }

    static func text(_ v: Float?) -> String { v.map { String(format: "%g", $0) } ?? "" }
    static func text<T: BinaryInteger>(_ v: T?) -> String { v.map { String($0) } ?? "" }
}
