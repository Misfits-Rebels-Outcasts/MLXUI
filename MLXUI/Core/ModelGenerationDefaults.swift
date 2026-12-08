//
//  ModelGenerationDefaults.swift
//  MLXUI — parameter audit, PA-1 (`RSI/DelegatePABacklog.md`).
//
//  A pure reader that turns an installed model's `generation_config.json` into optional sampling
//  defaults, the one set of ranges the Run UI controls share (`GenerationLimits`), and the opt-in
//  settings a Run UI hands to `ModelRunner.send` / `VLMEngine.generate`.
//
//  Deliberately separate from the Local Server's `SamplingDefaults`: that type keeps the server's
//  own rules (R20). Flow rows, the server and the Chat page never read this file's types.
//

import Foundation
import MLXLMCommon

/// The valid range of each sampling control. One source for the reader's clamping and for PA-2's controls.
nonisolated enum GenerationLimits {
    static let temperature: ClosedRange<Float> = 0...2
    static let topP: ClosedRange<Float> = 0.01...1
    /// 0 = off.
    static let topK: ClosedRange<Int> = 0...200
    /// 0 = off.
    static let minP: ClosedRange<Float> = 0...1
    /// 1 = off.
    static let repetitionPenalty: ClosedRange<Float> = 1...2
    /// 0 = off. PA-5: the Qwen3.5 card's remedy for endless repetition (1.5).
    static let presencePenalty: ClosedRange<Float> = 0...2
    static let maxTokens: ClosedRange<Int> = 1...32768

    /// Below this a temperature means greedy (olmOCR ships `1e-06`).
    static let greedyThreshold: Float = 1e-3
}

/// Sampling defaults a model repo recommends in `generation_config.json`. Every field is nil when the
/// file does not say.
nonisolated struct ModelGenerationDefaults: Equatable, Sendable {
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var presencePenalty: Float?
    /// From `max_new_tokens` only. `max_length` is the context window in the files we saw, not a reply limit.
    var maxTokens: Int?

    init(temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil, minP: Float? = nil,
         repetitionPenalty: Float? = nil, presencePenalty: Float? = nil, maxTokens: Int? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.maxTokens = maxTokens
    }

    /// True when the file says nothing about sampling.
    var isEmpty: Bool { self == ModelGenerationDefaults() }

    /// PA-Q9 (owner, 2026-12-08): a pinned checkpoint that ships no `generation_config.json` uses the upstream model
    /// card's recommended sampling as its Run UI defaults, labelled "model card". One entry; never consulted when the
    /// repo's own file says anything about sampling (`GenerationSettingsStore.resolve`).
    static func cardDefaults(forRepository repository: String) -> ModelGenerationDefaults? {
        switch repository {
        case Qwen35VisionCheckpoint.repository:
            // https://huggingface.co/Qwen/Qwen3.5-0.8B — non-thinking, vision-language tasks.
            return ModelGenerationDefaults(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 1.5)
        default:
            return nil
        }
    }

    static let fileName = "generation_config.json"

    /// Absent, unreadable or invalid → all nil.
    static func load(directory: URL) -> ModelGenerationDefaults {
        let data = try? Data(contentsOf: directory.appendingPathComponent(fileName))
        return parse(data)
    }

    static func parse(_ data: Data?) -> ModelGenerationDefaults {
        guard let data,
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return ModelGenerationDefaults() }

        var result = ModelGenerationDefaults()
        if let t = number(object["temperature"]) {
            let clamped = clamp(t, GenerationLimits.temperature)
            result.temperature = clamped < GenerationLimits.greedyThreshold ? 0 : clamped
        }
        result.topP = number(object["top_p"]).map { clamp($0, GenerationLimits.topP) }
        result.topK = number(object["top_k"]).map { Int(clamp($0, Float(GenerationLimits.topK.lowerBound)...Float(GenerationLimits.topK.upperBound))) }
        result.minP = number(object["min_p"]).map { clamp($0, GenerationLimits.minP) }
        result.repetitionPenalty = number(object["repetition_penalty"]).map { clamp($0, GenerationLimits.repetitionPenalty) }
        result.presencePenalty = number(object["presence_penalty"]).map { clamp($0, GenerationLimits.presencePenalty) }
        result.maxTokens = number(object["max_new_tokens"]).map {
            Int(clamp($0, Float(GenerationLimits.maxTokens.lowerBound)...Float(GenerationLimits.maxTokens.upperBound)))
        }
        return result
    }

    /// A JSON number as a finite Float; booleans, strings, NaN and ±inf are nil.
    private static func number(_ value: Any?) -> Float? {
        guard let value = value as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID() else { return nil }
        let double = value.doubleValue
        guard double.isFinite else { return nil }
        // A Double beyond Float range would become infinite; saturate it instead.
        let limit = Double(Float.greatestFiniteMagnitude)
        return Float(max(-limit, min(limit, double)))
    }

    private static func clamp(_ value: Float, _ range: ClosedRange<Float>) -> Float {
        min(max(value, range.lowerBound), range.upperBound)
    }
}

/// Per-turn sampling a Run UI hands to the engine. All nil = today's behaviour exactly.
nonisolated struct ChatGenerationSettings: Equatable, Sendable, Codable {
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var presencePenalty: Float?
    var seed: UInt64?
    var maxTokens: Int?

    init(temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil, minP: Float? = nil,
         repetitionPenalty: Float? = nil, presencePenalty: Float? = nil, seed: UInt64? = nil, maxTokens: Int? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.seed = seed
        self.maxTokens = maxTokens
    }

    static let none = ChatGenerationSettings()

    /// The chat path's built-in parameters (`MLXChatRouter`'s long-standing default).
    static let chatBase = GenerateParameters(maxTokens: 2048, temperature: 0.7)

    /// `base` with only the non-nil fields replaced.
    func applied(to base: GenerateParameters) -> GenerateParameters {
        var p = base
        if let temperature { p.temperature = temperature }
        if let topP { p.topP = topP }
        if let topK { p.topK = topK }
        if let minP { p.minP = minP }
        if let repetitionPenalty { p.repetitionPenalty = repetitionPenalty }
        if let presencePenalty { p.presencePenalty = presencePenalty }
        if let seed { p.seed = seed }
        if let maxTokens { p.maxTokens = maxTokens }
        return p
    }

    /// `self` with every nil sampling field filled from `defaults` (seed untouched).
    func filling(from defaults: ModelGenerationDefaults) -> ChatGenerationSettings {
        var r = self
        r.temperature = temperature ?? defaults.temperature
        r.topP = topP ?? defaults.topP
        r.topK = topK ?? defaults.topK
        r.minP = minP ?? defaults.minP
        r.repetitionPenalty = repetitionPenalty ?? defaults.repetitionPenalty
        r.presencePenalty = presencePenalty ?? defaults.presencePenalty
        r.maxTokens = maxTokens ?? defaults.maxTokens
        return r
    }
}
