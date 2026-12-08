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
    /// From `max_new_tokens` only. `max_length` is the context window in the files we saw, not a reply limit.
    var maxTokens: Int?

    init(temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil, minP: Float? = nil,
         repetitionPenalty: Float? = nil, maxTokens: Int? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.maxTokens = maxTokens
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
    var seed: UInt64?
    var maxTokens: Int?

    init(temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil, minP: Float? = nil,
         repetitionPenalty: Float? = nil, seed: UInt64? = nil, maxTokens: Int? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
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
        if let seed { p.seed = seed }
        if let maxTokens { p.maxTokens = maxTokens }
        return p
    }
}
