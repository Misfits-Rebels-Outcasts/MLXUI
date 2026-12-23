import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// MC6-4: the planner language model (Qwen3, 0.6B, bf16) through `MLXLLM`, loaded from the installed files, and upstream's sampler
// (mlx_lm `make_sampler`: temperature, top-p) with the run's own random state.

nonisolated final class AceStepPlannerModel {
    private let model: Qwen3Model
    let vocabularySize: Int

    /// `folder` is `<ACE-Step folder>/acestep-5Hz-lm-0.6B`. Local files only.
    init(folder: URL) throws {
        let configURL = folder.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw AceStepWeightsError.missingFile("\(AceStepPlannerAddOn.folderName)/config.json")
        }
        let model = Qwen3Model(try JSONDecoder().decode(Qwen3Configuration.self, from: Data(contentsOf: configURL)))
        do {   // the raw dictionary is gone before anything runs
            let index = try SafetensorsIndex(url: folder.appendingPathComponent("model.safetensors"))
            let raw = try index.read(index.names)
            // Upstream handles both spellings: the 0.6B file has the `model.` prefix, some of the family's files do not.
            let named = Dictionary(uniqueKeysWithValues: raw.map { ($0.key.hasPrefix("model.") || $0.key.hasPrefix("lm_head.") ? $0.key : "model." + $0.key, $0.value) })
            try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: named)), verify: [.all])
        }
        eval(model)
        self.model = model
        vocabularySize = model.vocabularySize
    }

    static let prefillStep = 2048

    /// A sequence being continued: its cache and the logits `[1, vocabulary]` for the next token.
    struct Sequence {
        fileprivate let cache: [KVCache]
        fileprivate(set) var logits: MLXArray
    }

    /// Runs the prompt in chunks. Only the last token's logits are ever computed: over a 217,204-token vocabulary a whole prompt's would take gigabytes.
    func start(_ tokens: [Int]) throws -> Sequence {
        guard !tokens.isEmpty else { throw AceStepEngineError.emptyTokens("planner prompt") }
        let cache = try model.newCache(parameters: nil)
        var at = 0
        while tokens.count - at > 1 {
            try Task.checkCancellation()
            let end = min(at + Self.prefillStep, tokens.count - 1)
            _ = model(Self.row(tokens[at ..< end]), cache: cache)   // lazy; only the cache is evaluated
            try withError { eval(cache.flatMap { $0.innerState() }) }
            at = end
        }
        Memory.clearCache()
        return Sequence(cache: cache, logits: last(tokens[at...], cache))
    }

    func advance(_ sequence: inout Sequence, with token: Int) {
        sequence.logits = last([token], sequence.cache)
    }

    private static func row(_ tokens: ArraySlice<Int>) -> MLXArray { MLXArray(tokens.map { Int32($0) }, [1, tokens.count]) }

    private func last(_ tokens: ArraySlice<Int>, _ cache: [KVCache]) -> MLXArray {
        model(Self.row(tokens), cache: cache).reshaped(1, vocabularySize)
    }
}

/// `temperature` 0 = greedy (the parity tests).
nonisolated struct AceStepPlannerSampling: Sendable, Equatable {
    var temperature: Float = 0.85
    var topP: Float = 0.9
    /// Classifier-free guidance of the codes phase; the plan itself is written without guidance.
    var guidance: Float = 2.0

    /// One token from `[1, vocabulary]` f32 logits (masked ones are -inf). Each call takes one key from `random`, as upstream's does.
    func sample(_ logits: MLXArray, random: MLXRandom.RandomState) throws -> Int {
        let logprobs = logits - logSumExp(logits, axis: -1, keepDims: true)
        guard temperature > 0 else { return Int(try MLXErrorGuard.item(argMax(logprobs, axis: -1), as: UInt32.self)) }
        let kept = topP > 0 && topP < 1 ? Self.nucleus(logprobs, topP: topP) : logprobs
        return Int(try MLXErrorGuard.item(Self.draw(kept * (1 / temperature), key: random.next()), as: UInt32.self))
    }

    /// The Gumbel-max draw `mx.random.categorical` made in upstream's MLX (0.30). Newer MLX walks a cumulative sum instead: other numbers for the same seed, and
    /// rounding at the far end of 217,204 entries could land on a masked token. An argmax never picks -inf.
    static func draw(_ logits: MLXArray, key: MLXArray) -> MLXArray { argMax(logits + MLXRandom.gumbel(logits.shape, key: key), axis: -1) }

    /// mlx_lm `apply_top_p`: sorted ascending, a token stays when the cumulative probability up to and including it exceeds `1 - topP`.
    static func nucleus(_ logprobs: MLXArray, topP: Float) -> MLXArray {
        let order = argSort(logprobs, axis: -1)
        let cumulative = cumsum(takeAlong(exp(logprobs), order, axis: -1), axis: -1)
        let back = takeAlong(cumulative, argSort(order, axis: -1), axis: -1)
        return MLX.where(back .> MLXArray(Float(1 - Double(topP))), logprobs, MLXArray(-Float.infinity))
    }
}
