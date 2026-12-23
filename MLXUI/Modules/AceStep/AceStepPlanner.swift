import Foundation
import MLX

// MC6-5 / MC6-7: one planning run, upstream's `generate_with_stop_condition` for a single song: phase 1 writes the plan, phase 2 writes 5 audio codes per second.

nonisolated struct AceStepPlan: Sendable, Equatable {
    var metadata: AceStepPlanMetadata
    /// `Int(duration * 5)` codes, each 0 ..< 64,000.
    var codes: [Int]
}

/// Where a plan comes from. Production loads the installed planner for the one call and lets it go; a test injects a fixed plan.
nonisolated protocol AceStepPlanSource: Sendable {
    /// `onProgress` gets (codes written, codes wanted).
    func plan(for request: AceStepRequest, onProgress: @Sendable (Int, Int) -> Void) async throws -> AceStepPlan
}

/// The installed `acestep-5Hz-lm-0.6B/` folder. Everything it loads dies when `plan` returns, before the engine's own stages load (R4).
nonisolated struct AceStepInstalledPlanSource: AceStepPlanSource {
    let directory: URL
    /// Called once the planner is in memory.
    var didLoad: @Sendable () -> Void = {}

    func plan(for request: AceStepRequest, onProgress: @Sendable (Int, Int) -> Void) async throws -> AceStepPlan {
        let folder = AceStepPlannerAddOn.folder(in: directory)
        let planner = try AceStepPlanner(tokenizer: AceStepPlannerTokenizer(file: folder.appendingPathComponent("tokenizer.json")),
                                         model: AceStepPlannerModel(folder: folder))
        didLoad()
        return try planner.plan(caption: request.caption, lyrics: request.lyrics, duration: request.duration, seed: request.seed, onProgress: onProgress)
    }
}

/// Synchronous throughout: MLX arrays stay on the thread that built them.
nonisolated struct AceStepPlanner {
    let tokenizer: any AceStepPlannerTokenizing
    let model: AceStepPlannerModel
    var sampling = AceStepPlannerSampling()

    static let codesPerSecond = 5.0
    static func codeCount(duration: Double) -> Int { Int(duration * codesPerSecond) }
    /// Upstream's budget for the plan; a plan is normally 70 to 150 tokens.
    static let planTokenLimit = 3_500

    func plan(caption: String, lyrics: String, duration: Double, seed: UInt64, onProgress: (Int, Int) -> Void = { _, _ in }) throws -> AceStepPlan {
        let total = Self.codeCount(duration: duration)
        onProgress(0, total)
        let written = try writePlan(caption: caption, lyrics: lyrics, seconds: Int(duration), seed: seed)
        let metadata = AceStepPlanMetadata(parsing: tokenizer.decode(written))
        let codes = try writeCodes(prompt: AceStepPlannerPrompt.codes(caption: caption, lyrics: lyrics, cot: metadata.cotText), count: total, seed: seed) { onProgress($0, total) }
        return AceStepPlan(metadata: metadata, codes: codes)
    }

    /// Phase 1. Returns the tokens written, the end-of-turn token included.
    func writePlan(caption: String, lyrics: String, seconds: Int, seed: UInt64) throws -> [Int] {
        let vocabulary = try AceStepPlannerFieldVocabulary(tokenizer: tokenizer)
        var rules = AceStepPlannerConstraints(vocabulary: vocabulary, user: [.duration: String(seconds)])
        let random = MLXRandom.RandomState(seed: seed)
        var sequence = try model.start(tokenizer.encode(AceStepPlannerPrompt.plan(caption: caption, lyrics: lyrics)))
        let textMask = Self.mask(size: model.vocabularySize) { $0 != vocabulary.backtick && AceStepPlannerVocabulary.code(for: $0) == nil }
        var written: [Int] = []
        while written.count < Self.planTokenLimit {
            try Task.checkCancellation()
            let logits = sequence.logits.asType(.float32)
            let choice = try rules.next(top: { Int(try MLXErrorGuard.item(argMax(logits, axis: -1), as: UInt32.self)) },
                                        best: { ids in
                                            let scores = try MLXErrorGuard.read(take(logits.reshaped(-1), MLXArray(ids.map { Int32($0) }), axis: 0), as: Float.self)
                                            return ids[scores.indices.max { scores[$0] < scores[$1] } ?? 0]
                                        })
            let token: Int
            switch choice {
            case .any: token = try sampling.sample(logits, random: random)
            case .text: token = try sampling.sample(logits + textMask, random: random)
            case .only(let ids) where ids.count == 1:
                token = ids[0]
                if sampling.temperature > 0 { _ = random.next() }   // upstream samples here too: keep the random sequence in step
            case .only(let ids):
                let allowed = Set(ids)
                token = try sampling.sample(logits + Self.mask(size: model.vocabularySize, allowed.contains), random: random)
            }
            written.append(token)
            rules.advance(with: token)
            if token == AceStepPlannerVocabulary.endOfTurn || token == AceStepPlannerVocabulary.pad { break }
            model.advance(&sequence, with: token)
        }
        return written
    }

    /// Phase 2: exactly `count` codes. Upstream forces the end of the turn right after the last one, so nothing is sampled for it.
    func writeCodes(prompt: String, count: Int, seed: UInt64, onProgress: (Int) -> Void = { _ in }) throws -> [Int] {
        let random = MLXRandom.RandomState(seed: seed)
        var guided = try model.start(tokenizer.encode(prompt))
        var free = try model.start(tokenizer.encode(AceStepPlannerPrompt.unconditional))
        let codeMask = Self.mask(size: model.vocabularySize) { AceStepPlannerVocabulary.code(for: $0) != nil }
        var codes: [Int] = []
        codes.reserveCapacity(count)
        while codes.count < count {
            try Task.checkCancellation()
            // The guidance is computed in the model's own bf16, the mask lifts it to f32 (upstream's order).
            let scale = MLXArray(sampling.guidance).asType(guided.logits.dtype)
            let logits = (free.logits + scale * (guided.logits - free.logits)).asType(.float32) + codeMask
            let token = try sampling.sample(logits, random: random)
            guard let code = AceStepPlannerVocabulary.code(for: token) else { throw AceStepPlannerError.badCode(token) }
            codes.append(code)
            onProgress(codes.count)
            guard codes.count < count else { break }
            model.advance(&guided, with: token)
            model.advance(&free, with: token)
            if codes.count % 256 == 0 { Memory.clearCache() }
        }
        return codes
    }

    /// `[1, size]` f32: 0 where `allows`, -inf elsewhere.
    private static func mask(size: Int, _ allows: (Int) -> Bool) -> MLXArray {
        MLXArray((0 ..< size).map { allows($0) ? Float(0) : -.infinity }, [1, size])
    }
}
