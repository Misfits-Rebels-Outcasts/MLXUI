import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// MC6-4 … MC6-6 on the real planner and the real detokenizer, against upstream's own run (`oracle/<prompt>/stage_p.*`, `stage_ap.*`; MLX, 10 s songs). Owner-run, skipped by default;
/// opt in with `MLXUI_TEST_ACESTEP=1`. The folder is the ACE-Step install layout with `acestep-5Hz-lm-0.6B/` inside. One suite at a time: each test holds a model.
enum AceStepPlannerReal {
    nonisolated static let oracle = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("RSI/notes/modelcandidates/mc5/oracle")
    nonisolated static var canRun: Bool {
        guard AceStepRealLoad.canRun, let dir = AceStepRealLoad.directory else { return false }
        return AceStepPlannerAddOn.isInstalled(in: dir) && FileManager.default.fileExists(atPath: oracle.appendingPathComponent("english_vocal/stage_p.json").path)
    }

    struct Phase: Decodable { let prompt: String, ids: [Int], tokens: [Int], uncond_ids: [Int]? }
    struct Run: Decodable { let cot: Phase, codes: Phase, metadata: [String: AceStepPlannerFixture.Value?], cot_text: String, audio_codes: [Int] }
    struct Meta: Decodable { let caption: String, lyrics: String, seed: UInt64, duration: Int }
    struct Stage: Decodable { let greedy: Run, seeded: Run, meta: Meta }

    static func stage(_ prompt: String) throws -> Stage {
        try JSONDecoder().decode(Stage.self, from: Data(contentsOf: oracle.appendingPathComponent("\(prompt)/stage_p.json")))
    }
    static func tensors(_ path: String, _ names: [String]) throws -> [String: MLXArray] { try SafetensorsIndex(url: oracle.appendingPathComponent(path)).read(names) }

    static func planner() throws -> AceStepPlanner {
        let folder = AceStepPlannerAddOn.folder(in: try #require(AceStepRealLoad.directory))
        return AceStepPlanner(tokenizer: try AceStepPlannerTokenizer(file: folder.appendingPathComponent("tokenizer.json")), model: try AceStepPlannerModel(folder: folder))
    }
    static func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
        let x = a.asType(.float32).reshaped(-1), y = b.asType(.float32).reshaped(-1)
        return ((x * y).sum() / (sqrt((x * x).sum()) * sqrt((y * y).sum()))).item(Float.self)
    }
    static func agreeing(_ a: [Int], _ b: [Int]) -> Int { zip(a, b).prefix { $0 == $1 }.count }
}

@Suite(.serialized, .enabled(if: AceStepPlannerReal.canRun, "needs MLXUI_TEST_ACESTEP=1, the ACE-Step folder with the planner, and the oracle"))
struct AceStepPlannerRealTests {

    @Test func theRealTokenizerGivesUpstreamsIds() throws {
        let f = try AceStepPlannerFixture.load()
        let folder = AceStepPlannerAddOn.folder(in: try #require(AceStepRealLoad.directory))
        let clock = ContinuousClock().now
        let tokenizer = try AceStepPlannerTokenizer(file: folder.appendingPathComponent("tokenizer.json"))
        print("ACESTEP-PLANNER tokenizerLoad=\(ContinuousClock().now - clock)")
        let wrong = f.encode.filter { tokenizer.encode($0.key) != $0.value }.map(\.key)
        #expect(wrong.isEmpty, "\(wrong.count) of \(f.encode.count): \(wrong.prefix(5))")
        let wrongText = f.decode.filter { tokenizer.decode([Int($0.key) ?? -1]) != $0.value }.map(\.key)
        #expect(wrongText.isEmpty, "\(wrongText.prefix(5))")
        for prompt in ["english_vocal", "chinese_vocal"] {
            let s = try AceStepPlannerReal.stage(prompt)
            for run in [s.greedy, s.seeded] {
                #expect(tokenizer.encode(run.cot.prompt) == run.cot.ids && tokenizer.encode(run.codes.prompt) == run.codes.ids)
                #expect(tokenizer.encode(AceStepPlannerPrompt.unconditional) == run.codes.uncond_ids)
            }
        }
    }

    /// R6: logits at the fixed prefixes, then a whole greedy run and a whole seeded one, for both reference songs with one load.
    @Test func thePlannerMatchesUpstream() throws {
        var planner = try AceStepPlannerReal.planner()
        for prompt in ["english_vocal", "chinese_vocal"] {
            let s = try AceStepPlannerReal.stage(prompt)
            for name in ["cot", "codes_cond", "codes_uncond"] {
                let t = try AceStepPlannerReal.tensors("\(prompt)/stage_p.safetensors", ["prefix.\(name).ids", "prefix.\(name).logits"])
                let ids = try #require(t["prefix.\(name).ids"]).asArray(Int32.self).map(Int.init)
                let cos = AceStepPlannerReal.cosine(try planner.model.start(ids).logits, try #require(t["prefix.\(name).logits"]))
                print("ACESTEP-PLANNER \(prompt) prefix=\(name) cos=\(cos)")
                #expect(cos >= 0.999)
            }
            for (name, run, temperature) in [("greedy", s.greedy, Float(0)), ("seeded", s.seeded, Float(0.85))] {
                planner.sampling.temperature = temperature
                let plan = try planner.writePlan(caption: s.meta.caption, lyrics: s.meta.lyrics, seconds: s.meta.duration, seed: s.meta.seed)
                let metadata = AceStepPlanMetadata(parsing: planner.tokenizer.decode(plan))
                let codes = try planner.writeCodes(prompt: run.codes.prompt, count: s.meta.duration * 5, seed: s.meta.seed)
                let p = AceStepPlannerReal.agreeing(plan, run.cot.tokens), c = AceStepPlannerReal.agreeing(codes, run.audio_codes)
                print("ACESTEP-PLANNER \(prompt) \(name) plan=\(p)/\(run.cot.tokens.count) codes=\(c)/\(run.audio_codes.count) caption=\(metadata.caption ?? "-")")
                #expect(codes.count == 50 && codes.allSatisfy { (0 ..< 64_000).contains($0) })
                #expect(metadata.duration == "10" && metadata.bpm.flatMap(Int.init) != nil && metadata.keyscale != nil && metadata.timesignature != nil)
                if name == "greedy" {
                    #expect(p == run.cot.tokens.count, "the greedy plan is token-identical")
                    // The guided code logits sit near 60, where bf16 steps are 0.25, and the best codes tie (Mandarin's first two are both exactly 60.0 in upstream's own logits), so a
                    // free-running comparison of codes says nothing. Instead every step continues upstream's own codes, and its pick must be at or within rounding of our top.
                    let gaps = try Self.gaps(planner, run)
                    let exact = gaps.filter { $0 == 0 }.count, worst = gaps.max() ?? .infinity, mean = gaps.reduce(0, +) / Float(gaps.count)
                    print("ACESTEP-PLANNER \(prompt) teacher-forced codes: at top \(exact)/\(gaps.count), mean gap \(mean), worst \(worst)")
                    #expect(gaps.count == 50 && worst <= 1.5 && mean <= 0.25, "worst \(worst), mean \(mean)")
                }
            }
        }
    }

    /// How far below our best code upstream's greedy pick is, at each step of its own sequence (guided logits).
    private static func gaps(_ planner: AceStepPlanner, _ run: AceStepPlannerReal.Run) throws -> [Float] {
        var guided = try planner.model.start(run.codes.ids), free = try planner.model.start(try #require(run.codes.uncond_ids))
        let first = AceStepPlannerVocabulary.firstAudioCode
        return try run.audio_codes.map { code in
            let logits = (free.logits + MLXArray(Float(2)).asType(guided.logits.dtype) * (guided.logits - free.logits)).asType(.float32)
            let codes = logits.reshaped(-1)[first ..< first + AceStepPlannerVocabulary.codebookSize]
            let gap = try MLXErrorGuard.item(codes.max() - codes[code ..< code + 1].sum(), as: Float.self)
            planner.model.advance(&guided, with: first + code)
            planner.model.advance(&free, with: first + code)
            return gap
        }
    }

    /// R5: the same seed gives the same plan and codes; another seed does not.
    @Test func aSeedRepeats() throws {
        let planner = try AceStepPlannerReal.planner(), m = try AceStepPlannerReal.stage("english_vocal").meta
        let a = try planner.plan(caption: m.caption, lyrics: m.lyrics, duration: 10, seed: 5)
        #expect(try planner.plan(caption: m.caption, lyrics: m.lyrics, duration: 10, seed: 5) == a)
        #expect(try planner.plan(caption: m.caption, lyrics: m.lyrics, duration: 10, seed: 6) != a)
    }

    /// MC6-6 on the real weights: codes -> latents -> what the DiT is given.
    @Test func theHandOffMatchesUpstream() async throws {
        let dir = try #require(AceStepRealLoad.directory)
        let names = ["hints.indices", "hints.quantized", "hints.detokenized", "hints.precomputed", "handoff.context_latents", "handoff.encoder_hidden_states", "tokens.text_ids", "tokens.lyric_ids"]
        let t = try AceStepPlannerReal.tensors("english_vocal/stage_ap.safetensors", names)
        func ref(_ n: String) throws -> MLXArray { try #require(t[n]) }
        let config = try Data(contentsOf: dir.appendingPathComponent(AceStepEngine.turboConfig)), silence = try AceStepSilenceLatent.load()
        let codes = try ref("hints.indices").reshaped(-1).asArray(Int32.self).map(Int.init)
        let hints: MLXArray
        do {
            let detokenizer = try AceStepDetokenizer(configJSON: config, weights: AceStepWeights.loadDetokenizer(directory: dir))
            let q = AceStepPlannerReal.cosine(try detokenizer.quantized(codes), try ref("hints.quantized"))
            let latents = try detokenizer.latents(codes)
            let d = AceStepPlannerReal.cosine(latents, try ref("hints.detokenized"))
            print("ACESTEP-PLANNER quantized cos=\(q) latents cos=\(d) maxAbs=\(try AceStepDetokenizerTests.maxDiff(latents, ref("hints.detokenized")))")
            #expect(q >= 0.9995 && d >= 0.9995)
            hints = AceStepDetokenizer.fit(latents, frames: 250, silence: silence)
            eval(hints)
        }
        // The text side with the plan upstream used here.
        let s = try AceStepPlannerReal.stage("english_vocal")
        let run = codes == s.greedy.audio_codes ? s.greedy : s.seeded
        #expect(codes == run.audio_codes)
        let request = AceStepRequest(caption: s.meta.caption, lyrics: s.meta.lyrics, language: "en", duration: 10, planMetadata: AceStepPlanMetadata(run.metadata))
        let text = try await AceStepInstalledTextSource(directory: dir).inputs(for: request)
        #expect(text.textIds == (try ref("tokens.text_ids")).asArray(Int32.self).map(Int.init))
        #expect(text.lyricIds == (try ref("tokens.lyric_ids")).asArray(Int32.self).map(Int.init))
        Memory.clearCache()
        let encoder = try AceStepConditionEncoder(config: AceStepConditionConfig(json: config), weights: AceStepWeights.loadConditionEncoder(directory: dir), silenceLatent: silence)
        let hidden = AceStepPlannerReal.cosine(try encoder.encode(text).hidden, try ref("handoff.encoder_hidden_states"))
        let context = AceStepPlannerReal.cosine(try encoder.contextLatents(frames: 250, hints: hints), try ref("handoff.context_latents"))
        print("ACESTEP-PLANNER hidden cos=\(hidden) context cos=\(context)")
        #expect(hidden >= 0.999 && context >= 0.9995)
    }
}
