import Foundation
import Testing
@testable import MLXUIKit

/// The recorded reference for the planner's text side (`Fixtures/MC6/mc6_planner.json`, made by upstream's own code).
nonisolated struct AceStepPlannerFixture: Decodable, Sendable {
    struct Step: Decodable, Sendable {
        let state: String, wanted: Int, chosen: Int, allowedCount: Int, allowed: [Int]?
        init(from decoder: Decoder) throws {
            var c = try decoder.unkeyedContainer()
            state = try c.decode(String.self); wanted = try c.decode(Int.self); chosen = try c.decode(Int.self)
            allowedCount = try c.decode(Int.self); allowed = try c.decodeIfPresent([Int].self)
        }
    }
    /// A metadata value as upstream types it: a number or a string.
    enum Value: Decodable, Sendable, Equatable {
        case int(Int), string(String)
        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let i = try? c.decode(Int.self) { self = .int(i) } else { self = .string(try c.decode(String.self)) }
        }
        var text: String { switch self { case .int(let i): return String(i); case .string(let s): return s } }
    }
    struct Run: Decodable, Sendable {
        let name: String, user: [String: Value?]?, skip_caption: Bool, skip_language: Bool, steps: [Step], final_state: String
        let text: String, metadata: [String: Value?], cot_text: String
    }
    struct YAMLCase: Decodable, Sendable { let metadata: [String: Value?], cot_text: String }
    struct Parse: Decodable, Sendable { let text: String, metadata: [String: Value?] }
    struct Prompt: Decodable, Sendable { let caption: String, lyrics: String, cot_text: String, cot: String, codes: String, uncond: String }

    let vocab_size: Int, eos: Int
    let encode: [String: [Int]], decode: [String: String]
    let runs: [Run], codes_10s: [[Int]], codes_12_9s_count: Int
    let yaml: [YAMLCase], parses: [Parse], prompts: [Prompt]

    static func load() throws -> AceStepPlannerFixture {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: root.appendingPathComponent("Fixtures/MC6/mc6_planner.json")))
    }

    /// Replays the recorded tokenizer calls. Anything not recorded is noted, so a port that asks a different question fails.
    final class Table: AceStepPlannerTokenizing, @unchecked Sendable {
        private let ids: [String: [Int]], texts: [String: String]
        private let lock = NSLock()
        private var unknown: Set<String> = []
        init(_ f: AceStepPlannerFixture) { ids = f.encode; texts = f.decode }
        var missing: [String] { lock.withLock { unknown.sorted() } }
        func encode(_ text: String) -> [Int] {
            if let hit = ids[text] { return hit }
            lock.withLock { _ = unknown.insert("encode \(text.debugDescription)") }
            return []
        }
        func decode(_ tokens: [Int]) -> String {
            tokens.map { t in
                if let hit = texts[String(t)] ?? AceStepPlannerVocabulary.codeText(t) { return hit }
                lock.withLock { _ = unknown.insert("decode \(t)") }
                return ""
            }.joined()
        }
    }
}

extension AceStepPlanMetadata {
    /// From upstream's typed dictionary, for comparison.
    init(_ reference: [String: AceStepPlannerFixture.Value?]) {
        self.init()
        func text(_ key: String) -> String? { (reference[key] ?? nil)?.text }
        bpm = text("bpm"); caption = text("caption"); duration = text("duration")
        keyscale = text("keyscale"); language = text("language"); timesignature = text("timesignature")
    }
}

/// MC6-4 / MC6-5: prompts, plan parsing, the YAML the plan is written back in, and the rules for the next token, all against upstream's recorded behaviour. No model.
struct AceStepPlannerRulesTests {

    // MARK: Prompts and plan text

    @Test func promptsMatchUpstream() throws {
        let f = try AceStepPlannerFixture.load()
        #expect(f.prompts.count == 3)
        for p in f.prompts {
            #expect(AceStepPlannerPrompt.plan(caption: p.caption, lyrics: p.lyrics) == p.cot)
            #expect(AceStepPlannerPrompt.codes(caption: p.caption, lyrics: p.lyrics, cot: p.cot_text) == p.codes)
            #expect(AceStepPlannerPrompt.unconditional == p.uncond)
        }
    }

    @Test func plannerOutputIsReadAsUpstreamReadsIt() throws {
        let f = try AceStepPlannerFixture.load()
        #expect(f.parses.count == 6)
        for (i, p) in f.parses.enumerated() { #expect(AceStepPlanMetadata(parsing: p.text) == AceStepPlanMetadata(p.metadata), "case \(i)") }
        for run in f.runs { #expect(AceStepPlanMetadata(parsing: run.text) == AceStepPlanMetadata(run.metadata), "\(run.name)") }
    }

    @Test func thePlanIsWrittenBackByteForByte() throws {
        let f = try AceStepPlannerFixture.load()
        #expect(f.yaml.count == 113)
        for (i, c) in f.yaml.enumerated() { #expect(AceStepPlanMetadata(c.metadata).cotText == c.cot_text, "case \(i)") }
        for run in f.runs { #expect(AceStepPlanMetadata(run.metadata).cotText == run.cot_text, "\(run.name)") }
    }

    @Test func windowsLineEndingsInAPlanStillSplit() {
        let plan = AceStepPlanMetadata(parsing: "<think>\nbpm: 90\r\ncaption: a\r\n  b\r\nkeyscale: C major\r\n")
        #expect(plan.bpm == "90" && plan.caption == "a b" && plan.keyscale == "C major")
    }

    // MARK: The rules, step by step

    /// Upstream's state name for ours.
    private static func name(_ s: AceStepPlannerConstraints.State) -> String {
        let short: [AceStepPlannerConstraints.Field: String] = [.bpm: "BPM", .caption: "CAPTION", .duration: "DURATION", .keyscale: "KEYSCALE", .language: "LANGUAGE", .timesignature: "TIMESIG"]
        switch s {
        case .thinkTag: return "THINK_TAG"
        case .newlineAfterThink: return "NEWLINE_AFTER_THINK"
        case .name(let f): return "\(short[f] ?? "")_NAME"
        case .value(let f): return "\(short[f] ?? "")_VALUE"
        case .thinkEndTag: return "THINK_END_TAG"
        case .completed: return "COMPLETED"
        }
    }

    @Test func everyRecordedRunAllowsTheSameTokensAtEveryStep() throws {
        let f = try AceStepPlannerFixture.load()
        let table = AceStepPlannerFixture.Table(f)
        let vocabulary = try AceStepPlannerFieldVocabulary(tokenizer: table)
        #expect(f.runs.count == 12)
        let names = Set(f.runs.flatMap { $0.steps.map(\.state) })
        for run in f.runs {
            var user: [AceStepPlannerConstraints.Field: String] = [:]
            for (key, value) in run.user ?? [:] { if let value, let field = AceStepPlannerConstraints.Field(rawValue: key) { user[field] = value.text } }
            var skip: Set<AceStepPlannerConstraints.Field> = []
            if run.skip_caption { skip.insert(.caption) }
            if run.skip_language { skip.insert(.language) }
            var rules = AceStepPlannerConstraints(vocabulary: vocabulary, user: user, skipping: skip)
            for (i, step) in run.steps.enumerated() {
                let ours = Self.name(rules.state)
                #expect(ours == step.state, "\(run.name) step \(i)")
                guard ours == step.state else { break }
                // The recorded scores: a gentle slope down the ids, 10 at the wanted token.
                func score(_ id: Int) -> Double { id == step.wanted ? 10 : -1e-4 * Double(id) }
                let best: ([Int]) -> Int = { $0.max { score($0) < score($1) } ?? -1 }
                let choice = try rules.next(top: { step.wanted }, best: best)
                switch choice {
                case .any: #expect(step.allowedCount == f.vocab_size, "\(run.name) step \(i)")
                case .text:
                    #expect(step.allowedCount == f.vocab_size - AceStepPlannerVocabulary.codebookSize - 1, "\(run.name) step \(i): \(step.allowedCount)")
                    #expect(step.chosen != vocabulary.backtick && AceStepPlannerVocabulary.code(for: step.chosen) == nil)
                case .only(let ids):
                    #expect(ids.count == step.allowedCount, "\(run.name) step \(i): \(ids.count) vs \(step.allowedCount)")
                    if let allowed = step.allowed { #expect(ids.sorted() == allowed.sorted(), "\(run.name) step \(i)") }
                    #expect(best(ids) == step.chosen, "\(run.name) step \(i)")
                }
                rules.advance(with: step.chosen)
            }
            #expect(Self.name(rules.state) == run.final_state, "\(run.name)")
        }
        #expect(table.missing.isEmpty, "not recorded: \(table.missing.prefix(5))")
        #expect(names.count >= 14, "every phase of the plan is covered: \(names.sorted())")
    }

    @Test func valueRanges() throws {
        let vocabulary = try AceStepPlannerFieldVocabulary(tokenizer: AceStepPlannerFixture.Table(.load()))
        /// Every complete value a field's tree can spell, as tokens (one accidental is split over several tokens, so text would not do).
        func values(_ field: AceStepPlannerConstraints.Field) -> [[Int]] {
            (vocabulary.trees[field] ?? [:]).filter { $0.value.contains(vocabulary.newline) }.map(\.key)
        }
        #expect(values(.bpm).count == 271)
        #expect(values(.duration).count == 591)
        #expect(values(.keyscale).count == 70)
        #expect(values(.language).count == 51)
        #expect(values(.timesignature).count == 4)
        #expect(Set(AceStepPlannerFieldVocabulary.languages).count == 51 && AceStepPlannerFieldVocabulary.languages.last == "unknown")
    }

    // MARK: Codes

    @Test func codeCountIsFivePerSecondCutDown() throws {
        let f = try AceStepPlannerFixture.load()
        #expect(AceStepPlanner.codeCount(duration: 10) == 50 && AceStepPlanner.codeCount(duration: 240) == 1200)
        #expect(f.codes_10s.count == 51, "50 codes, then the forced end")
        #expect(f.codes_10s.dropLast().allSatisfy { $0 == [64_000, 151_669, 215_668] } && f.codes_10s.last == [1, 151_645, 151_645])
        // The recorded count includes the forced end of turn.
        #expect(AceStepPlanner.codeCount(duration: 12.9) == 64 && f.codes_12_9s_count == 65)
    }

    @Test func codeIdsAndTexts() {
        #expect(AceStepPlannerVocabulary.code(for: 151_669) == 0 && AceStepPlannerVocabulary.code(for: 215_668) == 63_999)
        #expect(AceStepPlannerVocabulary.code(for: 151_668) == nil && AceStepPlannerVocabulary.code(for: 215_669) == nil)
        #expect(AceStepPlannerVocabulary.codeText(215_669) == "<|audio_code_64000|>" && AceStepPlannerVocabulary.codeText(217_204) == nil)
    }

    // MARK: The DiT's text prompt (T26)

    @Test func theTextPromptCarriesThePlan() {
        var plan = AceStepPlanMetadata()
        plan.bpm = "168"; plan.caption = "A driving track"; plan.keyscale = "G major"; plan.timesignature = "2"; plan.duration = "10"
        #expect(AceStepPrompt.textString(caption: "mine", duration: 10, plan: plan)
            == "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nA driving track\n\n# Metas\n- bpm: 168\n- timesignature: 2\n- keyscale: G major\n- duration: 10 seconds\n<|endoftext|>\n")
        let bare = AceStepPrompt.textString(caption: "mine", duration: 10, plan: AceStepPlanMetadata())
        #expect(bare.contains("# Caption\nmine\n") && bare.contains("- bpm: N/A\n"), "what the planner left out stays the user's")
        #expect(AceStepPrompt.textString(caption: "mine", duration: 10).contains(AceStepPrompt.instruction), "no plan: MC5's prompt")
    }
}
