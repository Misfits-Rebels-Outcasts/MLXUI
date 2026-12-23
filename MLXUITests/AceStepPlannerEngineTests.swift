import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// MC6-4 sampling and MC6-7 staging, on tiny weights: the plan runs first and is gone before the music model loads, its text and codes reach the prompt and the
/// source latents, and a run without the planner is exactly MC5's.
@Suite(.serialized)
struct AceStepPlannerEngineTests {

    // MARK: Sampling

    @Test func topPKeepsWhatUpstreamKeeps() throws {
        // mlx_lm: ascending cumulative (own share included) must exceed 1 - p. With p 0.7: 0.1 -> 0.1 no, 0.2 -> 0.3 no (not above), 0.3 -> 0.6 yes, 0.4 -> 1.0 yes.
        let logprobs = log(MLXArray([0.4, 0.1, 0.3, 0.2] as [Float], [1, 4]))
        let kept = AceStepPlannerSampling.nucleus(logprobs, topP: 0.69).asArray(Float.self)
        #expect(kept.map(\.isFinite) == [true, false, true, false])
        #expect(AceStepPlannerSampling.nucleus(logprobs, topP: 0.05).asArray(Float.self).map(\.isFinite) == [true, false, false, false], "the best one always stays")
    }

    @Test func samplingRepeatsWithTheSeedAndNeverPicksAMaskedToken() throws {
        let logits = MLXRandom.normal([1, 500], key: MLXRandom.key(3)) + MLXArray((0 ..< 500).map { $0 % 2 == 0 ? Float(0) : -.infinity }, [1, 500])
        func draw(_ seed: UInt64) throws -> [Int] {
            let random = MLXRandom.RandomState(seed: seed), sampling = AceStepPlannerSampling()
            return try (0 ..< 30).map { _ in try sampling.sample(logits, random: random) }
        }
        let a = try draw(7)
        #expect(try draw(7) == a && draw(8) != a)
        #expect(a.allSatisfy { $0 % 2 == 0 })
        let greedy = AceStepPlannerSampling(temperature: 0)
        #expect(try greedy.sample(MLXArray([0.1, 3, 2] as [Float], [1, 3]), random: MLXRandom.RandomState(seed: 0)) == 1)
    }

    /// The draws of `mx.random.seed(12345)` + `mx.random.categorical(mx.zeros((1, 1000)))` x 12 in upstream's venv (mlx 0.30.6).
    @Test func theRandomSequenceIsUpstreams() throws {
        let random = MLXRandom.RandomState(seed: 12_345), flat = MLXArray.zeros([1, 1000])
        let draws = (0 ..< 12).map { _ in AceStepPlannerSampling.draw(flat, key: random.next()).item(Int.self) }
        #expect(draws == [713, 92, 521, 614, 350, 770, 75, 178, 44, 565, 133, 381])
    }

    // MARK: Staging

    final class Plans: AceStepPlanSource, @unchecked Sendable {
        private let lock = NSLock()
        private var seen = 0
        let codes: [Int]?, hang: Bool
        init(codes: [Int]? = nil, hang: Bool = false) { self.codes = codes; self.hang = hang }
        var calls: Int { lock.withLock { seen } }
        func plan(for request: AceStepRequest, onProgress: @Sendable (Int, Int) -> Void) async throws -> AceStepPlan {
            lock.withLock { seen += 1 }
            let n = AceStepPlanner.codeCount(duration: request.duration)
            onProgress(1, n)
            while hang { try Task.checkCancellation(); try await Task.sleep(for: .milliseconds(5)) }
            onProgress(n, n)
            var metadata = AceStepPlanMetadata()
            metadata.caption = "planned caption"; metadata.bpm = "90"
            return AceStepPlan(metadata: metadata, codes: codes ?? (0 ..< n).map { $0 * 31 })
        }
    }

    struct TextSpy: AceStepTextSource {
        let seen: @Sendable (AceStepRequest) -> Void
        func inputs(for request: AceStepRequest) async throws -> AceStepTextInputs {
            seen(request)
            return try await AceStepEngineTests.TinyText().inputs(for: request)
        }
    }

    final class Box<T>: @unchecked Sendable {
        private let lock = NSLock(); private var all: [T] = []
        func add(_ v: T) { lock.withLock { all.append(v) } }
        var values: [T] { lock.withLock { all } }
    }

    /// The tiny model folder with the tiny detokenizer's tensors (same hidden size) and its layer count.
    static func folder() throws -> URL {
        let dir = try AceStepEngineTests.makeFolder()
        let file = dir.appendingPathComponent("acestep-v15-turbo/model.safetensors")
        let index = try SafetensorsIndex(url: file)
        var arrays = try index.read(index.names)
        for (k, v) in try AceStepDetokenizerTests.load().weights { arrays[k] = v }
        eval(Array(arrays.values))
        try FileManager.default.removeItem(at: file)
        try MLX.save(arrays: arrays, url: file)
        let configURL = dir.appendingPathComponent("acestep-v15-turbo/config.json")
        var config = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        config["num_attention_pooler_hidden_layers"] = 2
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)
        return dir
    }

    static let sung = AceStepRequest(caption: "mine", lyrics: "la la", duration: 2, seed: 7, usePlanner: true)

    @Test func thePlannerRunsFirstAndIsReleasedBeforeTheMusicModelLoads() async throws {
        let dir = try Self.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        let events = Box<AceStepEvent>(), requests = Box<AceStepRequest>(), plans = Plans()
        var engine = AceStepEngineTests.engine(dir, text: TextSpy(seen: { requests.add($0) }), observer: { events.add($0) })
        engine.planSource = plans
        let planned = try await engine.generate(Self.sung)
        #expect(planned.audio.samples.allSatisfy(\.isFinite) && planned.audio.frameCount == 96_000)
        let order: [AceStepEvent] = [.phase(.plan(done: 0, of: 10)), .phase(.plan(done: 10, of: 10)), .released(.planner), .phase(.text), .loaded(.text), .loaded(.condition), .released(.condition), .loaded(.dit)]
        let at = order.compactMap { events.values.firstIndex(of: $0) }
        #expect(at.count == order.count && at == at.sorted(), "\(events.values)")
        let fractions = events.values.compactMap { e -> Double? in if case .phase(let p) = e { return p.fractionWithPlanner } else { return nil } }
        #expect(fractions == fractions.sorted() && (fractions.last ?? 2) <= 1, "progress only goes forward")
        // The text side sees the plan; the user's own words, language and length are untouched.
        #expect(requests.values.first?.planMetadata?.caption == "planned caption" && requests.values.first?.caption == "mine" && requests.values.first?.duration == 2)

        // Repeatable (R5), different from the no-planner song, and driven by the codes.
        #expect(try await engine.generate(Self.sung).audio == planned.audio)
        engine.planSource = Plans(codes: Array(repeating: 63_999, count: 10))
        #expect(try await engine.generate(Self.sung).audio != planned.audio, "other codes, other music")
    }

    @Test func withoutLyricsOrWithoutTheToggleThePlannerIsNeverAsked() async throws {
        let dir = try Self.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        let plans = Plans()
        var engine = AceStepEngineTests.engine(dir)
        engine.planSource = plans
        var plain = Self.sung; plain.usePlanner = false
        var instrumental = Self.sung; instrumental.lyrics = "  \n"
        let a = try await engine.generate(plain).audio, b = try await engine.generate(instrumental).audio
        #expect(plans.calls == 0)
        #expect(a == b, "the tiny text side ignores the lyrics, so both are MC5's no-planner path")
        #expect(AceStepRequest(caption: "x").usePlanner == false, "flows and chat build requests without it")
    }

    @Test func aMissingPlannerIsRefusedBeforeAnythingLoads() async throws {
        let dir = try Self.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        let events = Box<AceStepEvent>()
        let engine = AceStepEngineTests.engine(dir, observer: { events.add($0) })
        await #expect(throws: AceStepWeightsError.missingFile("acestep-5Hz-lm-0.6B/config.json")) { try await engine.generate(Self.sung) }
        #expect(events.values.isEmpty)
        var plain = Self.sung; plain.usePlanner = false
        #expect(try await engine.generate(plain).audio.frameCount == 96_000, "the song without it still works")
    }

    @Test func cancelDuringThePlanStopsAndRestoresTheCacheLimit() async throws {
        let dir = try Self.folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        let events = Box<AceStepEvent>(), cell = AceStepEngineTests.LimitCell(5 << 30), downs = Box<Int>()
        var engine = AceStepEngineTests.engine(dir, observer: { events.add($0) }, read: { cell.read() }, write: { cell.write($0) })
        engine.planSource = Plans(hang: true)
        engine.teardown = { downs.add(1); Stream.gpu.synchronize(); Memory.clearCache() }
        let running = engine
        let task = Task { try await running.generate(Self.sung) }
        for _ in 0 ..< 400 where !events.values.contains(.phase(.plan(done: 1, of: 10))) { try await Task.sleep(for: .milliseconds(5)) }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(cell.read() == 5 << 30 && downs.values.count == 1)
        #expect(!events.values.contains(.loaded(.text)), "nothing after the plan was loaded")
    }
}
