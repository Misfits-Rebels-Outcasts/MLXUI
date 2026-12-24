import Testing
import Foundation
@testable import MLXUIKit

/// PC-2 — the pure parts: when the cache may run, and where it checkpoints. (The real-model
/// equivalence tests are in `PromptCacheRealModelTests`.)
struct PromptCachePolicyTests {

    // MARK: kill switch and allowlist

    @Test func theKillSwitchIsShippedOffAndPromptCacheFollowsItAndTheServerGate() {
        #expect(AppState.disablePromptCache == false)               // shipped at Review PC-A, 2026-10-08 (99fda41)
        PromptCache.overrideForTesting = nil
        #expect(PromptCache.isEnabled == (!AppState.disablePromptCache && LocalServerGate.isAvailable))
        PromptCache.overrideForTesting = false
        #expect(PromptCache.isEnabled == false)                     // the test override still wins either way
        PromptCache.overrideForTesting = true
        #expect(PromptCache.isEnabled == true)
        PromptCache.overrideForTesting = nil
    }

    /// PC-B1: the key said 3.31.3 long after the packages moved. A snapshot from another version must never match.
    @Test func theCacheKeyNamesThePinnedPackages() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let manifest = try String(contentsOf: root.appendingPathComponent("Package.swift"), encoding: .utf8)
        func pin(_ package: String) throws -> String {
            let line = try #require(manifest.split(separator: "\n").first { $0.contains("ml-explore/" + package + "\"") })
            return String(try #require(line.split(separator: "exact: \"").last?.prefix { $0 != "\"" }))
        }
        #expect(PromptCacheModelKey.pinnedLibraryVersion
                == "mlx-swift-lm \(try pin("mlx-swift-lm")), mlx-swift \(try pin("mlx-swift"))")
    }

    @Test func theAllowlistIsExactlyTheFamiliesWithAPassingRealModelTest() {
        // Pinned (ruling D1). Adding a family means a journal line showing its real-model test.
        #expect(PromptCacheAllowlist.tested == ["qwen3", "qwen3_5", "gemma3_text", "llama", "mistral3"])
        // By model_type (owner, 2026-10-08): `mistral3` admits Devstral too, as `qwen3_5` admits Qwen3.8/Bonsai.
        for untested in ["gpt_oss", "qwen2", "ministral3", "qwen3_5_text", ""] {
            #expect(PromptCacheAllowlist.allows(untested) == false, "\(untested)")
        }
    }

    @Test func anUntestedModelTypeBypassesBeforeAnythingElse() {
        #expect(PromptCachePolicy.bypass(enabled: true, modelType: "gpt_oss", seed: nil, kvBits: nil, maxKVSize: nil) == .modelNotTested)
        #expect(PromptCachePolicy.bypass(enabled: false, modelType: "qwen3", seed: nil, kvBits: nil, maxKVSize: nil) == .disabled)
        #expect(PromptCachePolicy.bypass(enabled: true, modelType: "qwen3", seed: 7, kvBits: nil, maxKVSize: nil) == .seeded)
        #expect(PromptCachePolicy.bypass(enabled: true, modelType: "qwen3", seed: nil, kvBits: 4, maxKVSize: nil) == .customKVCache)
        #expect(PromptCachePolicy.bypass(enabled: true, modelType: "qwen3", seed: nil, kvBits: nil, maxKVSize: 1024) == .customKVCache)
        #expect(PromptCachePolicy.bypass(enabled: true, modelType: "gemma3_text", seed: nil, kvBits: nil, maxKVSize: nil) == nil)
    }

    // MARK: probe conversations

    @Test func theProbeAddsAnAssistantAndAUserTurnAndTheSystemProbeKeepsOnlyTheLeadingSystemMessages() {
        let messages = [ServeMessage(role: .system, text: "S1"), ServeMessage(role: .system, text: "S2"),
                        ServeMessage(role: .user, text: "u1"), ServeMessage(role: .assistant, text: "a1"),
                        ServeMessage(role: .user, text: "u2")]
        let probes = PromptCheckpoints.probeMessages(for: messages)
        #expect(probes.turn.count == messages.count + 2)
        #expect(Array(probes.turn.prefix(messages.count)) == messages)
        #expect(probes.turn.suffix(2).map(\.role) == [.assistant, .user])
        #expect(probes.system?.map(\.text) == ["S1", "S2", PromptCheckpoints.probeUser])
        #expect(probes.system?.map(\.role) == [.system, .system, .user])
        #expect(PromptCheckpoints.probeMessages(for: [ServeMessage(role: .user, text: "hi")]).system == nil)
    }

    // MARK: positions

    private func ids(_ n: Int) -> [Int] { Array(0..<n) }

    @Test func aChatMLStyleTemplatePutsTBeforeTheGenerationPromptAndSBeforeTheUserWords() {
        // actual = 1000 tokens, the last 4 being the generation prompt; probes diverge at 996 / 700.
        let actual = ids(1000)
        let turn = Array(actual[0..<996]) + [-1, -2, -3]
        let system = Array(actual[0..<700]) + [-9]
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: turn, systemProbe: system, minimumLength: 256) == [700, 996])
    }

    @Test func theSystemBoundaryBecomesTheEndOfTheSystemContentWhenTheSuffixProbeIsGiven() {
        // actual: system content 0..<695, then the user header up to 700, then the user words.
        let actual = ids(1000)
        let turn = Array(actual[0..<996]) + [-1, -2, -3]
        let system = Array(actual[0..<700]) + [-9]
        let systemEnd = Array(actual[0..<695]) + [-8, -8, -8]       // the suffix probe stops agreeing where the content ends
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: turn, systemProbe: system, systemEndProbe: systemEnd,
                                            minimumLength: 256) == [694, 996])       // E (one token back) replaces S
        // without the suffix probe nothing changes (a failed render falls back to S)
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: turn, systemProbe: system, systemEndProbe: nil,
                                            minimumLength: 256) == [700, 996])
        // never beyond what the real prompt shares with the system probe
        let early = Array(actual[0..<300]) + [-9]
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: turn, systemProbe: early, systemEndProbe: systemEnd,
                                            minimumLength: 256) == [299, 996])
    }

    @Test func theSuffixProbeIsTheSystemProbeWithATextSuffixOnTheLastSystemMessage() {
        let messages = [ServeMessage(role: .system, text: "S1"), ServeMessage(role: .system, text: "S2"),
                        ServeMessage(role: .user, text: "u1")]
        let probes = PromptCheckpoints.probeMessages(for: messages)
        #expect(probes.systemEnd?.map(\.text) == ["S1", "S2" + PromptCheckpoints.probeSystemSuffix, PromptCheckpoints.probeUser])
        #expect(PromptCheckpoints.probeMessages(for: [ServeMessage(role: .user, text: "hi")]).systemEnd == nil)
    }

    @Test func aTemplateWhoseWholePromptIsTheStableBoundaryIsClampedToLeaveATailToken() {
        // Gemma 3: nothing follows `model⏎`, so the probe agrees with the whole prompt (T == n).
        let actual = ids(500)
        let turn = actual + [-1, -2]
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: turn, systemProbe: nil, minimumLength: 256) == [499])
    }

    @Test func positionsBelowTheMinimumAreDroppedAndEqualOnesAreNotRepeated() {
        let actual = ids(1000)
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: Array(actual[0..<100]) + [-1], systemProbe: nil, minimumLength: 256).isEmpty)
        let same = Array(actual[0..<800]) + [-1]
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: same, systemProbe: same, minimumLength: 256) == [800])
        // a failed render (nil probe) just means no checkpoint from it
        #expect(PromptCheckpoints.positions(actual: actual, turnProbe: nil, systemProbe: nil, minimumLength: 256).isEmpty)
    }

    // MARK: the TCP-1 detector used by the real-model markup test

    @Test func theDroppedCloseDetectorSeesTCP1AndNothingElse() {
        #expect(PromptCacheMarkup.hasDroppedClose("<div<span>hi</span></div>"))              // TCP-1: `>` dropped
        #expect(PromptCacheMarkup.hasDroppedClose("<div\n<span>hi</span>\n</div>"))          // …with a newline where it was
        #expect(PromptCacheMarkup.hasDroppedClose("x <div class=\"a\" <span>"))
        #expect(!PromptCacheMarkup.hasDroppedClose("<div><span>hi</span></div>"))
        #expect(!PromptCacheMarkup.hasDroppedClose("<div>\n<span>hi</span>\n</div>"))        // Ministral's layout is fine
        #expect(!PromptCacheMarkup.hasDroppedClose("a < b and b > c"))
        #expect(!PromptCacheMarkup.hasDroppedClose(""))
        #expect(PromptCacheMarkup.completeTags(in: "<div>\n<span>hi</span>\n</div>") == 4)
        #expect(PromptCacheMarkup.completeTags(in: "no markup here") == 0)
    }
}
