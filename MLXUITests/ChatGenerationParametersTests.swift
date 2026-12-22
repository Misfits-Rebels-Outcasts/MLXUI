import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

// PA-1 — opt-in sampling plumbing leaves today's parameters untouched.

struct ChatGenerationParametersTests {
    private func assertSame(_ a: GenerateParameters, _ b: GenerateParameters,
                            sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(a.maxTokens == b.maxTokens, sourceLocation: sourceLocation)
        #expect(a.temperature == b.temperature, sourceLocation: sourceLocation)
        #expect(a.topP == b.topP, sourceLocation: sourceLocation)
        #expect(a.topK == b.topK, sourceLocation: sourceLocation)
        #expect(a.minP == b.minP, sourceLocation: sourceLocation)
        #expect(a.seed == b.seed, sourceLocation: sourceLocation)
        #expect(a.repetitionPenalty == b.repetitionPenalty, sourceLocation: sourceLocation)
    }

    @Test func noneKeepsTodaysChatParameters() {
        let today = GenerateParameters(maxTokens: 2048, temperature: 0.7)
        assertSame(ChatGenerationSettings.none.applied(to: ChatGenerationSettings.chatBase), today)
        assertSame(ChatGenerationSettings.chatBase, today)
    }

    @Test func aSetValueChangesOnlyItsOwnField() {
        let today = GenerateParameters(maxTokens: 2048, temperature: 0.7)
        var expected = today
        expected.topP = 0.5
        assertSame(ChatGenerationSettings(topP: 0.5).applied(to: ChatGenerationSettings.chatBase), expected)

        expected = today
        expected.seed = 42
        assertSame(ChatGenerationSettings(seed: 42).applied(to: ChatGenerationSettings.chatBase), expected)

        expected = today
        expected.maxTokens = 100
        expected.repetitionPenalty = 1.1
        assertSame(ChatGenerationSettings(repetitionPenalty: 1.1, maxTokens: 100)
            .applied(to: ChatGenerationSettings.chatBase), expected)

        expected = today
        expected.temperature = 0
        expected.topK = 20
        expected.minP = 0.05
        assertSame(ChatGenerationSettings(temperature: 0, topK: 20, minP: 0.05)
            .applied(to: ChatGenerationSettings.chatBase), expected)
    }

    @Test func vlmNilSamplingEqualsTodaysParameters() {
        let today = GenerateParameters(maxTokens: 512)
        let sampling: ChatGenerationSettings? = nil
        let built = sampling?.applied(to: GenerateParameters(maxTokens: 512)) ?? GenerateParameters(maxTokens: 512)
        assertSame(built, today)
        // `.none` is also a no-op on the VLM base (temperature stays mlx-swift-lm's 0.6).
        assertSame(ChatGenerationSettings.none.applied(to: GenerateParameters(maxTokens: 512)), today)
        #expect(today.temperature == 0.6)
    }

    @Test func serverSamplingDefaultsAreNotRerouted() {
        // `SamplingDefaultsTests` / `ServeChatTests` pin the server's reader; the PA reader is a separate type.
        let data = Data(#"{"temperature": 0.3, "top_p": 0.8}"#.utf8)
        let server = SamplingDefaults.parse(data)
        #expect(server.temperature == 0.3)
        #expect(server.topP == 0.8)
        let missing = SamplingDefaults.parse(nil)
        #expect(missing.temperature == 0.7)
        #expect(missing.topP == 1.0)
    }
}
