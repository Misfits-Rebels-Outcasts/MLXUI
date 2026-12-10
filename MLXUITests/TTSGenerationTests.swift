import Testing
import Foundation
import MLXAudioCore
@testable import MLXUIKit

// PA-3a — opt-in sampling for the MLXAudio TTS engine.

struct TTSGenerationTests {
    /// Stand-in for a model's `defaultGenerationParameters` (Qwen3-TTS: 4096 / 0.9 / 1.0 / rep 1.05).
    private var base: MLXAudioCore.GenerateParameters {
        MLXAudioCore.GenerateParameters(maxTokens: 4096, temperature: 0.9, topP: 1.0, repetitionPenalty: 1.05)
    }

    @Test func nilOrEmptySamplingKeepsTodaysCall() {
        #expect(MLXAudioTTSEngine.generationParameters(base: base, sampling: nil) == nil)
        #expect(MLXAudioTTSEngine.generationParameters(base: base, sampling: .none) == nil)
    }

    @Test func aSetValueChangesOnlyItsOwnField() throws {
        let p = try #require(MLXAudioTTSEngine.generationParameters(base: base, sampling: ChatGenerationSettings(topP: 0.5)))
        #expect(p.topP == 0.5)
        #expect(p.temperature == 0.9)
        #expect(p.repetitionPenalty == 1.05)
        #expect(p.maxTokens == 4096)
        #expect(p.seed == nil)
    }

    @Test func temperatureAndSeedApply() throws {
        let p = try #require(MLXAudioTTSEngine.generationParameters(
            base: base, sampling: ChatGenerationSettings(temperature: 0.3, seed: 12)))
        #expect(p.temperature == 0.3)
        #expect(p.seed == 12)
        #expect(p.topP == 1.0)
    }

    @Test func repetitionPenaltyAtOrBelowOneIsOff() throws {
        let off = try #require(MLXAudioTTSEngine.generationParameters(
            base: base, sampling: ChatGenerationSettings(repetitionPenalty: 1)))
        #expect(off.repetitionPenalty == nil)
        let on = try #require(MLXAudioTTSEngine.generationParameters(
            base: base, sampling: ChatGenerationSettings(repetitionPenalty: 1.3)))
        #expect(on.repetitionPenalty == 1.3)
    }

    @Test func ttsKeysDoNotCollideWithChatKeys() {
        let suite = "pa3a-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defer { defaults.removePersistentDomain(forName: suite) }
        let chat = GenerationSettingsStore(defaults: defaults)
        let tts = TTSGenerationStore.make(defaults: defaults)
        chat.save(ChatGenerationSettings(topP: 0.2), modelID: "m")
        tts.save(ChatGenerationSettings(topP: 0.8, seed: 3), modelID: "m")
        #expect(chat.load(modelID: "m").topP == 0.2)
        #expect(tts.load(modelID: "m").topP == 0.8)
        tts.reset(modelID: "m")
        #expect(tts.load(modelID: "m") == .none)
        #expect(chat.load(modelID: "m").topP == 0.2)
        #expect(GenerationSettingsStore.key(for: "m", prefix: TTSGenerationStore.prefix) == "generation.tts.m")
    }
}
