import Testing
import Foundation
@testable import MLXUIKit

/// IK-Q1: Inkling honours only temperature and max tokens (max tokens clamped to 256).
struct InklingGenerationTests {
    @Test func unsetSettingsKeepTodaysBehaviour() {
        let p = InklingGeneration.parameters(from: .none)
        #expect(p.temperature == 0)
        #expect(p.maxTokens == InklingPrompt.maxOutputTokens)
        let q = InklingGeneration.parameters(from: nil)
        #expect(q.temperature == 0 && q.maxTokens == 256)
    }

    @Test func chosenTemperatureReachesTheCall() {
        let p = InklingGeneration.parameters(from: ChatGenerationSettings(temperature: 0.7, maxTokens: 100))
        #expect(p.temperature == 0.7)
        #expect(p.maxTokens == 100)
    }

    @Test func maxTokensClampsToTheCap() {
        #expect(InklingGeneration.parameters(from: ChatGenerationSettings(maxTokens: 4096)).maxTokens == 256)
        #expect(InklingGeneration.parameters(from: ChatGenerationSettings(maxTokens: 0)).maxTokens == 1)
        // The VLM path's own (larger) default is clamped too, and a stored value wins over it.
        #expect(InklingGeneration.parameters(from: nil, fallbackMaxTokens: 1024).maxTokens == 256)
        #expect(InklingGeneration.parameters(from: ChatGenerationSettings(maxTokens: 64), fallbackMaxTokens: 1024).maxTokens == 64)
    }

    @Test func otherSamplingFieldsAreIgnored() {
        let p = InklingGeneration.parameters(from: ChatGenerationSettings(
            temperature: 0.3, topP: 0.5, topK: 10, minP: 0.1, repetitionPenalty: 1.2, seed: 7, maxTokens: 50))
        #expect(p.temperature == 0.3 && p.maxTokens == 50)
    }

    @Test func recognisesInklingByHFRepoOnly() {
        #expect(InklingGeneration.isInkling(hfModelID: InklingEngine.repository))
        #expect(!InklingGeneration.isInkling(hfModelID: "mlx-community/Qwen3-4B-4bit"))
        #expect(!InklingGeneration.isInkling(hfModelID: InklingEngine.repository.replacingOccurrences(of: "/", with: "--")))
    }

    @Test func generationSectionControlList() {
        #expect(GenerationSection.visibleControls(modelID: InklingEngine.repository) == ["Temperature", "Max tokens"])
        let other = GenerationSection.visibleControls(modelID: "mlx-community/Qwen3-4B-4bit")
        #expect(other.count == 7)
        #expect(other == ["Temperature", "Top P", "Top K", "Min P", "Repetition penalty", "Max tokens", "Seed"])
    }
}
