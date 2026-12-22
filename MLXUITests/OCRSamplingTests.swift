import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

// PA-6 — OCR transcription samples at temperature 0; image Q&A keeps the engine default.

struct OCRSamplingTests {
    @Test func ocrParametersAreGreedyAndKeepMaxTokens() {
        let p = OCRSDK.Sampling.parameters(maxTokens: 2048)
        #expect(p.temperature == 0)
        #expect(p.maxTokens == 2048)
        #expect(OCRSDK.Sampling.parameters(maxTokens: 4096).maxTokens == 4096)
        // Only temperature differs from the engine default.
        let base = GenerateParameters(maxTokens: 2048)
        #expect(p.topP == base.topP)
        #expect(p.topK == base.topK)
        #expect(p.minP == base.minP)
        #expect(p.seed == base.seed)
        #expect(p.repetitionPenalty == base.repetitionPenalty)
    }

    @Test func ocrSettingsSetOnlyTemperature() {
        #expect(OCRSDK.Sampling.settings == ChatGenerationSettings(temperature: 0))
    }

    @Test func vlmNilSamplingStillGivesTheEngineDefault() {
        // `VLMEngine.generate` with `sampling: nil` builds exactly `GenerateParameters(maxTokens:)` (VLMEngine.swift).
        let sampling: ChatGenerationSettings? = nil
        let p = sampling?.applied(to: GenerateParameters(maxTokens: 512)) ?? GenerateParameters(maxTokens: 512)
        #expect(p.temperature == 0.6)
        #expect(p.maxTokens == 512)
    }

    @Test func ocrSDKBuildsAStageWithoutALoad() throws {
        // The SDK's stage init takes the OCR sampling; building it must not need weights.
        let stage = VLMStage(modelID: "m", hfModelID: "org/m", prompt: "p", maxTokens: 10,
                             sampling: OCRSDK.Sampling.settings)
        #expect(stage.prompt == "p")
    }
}
