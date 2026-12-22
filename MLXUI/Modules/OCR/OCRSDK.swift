import Foundation
import MLXLMCommon

/// `ModelSDK` for OCR. The catalog's OCR repos (PaddleOCR-VL, DeepSeek-OCR, dots.ocr,
/// olmOCR) are MLX VLMs, so OCR runs on the same `MLXVLM` engine as `VLMSDK` — via a
/// `VLMStage` with a **fixed transcription prompt** (OCR has no per-run prompt). No Apple
/// Vision. Claims `.ocr` + `source == .mlx`.
nonisolated struct OCRSDK: ModelSDK {
    let id = "ocr"

    /// Fixed instruction for text extraction.
    static let ocrPrompt =
        "Transcribe all text in this image exactly, preserving reading order. Output only the text."

    /// OCR over a full page can be long; allow more tokens than the LLM default.
    static let ocrMaxTokens = 2048

    /// PA-6 (owner ruling PA-Q10): olmOCR, GLM-OCR and dots.ocr transcribe at temperature 0, as their own configs say
    /// (olmOCR `temperature: 1e-06`, GLM-OCR `do_sample: false`). Without it a `VLMEngine` call samples at mlx-swift-lm's
    /// default 0.6, so the same image gave different text on each run.
    nonisolated enum Sampling {
        static let settings = ChatGenerationSettings(temperature: 0)
        static func parameters(maxTokens: Int) -> GenerateParameters {
            settings.applied(to: GenerateParameters(maxTokens: maxTokens))
        }
    }

    func claim(_ model: ModelEntry) -> ClaimScore {
        guard model.runnerKind == .ocr, model.source == .mlx else { return .no }
        return .exact
    }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        VLMStage(modelID: model.id,
                 hfModelID: model.hfModelId,
                 prompt: config.prompt ?? Self.ocrPrompt,
                 maxTokens: max(config.maxTokens, Self.ocrMaxTokens),
                 sampling: Sampling.settings)
    }
}
