import Testing
@testable import MLXUIKit

/// Covers `ModelSupport.unsupportedReason` — the flag for architectures with no MLX runner yet
/// (backlog § "Model support gaps").
struct ModelSupportTests {
    @Test func allCatalogArchitecturesNowHaveRunners() {
        // Every OCR / embedder architecture is now runnable — Clef Flash is the gap list's only
        // entry (CF-2 in `RSI/DelegateClefBacklog.md`, pending its CF-5b runner):
        // olmOCR (Qwen2-VL), gemma VLM, MiniLM, ModernBERT (SUP-4), PaddleOCR-VL (SUP-1),
        // dots.ocr / dots.mocr (SUP-3), and DeepSeek-OCR-2 (SUP-2) all resolve to a runner.
        for id in [
            "mlx-community--olmOCR-2-7B-1025-mlx-4bit",
            "mlx-community--gemma-3-4b-it-4bit",
            "mlx-community--all-MiniLM-L6-v2-4bit",
            "mlx-community--nomicai-modernbert-embed-base-bf16",
            "mlx-community--PaddleOCR-VL-0.9B-4bit",
            "mlx-community--dots.mocr-4bit",
            "mlx-community--DeepSeek-OCR-2-bf16",
        ] {
            #expect(ModelSupport.unsupportedReason(for: makeEntry(id: id)) == nil)
        }
    }

    // SA-AM4: SAM3 engine ported — gap removed; sam3 resolves to SegmentAnythingEngine.
    @Test func sam3NowHasARunner() {
        let entry = makeEntry(id: "mlx-community--sam3-4bit")
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    // SV-AM4: SeedVR2 engine ported — gap removed; resolves to SeedVR2Engine.
    @Test func seedvr2NowHasARunner() {
        let entry = makeEntry(id: "mlx-community--SeedVR2-3B-mlx-int8")
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    // LY-4: LayaEngine ported — gap removed; resolves via LayaSDK.
    @Test func layaNowHasARunner() {
        let entry = makeEntry(id: "aac6fef--laya-mlx", hfModelId: "aac6fef/laya-mlx")
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    // CL-4b/CL-5: CLMEngine ported and the real Run UI landed — gap removed; resolves via CLMSDK.
    @Test func clmNowHasARunner() {
        let entry = makeEntry(
            id: "RealityCat--CLM-v0.1-8B-MLX-8bit", hfModelId: "RealityCat/CLM-v0.1-8B-MLX-8bit")
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }
}
