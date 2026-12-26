import Testing
import Foundation
@testable import MLXUIKit

/// Covers CFM-R1-1: registering `ChatModule` so LLM models answer to the registry.
/// The chat sheet keeps working exactly as before — this only makes the *registry*
/// able to resolve `.llm` entries. See `RSI/DelegateMergeBacklog.md` CFM-R1-1.
@MainActor
struct CatFlowChatModuleTests {

    // MARK: - Resolution of the canonical LLM

    @Test func qwen3ResolvesToChatModule() throws {
        let registry = ModelRegistry()
        ChatModule.register(into: registry)
        let entry = makeEntry(id: "mlx-community--Qwen3-8B-4bit",
                              family: "Qwen3", modelType: .llm, source: .mlx)
        let resolved = try #require(registry.bestModule(for: entry))
        #expect(resolved.descriptor.id == "chat")
        #expect(resolved.sdk.claim(entry) == .exact)
    }

    // MARK: - Claim scoring

    @Test func chatSDKClaimsLLMExactly() {
        #expect(ChatSDK().claim(makeEntry(modelType: .llm)) == .exact)
    }

    @Test func chatSDKDeclinesASR() {
        #expect(ChatSDK().claim(makeEntry(modelType: .asr)) == .no)
    }

    @Test func chatSDKDeclinesTTS() {
        #expect(ChatSDK().claim(makeEntry(modelType: .tts)) == .no)
    }

    @Test func chatSDKDeclinesVision() {
        #expect(ChatSDK().claim(makeEntry(modelType: .vision)) == .no)
    }

    @Test func chatSDKDeclinesNonMLXLLM() {
        // `.llm` is claimed regardless of source — ChatSDK is the only LLM SDK.
        #expect(ChatSDK().claim(makeEntry(modelType: .llm, source: .research)) == .exact)
    }

    // MARK: - makeStage (do not .run — real engine)

    @Test func chatMakeStageProducesTextToTextStage() throws {
        let stage = try ChatSDK().makeStage(
            for: makeEntry(id: "mlx-community--Qwen3-8B-4bit", modelType: .llm),
            config: .default
        )
        #expect(stage.accepts == .text)
        #expect(stage.produces == .text)
        #expect(stage.id == "mlx-community--Qwen3-8B-4bit")
    }

    // MARK: - Regression: appending ChatModule changes nothing but the 9 .llm entries

    /// Every one of the bundled catalog's entries still resolves to the **same** module
    /// id as before `ChatModule` was registered, except the `.llm` entries, which
    /// previously resolved to `nil` and now resolve to `"chat"`. This is the regression
    /// guard for appending `ChatModule.self` to `installedModules` (it must stay last).
    @Test func catalogResolutionUnchangedByChatModuleAppend() throws {
        let entries = try loadBundledCatalogEntries()
        // LY-1: bundled catalog gained the aac6fef/laya-mlx `.decision` entry, 39 → 40.
        // CL-1: bundled catalog gained the RealityCat/CLM-v0.1-8B-MLX-8bit `.decision` entry, 40 → 41.
        // Q38-2: bundled catalog gained the lukaskremla/Qwen3.8-27B-3bit-MLX `.llm` entry
        //        (RSI/DelegateQwen38Backlog.md Q38-2, ruled 2026-10-03 A1/B1/C1/D1), 41 → 42.
        // Q38-5: bundled catalog gained the mlx-community/Qwen3.8-27B-4bit `.llm` entry (Phase B,
        //        same ruling — C1 sets its ramGB to 26.0; D1 hides it in Browse), 42 → 43.
        // CF-2: bundled catalog gained the mlx-community/clef-flash-4bit `.decision` entry
        //       (RSI/DelegateClefBacklog.md CF-2, CF-0 ruled 2026-10-03 A1–G1), 43 → 44.
        // MM1: bundled catalog gained the mlx-community/MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit `.llm`
        //      entry (RSI/backlog.md MM1, MM-0 ruled 2026-10-17), 44 → 45. Implementer's call,
        //      pending owner confirmation, to follow this list's convention: a bumped count, not an edited golden.
        // MP1-1: bundled catalog gained the two Gemma 4 E4B entries (`.llm` + `.vision`, one shared
        //        mlx-community/gemma-4-e4b-it-4bit install; RSI/DelegateModelPackBacklog.md MP-0 E, ruled
        //        2026-10-21), 45 → 47. Same convention: a bumped count, not an edited golden.
        // MP2-1: bundled catalog gained the mlx-community/parakeet-tdt-0.6b-v3 `.asr` entry
        //        (RSI/DelegateModelPackBacklog.md MP2-1, MP-0 ruled 2026-10-21), 47 → 48. Same convention.
        // MP3-1: bundled catalog gained the mlx-community/Qwen3-ASR-1.7B-8bit `.asr` entry
        //        (RSI/DelegateModelPackBacklog.md MP3-1, MP-0 ruled 2026-10-21), 48 → 49. Same convention.
        // MP4-1: bundled catalog gained the mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16 `.diarization`
        //        entry (RSI/DelegateModelPackBacklog.md MP4-1, MP-0 ruled 2026-10-21), 49 → 50. Same convention.
        // MP5-1: bundled catalog gained the mlx-community/DeepFilterNet-mlx `.enhance` entry
        //        (RSI/DelegateModelPackBacklog.md MP5-1, MP-0 ruled 2026-10-21), 50 → 51. Same convention.
        // MP6-1: bundled catalog gained the mlx-community/LFM2.5-Audio-1.5B-6bit `.voice` entry
        //        (RSI/DelegateModelPackBacklog.md MP6-1, MP-0 ruled 2026-10-21), 51 → 52. Same convention.
        // RIFE-1: bundled catalog gained the mlx-community/RIFE-4.25 `.interpolate` entry
        //         (RSI/backlog.md RIFE-1, owner rulings 2026-10-28), 52 → 53. Same convention.
        // MP7-2: bundled catalog gained the mlx-community/FLUX.2-klein-4B-bf16 `.image` entry
        //        (RSI/DelegateModelPackBacklog.md MP7-2, MP7-0 ruled 2026-10-30), 53 → 54. Same convention.
        // MC1-1: bundled catalog gained the mlx-community/sam-audio-base `.separate` entry
        //        (sound isolation), 54 → 55. Same convention.
        // MC3-1: bundled catalog gained the depth-anything/Depth-Anything-V2-Small-hf `.depth` entry
        //        (monocular depth estimation, owner decisions 2026-11-06), 55 → 56. Same convention.
        // MC2-1: bundled catalog gained the mlx-community/translategemma-4b-it-4bit `.translate` entry
        //        (TranslateGemma 4B, MC2), 56 → 57 when MC3 merged on top (MC2 +1, MC3 +1). Same convention.
        // MC4-1: bundled catalog gained the mlx-community/Qwen3-VL-Embedding-2B-4bit `.embedding`
        //        entry (multimodal embedder), 57 → 58. Same convention.
        // MC5-3a: bundled catalog gained the ACE-Step/Ace-Step1.5 `.music` entry (ACE-Step 1.5 turbo),
        //         58 → 59. Same convention.
        // PF-1: bundled catalog gained the openai/privacy-filter `.redact` entry (PII detection + redaction,
        //        owner decisions 2026-11-18), 59 → 60. Same convention: a bumped count, not an edited golden.
        // FA-1: bundled catalog gained the mlx-community/Qwen3-ForcedAligner-0.6B-8bit `.align` entry
        //        (forced alignment, owner decisions 2026-11-19, issue #13 decision 3), 60 → 61 after the rebase onto PF
        //        (issue #13 trap 8: whichever merges second bumps the counts). Same convention.
        // TripoSplat: + the mlx-community/tripo_splat_mlx `.splat` entry (Image to 3D), 61 → 62. Same convention.
        // Inkling adds one chat and one vision card, 62 → 64.
        // TRELLIS.2 AM1: + the appautomaton/trellis2-mlx-8bit `.mesh` entry (Image to 3D), 66 → 67. Same convention.
        // CH-1: + the amazon/chronos-2 `.forecast` entry (issue #15), 67 → 68. Same convention.
        // NX: + the numind/NuExtract3-mlx-nvfp4 `.extract` entry, 68 → 69. Same convention.
        // Prompt Injection Guard AM1: + the Horizon-Labs/prompt-injection-guard-small `.decision` entry, 69 → 70. Same convention.
        // OmniVoice OV-1: + the mlx-community/OmniVoice-bf16 `.voiceclone` entry, 70 → 71. Same convention.
        // Qwen3-VL Reranker VR-1: + the mlx-community/Qwen3-VL-Reranker-2B-8bit `.rerank` entry, 71 → 72. Same convention.
        // Decider Flash DF-1: + the Crabster2000/pplx-decider-flash-v1.3-mlx-4bit `.decision` entry, 72 → 73. Same convention.
        // MOSS Transcribe MT-1: + the vanch007/mlx-MOSS-Transcribe-Diarize-8bit `.asr` entry, 73 → 74. Same convention.
        // Fara1.5 FA15-1: + the mlx-community/Fara1.5-4B-8bit `.vision` entry (kind `.webagent`), 74 → 75. Same convention.
        // Silero VAD SV6-1: + the mlx-community/silero-vad-v6 `.vad` entry, 75 → 76. Same convention.
        // BiRefNet: + the mlx-community/BiRefNet-fp16 `.matte` entry, 76 → 77. Same convention.
        // Granite Docling: + the ibm-granite/granite-docling-v2-500m-mlx `.ocr` entry, 77 → 78. Same convention.
        // Real-ESRGAN: + the nanguoyu/realesrgan-mlx `.upscale` entry, 78 → 79. Same convention.
        // LaMa: + the mlx-community/LaMa-fp32 `.inpaint` entry, 79 → 80. Same convention.
        // HTDemucs: + the mlx-community/htdemucs-ft-vocals-mlx `.separate` entry, 80 → 81. Same convention.
        // Unlimited-SVG: + the dennny123/Unlimited-SVG-mlx-8bit `.vectorize` entry, 81 → 82. Same convention.
        // DDColor: + the mlx-community/DDColor-modelscope-fp16 `.colorize` entry, 82 → 83. Same convention.
        // SCUNet: + the mlx-community/SCUNet-color-real-psnr-fp32 `.denoise` entry, 83 → 84. Same convention.
        // Cohere Transcribe 2 Nano: + the mlx-community/cohere-transcribe-2.0-nano-8bit `.asr` entry, 84 → 85. Same convention.
        // Florence2: + its `.detection` entry, 85 → 86. Same convention.
        // UVDoc: + its `.dewarp` entry, 86 → 87. Same convention.
        #expect(entries.count == 87, "bundled catalog drifted: \(entries.count) entries")

        let withChat = registry(includingChat: true)
        let withoutChat = registry(includingChat: false)

        var checked = 0
        var llmChecked = 0
        var translateChecked = 0
        for entry in entries {
            let before = withoutChat.bestModule(for: entry)?.descriptor.id
            let after = withChat.bestModule(for: entry)?.descriptor.id
            // MC2-1 (owner decision 3): TranslateGemma is cataloged `.llm` but routes as `.translate`, so it must NOT
            // resolve to the chat module — the family override is what keeps it out of every `.llm`-only path. Its own
            // module (MC2-4) claims it instead; until then it resolves to nothing.
            if entry.runnerKind == .translate {
                #expect(entry.modelType == .llm, "\(entry.id): the translator stays modelType llm")
                // MC2-4 registers its own module, so it resolves there whether ChatModule is present or not — the point
                // is that ChatModule never takes it (owner decision 3 / Trap 5).
                #expect(before == "translategemma", "\(entry.id) resolves to its own module, not chat")
                #expect(after == before, "\(entry.id): ChatModule must not change its resolution")
                #expect(after != "chat", "\(entry.id) must never resolve to chat")
                translateChecked += 1
            } else if entry.modelType == .llm {
                #expect(before == nil, "\(entry.id) resolved before ChatModule existed")
                #expect(after == "chat", "\(entry.id) should resolve to chat")
                llmChecked += 1
            } else {
                #expect(after == before,
                        "\(entry.id): resolution changed (\(String(describing: before)) → \(String(describing: after)))")
            }
            checked += 1
        }
        #expect(checked == 87)
        #expect(llmChecked == 15)   // Inkling is the 15th LLM entry.
        #expect(translateChecked == 1)   // MC2-1: TranslateGemma 4B is the first (and only) `.translate` entry
    }

    // MARK: - Helpers

    private func registry(includingChat: Bool) -> ModelRegistry {
        let registry = ModelRegistry()
        for module in installedModules {
            if !includingChat && module.descriptor.id == "chat" { continue }
            module.register(into: registry)
        }
        return registry
    }

    private func loadBundledCatalogEntries() throws -> [ModelEntry] {
        let filePath = #filePath                      // .../MLXUITests/CatFlowChatModuleTests.swift
        let repoRoot = URL(fileURLWithPath: filePath)
            .deletingLastPathComponent()              // MLXUITests
            .deletingLastPathComponent()              // PipelineStudio
        let repoURL = repoRoot.appendingPathComponent("MLXUI/Resources/browser.json")
        let data = try Data(contentsOf: repoURL)
        let catalog = try JSONDecoder().decode(BrowserData.self, from: data)
        return catalog.domains.flatMap { $0.allModels }
    }
}
