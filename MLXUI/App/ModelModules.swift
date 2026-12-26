import Foundation

/// The single shared list of model modules to register at launch. `AppState.init`
/// registers each into its `ModelRegistry` (W4). Append future modules here; nothing else
/// needs to change to add a new model type's UI.
/// Order matters: `MLXWhisperModule` is listed **before** `WhisperModule` so it wins the
/// `.exact` claim tie for `source == .mlx` whisper entries (the registry keeps the
/// earliest-registered on a tie). WhisperKit remains the fallback for any non-mlx whisper.
/// `KokoroModule` (`.exact`) outranks `MLXAudioTTSModule` (`.generic`) by score, so order
/// between them is not load-bearing. `VoxtralModule`, `ParakeetModule` and `Qwen3ASRModule` each claim only their own family's ASR.
/// `PaddleOCRModule`, `DotsOCRModule`, and `DeepSeekOCRModule` are all listed **before** `OCRModule`:
/// each scores `.exact` only for its own checkpoint family (paddleocr / dots / deepseek-ocr), so the
/// tie routes those to their vendored / custom pipelines while all other OCR repos (olmOCR, …) still
/// resolve to `OCRModule`'s MLXVLM path. Those three predicates are disjoint, so order among them
/// isn't load-bearing.
///
/// Coverage (browser.json): chat (LLM) · ASR (Whisper, Voxtral, Parakeet, Qwen3-ASR) · TTS (Kokoro + generic) ·
/// Vision (VLM) · OCR (MLXVLM + PaddleOCR-VL + dots.ocr + DeepSeek-OCR) · Embeddings ·
/// Rerank (Qwen3-Reranker causal yes/no scorer, MoC-4-3) · Decision (Laya 0.4B, a ModernBERT
/// decision encoder, LY-4) · Image generation (FLUX.1) · Image segmentation (SAM3) ·
/// Video generation (WAN 2.1) · Image super-resolution (SeedVR2 3B, SV-AM4) ·
/// Sound isolation (SAM-Audio Base, MC1).
/// `ChatModule` is deliberately **last**: it claims `.llm`, which no other SDK claims, so
/// appending keeps every existing claim resolution byte-identical (the CFM-R1-1 table test
/// guards this).
@MainActor
let installedModules: [ModelModule.Type] = [
    MLXWhisperModule.self,
    WhisperModule.self,
    VoxtralModule.self,
    ParakeetModule.self,
    Qwen3ASRModule.self,
    SortformerModule.self,   // MP4-3a: the only .diarization module; claims Sortformer-family entries only
    SCUNetModule.self,   // the only .denoise module; claims the pinned SCUNet entry only
    Florence2Module.self,   // the only .detection module; claims the pinned Florence2 entry only
    UVDocModule.self,   // the only .dewarp module; claims the pinned UVDoc entry only
    DDColorModule.self,   // the only .colorize module; claims the pinned DDColor entry only
    LaMaModule.self,   // the only .inpaint module; claims the pinned LaMa entry only
    BiRefNetModule.self,   // the only .matte module; claims the pinned BiRefNet entry only
    SileroVADModule.self,   // the only .vad module; claims the pinned Silero entry only
    DeepFilterNetModule.self,   // MP5-3a: the only .enhance module; claims DeepFilterNet-family entries only
    LFMAudioModule.self,   // MP6-3a: the only .voice module; claims LFM2.5-Audio-family entries only
    DemucsModule.self,   // claims the pinned HTDemucs entry only; SAMAudioModule takes the rest of .separate
    SAMAudioModule.self,   // MC1-4: claims SAM-Audio-family entries only
    KokoroModule.self,
    MLXAudioTTSModule.self,
    MusicGenModule.self,
    AceStepModule.self,   // MC5-3i: claims ace-step-family `.music` entries only; MusicGenSDK claims `musicgen` ids only
    VLMModule.self,
    PaddleOCRModule.self,
    GraniteDoclingModule.self,   // its own port; must come before OCRModule
    DotsOCRModule.self,
    SVGModule.self,   // the only .vectorize module; claims the pinned Unlimited-SVG entry only
    DeepSeekOCRModule.self,
    OCRModule.self,
    EmbeddingModule.self,
    RerankModule.self,
    Qwen3VLRerankModule.self,   // ranks text and images; claims the pinned Qwen3-VL-Reranker entry only
    LayaModule.self,
    CLMModule.self,
    // CF-5b: Clef Flash — the third `.decision` family. After CLM because the deciders are
    // registered in the order their pools list them (Laya first, the default).
    ClefModule.self,
    DeciderFlashModule.self,   // claims the pinned Decider Flash entry only
    InjectionGuardModule.self,   // answers one built-in question, so it serves `Gate` rows only
    SDXLTurboModule.self,
    FluxModule.self,
    TripoSplatModule.self,
    Trellis2Module.self,   // AM5: photo → textured GLB; claims the pinned trellis2-mlx-8bit entry only
    Flux2KleinModule.self,   // MP7-4: claims the Klein 4B entry only; FluxSDK.claim returns .no for FLUX.2-family ids
    SegmentAnythingModule.self,
    WanVideoModule.self,
    SeedVR2Module.self,
    RealESRGANModule.self,   // the other .upscale module; claims the pinned Real-ESRGAN entry only
    RIFEModule.self,   // RIFE-3d: the only .interpolate module; claims RIFE-family entries only
    DepthAnythingModule.self,   // MC3-6: the only .depth module; claims depth-anything-family entries only
    // MC2-4: TranslateGemma 4B — the only `.translate` module; claims `translategemma`-family entries only. Listed
    // before `ChatModule` (Trap 5) so the Run-sheet/module table's order matches every other model module; Chat stays
    // last so its `.llm` claim can never move another entry's resolution.
    TranslateGemmaModule.self,
    // PF-7: OpenAI Privacy Filter — the only `.redact` module; claims `privacy-filter`-family entries only. Before
    // `ChatModule` like every other model module (Chat stays last so its `.llm` claim never moves a resolution).
    PrivacyFilterModule.self,
    // FA-5 (issue #13): Qwen3-ForcedAligner 0.6B — the only `.align` module; claims the `Qwen3-ForcedAligner`
    // family only, so the Qwen3-ASR SDK's `qwen3-asr` claim never takes it (and this one takes nothing else).
    // Before `ChatModule`, which stays last.
    ForcedAlignerModule.self,
    // CH-7 (issue #15): Chronos-2 time-series forecasting — the only `.forecast` module; claims the `chronos-2`
    // family only (Trap 11: by family, never by architecture — the checkpoint says `model_type: t5`).
    // Before `ChatModule`, which stays last.
    Chronos2Module.self,
    NuExtractModule.self,   // the only .extract module; claims nuextract-family entries only
    CohereTranscribeModule.self,   // claims the pinned Cohere Transcribe entry only
    MossTranscribeModule.self,   // the only .transcript module; claims the pinned MOSS entry only
    FaraModule.self,   // the only .webagent module; claims the pinned Fara1.5 entry only
    OmniVoiceModule.self,   // the only .voiceclone module; claims the pinned OmniVoice entry only
    ChatModule.self,
]
