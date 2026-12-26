import Foundation

/// CFM-R12-FIX-12 + CFM-R14-2 — a model task's *capability declaration* and the derived
/// pool. Since R14-2 the display-name pools are **not the authority** — each model task
/// names the `RunnerKind` it needs (plus an optional family constraint where one is genuinely
/// required), and candidates are derived from the live catalog by asking the things that know:
/// the corrected `runnerKind`, the registry's own claim answer (`AppState.claimableModelIDs`),
/// and `ModelSupport`. The display-name pools remain only as *preference ordering* for the
/// default seed (the first pool-named entry that is in the derived set).
///
/// `defaultModel(forTask:catalog:claimableModelIDs:)` returns the first derived candidate that
/// the pool names, or nil when the build can't run any of them — which is how
/// `Segment`/`Upscale`/`Rerank`/… honestly report that no runnable model exists in this build
/// (CFM-R14-FIX-2: the derived pool requires the executor to genuinely serve the task, so a
/// `.image`-kind model for the latent family does not make them offerable). `Segment` was in
/// that honest-empty set until the owner ruled `CFM-R13-6` option (1) 2026-08-27 — the
/// executor now serves it and `SAM3` derives (CFM-R15-1).
nonisolated enum TaskModels {
    /// The capability declaration — a model task names the `RunnerKind` it needs. This is
    /// what replaced the display-name pools as the *filter*. A task with no entry here has no
    /// runner kind and therefore no candidates — honest "no model in this build", whatever the
    /// display-name pool used to claim. (`Estimate Depth` was the last such task until MC3 gave
    /// it the `.depth` kind.) `Upscale` was
    /// the other example until BG-2 (2026-10-10) gave the shipped SeedVR2 runner its entry;
    /// see the `"Upscale"` case below. `Rerank` joined
    /// 2026-09-05 (MoC-3-1, `RSI/DelegateMoCBacklog.md`) — it stays honestly empty until MoC-4
    /// adds the first `.rerank` catalog entry; no catalog entry means `derivedModels` still
    /// returns `[]` for it, exactly as before this entry existed.
    ///
    /// SPEC-Q213 (`catflow-mlx/SPEC_QUESTIONS.md`): this table is a port of the Python's
    /// `catalog/models.py::TASK_MODELS`, which omits the six deciders and `Extract Structured`.
    /// There the omission is cosmetic — `models_for_task`'s only consumer is `cli/tasks.py:82`,
    /// the `mlxflow tasks` listing. Swift promoted the same table into an *availability
    /// authority* (CFM-R14-2), so the gap became a functional block; DA-1…DA-3b close it here.
    /// Fixing Swift is not a parity break — the Python's runtime is unaffected either way.
    private static let taskKinds: [String: RunnerKind] = [
        "Transcribe": .asr,
        "Embed": .embedding,
        "Generate": .llm,
        "Summarize": .llm,
        "Translate": .llm,
        "Answer": .llm,
        "Rewrite": .llm,
        "Draft": .llm,
        "Ask": .llm,
        "Title": .llm,
        "Critique": .llm,
        "Verify": .llm,
        "Revise": .llm,
        "Merge": .llm,
        "Text to Table": .llm,
        // DA-1 (RSI/DelegateDeciderBacklog.md, owner ruling 2026-09-09): the six deciders name
        // the `RunnerKind` `RealExecutor.runDecider` actually builds — a plain LLM stage
        // (`makeModelStage(_, .default)`) for every one, whether it renders a runtime-owned
        // frame (Classify, Gate, Score, Judge, Think) or builds the ask from the asset directly
        // (Decide, `engines.llm.decide`). With no entry here `derivedModels` failed on its
        // first guard clause, the pool was `[]`, and `TaskAvailability` reported
        // `.needsNewerSupport` — an empty Model menu and a false "needs a model" warning on the
        // 21 gallery rows that name these tasks and run fine.
        "Decide": .llm, "Classify": .llm, "Gate": .llm,
        "Score": .llm, "Judge": .llm, "Think": .llm,
        // DA-3b (RSI/DelegateDeciderBacklog.md): held out of DA-1 until DA-3a's
        // `ExtractStructuredStage` gave `RealExecutor` a genuine path for it — adding the kind
        // before the executor served the task is exactly what
        // `offerableModelTasksAreExecutorServed` warns against. Now that
        // `engines.llm.extract_structured` runs a real schema-mode extraction, this offers it
        // to the six business flows (06 ContractScan, 09 InvoiceLedger, 14 FrontmatterBot,
        // 28 TicketTrends, 30 ReceiptsExpense, 55 ReceiptsLedger).
        "Extract Structured": .llm,
        "Speak": .tts,
        "Describe Image": .vision,
        "OCR": .ocr,
        "Generate Image": .image,
        "Edit Image": .image,
        "Instruct Edit": .image,
        "Inpaint": .image,
        "Init Latent": .image,
        "Encode Latent": .image,
        "Decode Latent": .image,
        "Denoise": .image,
        "Generate Video": .video,
        "Animate": .video,
        "Generate Sound": .music,
        "Segment": .segmentation,
        // BG-2 (RSI/DelegateBasicImageFlowsBacklog.md, owner ruling R1, 2026-10-10). `Upscale`
        // was the leftover of the two tasks the table's own doc comment named as honestly
        // empty — SV-AM1…AM5 + SV-AM-W shipped the SeedVR2 catalog entry, `SeedVR2Stage`,
        // `SeedVR2SDK`'s claim, the Run UI, the `CatalogBridge` "SeedVR2 3B" row and the
        // `seedvr2-3b.json` manifest, but never updated this table or
        // `servedRefNamePrefixes`. `derivedModels(for: "Upscale", …)` therefore returned `[]`,
        // the editor's `isRunnableModel` was false, and gallery flow 64's row 2 read "needs a
        // model — pick one that runs on this Mac" while naming `SeedVR2 3B` itself.
        // MC3-8: `Estimate Depth` joined once Depth Anything V2 Small gave it a stage and a catalog entry.
        "Upscale": .upscale,
        "Rerank": .rerank,
        // MC3-8 (issue #6, owner decision 7): `Estimate Depth` is served by the Depth Anything V2 Small port.
        // The declared task was honest-empty until MC3 gave it a runner kind, a stage and a catalog entry.
        "Reconstruct Splat": .splat,
        "Reconstruct Mesh": .mesh,
        "Estimate Depth": .depth,
        // ER-10 (SPEC-Q238 / SPEC-Q239): Sortformer and DeepFilterNet are the only models of their kinds, and each has a stage.
        "Identify Speakers": .diarization,
        "Clean Audio": .enhance,
        "Isolate Vocals": .separate,   // SPEC-Q282
        "Remove Silence": .vad,   // SPEC-Q284
        "Vectorize Image": .vectorize,   // SPEC-Q285
        "Erase Object": .inpaint,   // SPEC-Q286
        "Colorize Image": .colorize,   // SPEC-Q287
        "Denoise Photo": .denoise,   // SPEC-Q288
        "Detect Objects": .detection,   // SPEC-Q290
        "Flatten Page": .dewarp,   // SPEC-Q291
        "Remove Background": .matte,   // SPEC-Q283
        // PF-9 (SPEC-Q252, owner ruling 2026-11-18): `Redact` is served by OpenAI Privacy Filter, the first `.redact`
        // catalog entry. `RealExecutor.runModel`'s `.redact` branch runs the registry stage for it.
        "Redact": .redact,
        // FA-6 (issue #13 decision 8, SPEC-Q261; owner ruling 2026-11-19): the `Align` row is served by the `.align`
        // kind. Its refName is `engines.asr.align`, and `engines.asr.` is already on `servedRefNamePrefixes` — so that
        // opt-in allow-list does not change, and `isServedByExecutor("Align")` is true. The language entry and the
        // Python reference runtime's engine live in catflow-mlx, not in this PR.
        "Align": .align,
        // SPEC-Q279 (GitHub issue #15 decision 9, owner ruling 2026-11-19): `Forecast` is served by `Chronos-2`, the first
        // and only `.forecast` catalog entry. `RealExecutor.runModel`'s `.forecast` branch builds `Chronos2Stage` directly
        // (it is not a registry stage), parses the row's settings through `ForecastRequest` and writes the decision-5
        // quantile table. The language entry and the Python reference runtime's engine live in catflow-mlx, not here.
        "Forecast": .forecast,
    ]

    /// Optional family constraints — filled only where a task genuinely needs one (a `.cat`
    /// row for `Transcribe` wants whisper/voxtral-family ASR, but every `.asr` catalog entry
    /// today already is one, so the table stays empty until a case names itself).
    private static let taskFamilies: [String: String] = [
        "Edit Image": "flux.2-klein-4b", "Instruct Edit": "flux.2-klein-4b",   // the only picture model here that takes a photo
        "Isolate Vocals": "htdemucs",   // SAM-Audio is `.separate` too, but it needs the sound described in words
    ]

    /// LY-6 (`RSI/DelegateLayaBacklog.md`, Phase LY-B) — a second, explicit capability table,
    /// alongside `taskKinds` rather than folded into it: Classify/Gate/Score's *usual* runner
    /// is still `.llm` (an LLM stage rendering the runtime-owned frame), but a `.decision`
    /// catalog entry — a non-generative decider like Laya 0.4B or CLM 8B — can **also** serve
    /// those same three tasks, with no LLM stage involved at all (`RealExecutor.runDecider`
    /// branches on `modelEntry.runnerKind == .decision` before ever building one — LY-7).
    /// Judge, Think, Decide, Generate and every other task have no entry here: a `.decision`
    /// model only ever appears in the three tasks it can actually answer. Documented the way
    /// DA-1 documented the six deciders' `taskKinds` entries: the table above is the reason a
    /// derived pool is non-empty for `.llm`; this one is the reason it's non-empty for
    /// `.decision` too, without changing what `.llm`-only tasks (Judge, Think, Decide) offer.
    private static let taskExtraKinds: [String: Set<RunnerKind>] = [
        "Classify": [.decision], "Gate": [.decision], "Score": [.decision],
        // MP6-W: LFM2.5-Audio is a `.voice` model that genuinely serves exactly these two tasks through
        // `LFMAudioSDK.makeStage` (`config.flowTask`): speech to text and text to speech. No other task lists `.voice`.
        "Transcribe": [.voice, .transcript], "Speak": [.voice, .voiceclone],   // .voiceclone: OmniVoice, non-commercial, on Speak only
        // MC2-6 (owner decision 10): TranslateGemma 4B is a `.translate` model that serves exactly the `Translate` row
        // (`RealExecutor`'s `.translate` branch builds its structured request). No other task lists `.translate`, so the
        // model stays out of Summarize, Draft, the deciders and every other LLM task's pool.
        "Translate": [.translate],
        // NuExtract3 is an `.extract` model that serves exactly this row (`ExtractRow`). It is not offered for Text to Table.
        "Extract Structured": [.extract],
    ]

    /// Families that serve fewer tasks than their runner kind does. Prompt Injection Guard answers one built-in question, so
    /// it is offered on `Gate` only, never on Classify or Score (owner ruling, Boo, 2026-12-23).
    private static let familyTasks: [String: Set<String>] = [
        InjectionGuardCheckpoint.family: ["Gate"],
    ]

    /// **SPEC-Q214** (`catflow-mlx/SPEC_QUESTIONS.md`) — a `.model`-class task that runs
    /// **without** a model when none is named. `Text to Table`'s deterministic fast path
    /// (`TableTool.parseDelimitedTable`, DA-6) inverts CSV a sibling `Table to Text` row
    /// produced, needing no model — every corpus occurrence names none. The task-level verdict
    /// stays `.available` (the fast path IS a runner), but the editor's row-level
    /// "needs a model" warning must not fire on a model-less row of one of these.
    ///
    /// A Swift-only allow-list for a Swift-only concern — the Python's `TaskDescriptor` has no
    /// such field and the reference has no availability notion at all, exactly like
    /// `servedRefNamePrefixes`. **Implementer's call, pending owner confirmation** (DA-6): the
    /// backlog offered a `TaskDescriptor.modelOptional` field as the alternative, which would
    /// invent catalog semantics; this set is the conservative reading.
    private static let modelOptionalTasks: Set<String> = ["Text to Table"]

    /// Whether `task` runs without a model when a row names none (SPEC-Q214).
    static func isModelOptional(_ task: String) -> Bool {
        modelOptionalTasks.contains(task)
    }

    /// The model-optional task names, sorted — for the DA-9 cross-site test that pins the
    /// editor warning, `FlowPreflight` and `RealExecutor` agreeing on a model-less row. A new
    /// entry here needs a fixture in `CatFlowModelOptionalConsistencyTests` or that test fails.
    static var modelOptionalTaskNames: [String] { modelOptionalTasks.sorted() }

    /// CFM-R14-FIX-2 — the refName prefixes `RealExecutor` genuinely serves. Availability must
    /// depend on **the executor having a path for the task**, not only on a model existing for
    /// its kind. A `.image`-kind model exists for `Inpaint`/the latent family, but
    /// no stage accepts what those rows hand it, so offering one would be a confidently wrong
    /// answer. `engines.diffusion.segment` was deliberately absent while hazard H2 / `CFM-R13-6`
    /// was the owner's to answer; it was **ruled option (1) 2026-08-27** (a headless default),
    /// so the prefix is served and `Segment` is offerable — CFM-R15-1. Kept as an explicit
    /// allow-list (not a denylist) so a newly ported task must opt in.
    private static let servedRefNamePrefixes: [String] = [
        "engines.llm.",          // plain LLM (Generate, Extract Structured, Text to Table)
        "engines.asr.",          // Transcribe (audio → text)
        "engines.tts.",          // Speak (text → audio)
        "engines.vlm.",          // Describe Image / OCR (image → text)
        "engines.embed.",        // Embed (text → vector)
        "engines.diffusion.generate_image",   // text → image
        "engines.diffusion.edit_image",       // Edit Image, Instruct Edit (photo + text → image) — `PhotoEditRow`
        "engines.diffusion.generate_video",   // text → video
        "engines.diffusion.generate_sound",   // text → music
        "engines.diffusion.segment",          // Segment (image → binary mask) — CFM-R15-1
        // BG-2 (RSI/DelegateBasicImageFlowsBacklog.md, owner ruling R1, 2026-10-10): the
        // SeedVR2 runner landed in SV-AM4/SV-AM-W (catalog entry, `SeedVR2Stage`, `SeedVR2SDK`
        // claim, Run UI, `CatalogBridge` "SeedVR2 3B", `seedvr2-3b.json`) but the prefix was
        // never added here, so `Upscale` had no derived pool and the editor called flow 64's
        // row 2 unrunnable. `RealExecutor.runModel`'s generic branch hands the row to the
        // registry stage, which is exactly `SeedVR2Stage` for this kind.
        "engines.diffusion.upscale",          // Upscale (image → larger image) — BG-2
        "engines.rerank.",       // Rerank ([text] + query → [text], reordered) — MoC-3-1
        // MC3-8 (owner decision 7): Depth Anything V2 Small is the first `.depth` model; the generic
        // image→image branch in `RealExecutor.runModel` hands the row to `DepthAnythingStage`.
        "engines.triposplat.reconstruct",
        "engines.trellis2.reconstruct",
        "engines.diffusion.estimate_depth",   // Estimate Depth (image → grayscale depth map) — MC3
        // ER-10: `RealExecutor.runModel` has a branch for the first (stage CSV → table); the generic audio → audio tail serves the second.
        "engines.diarize.identify_speakers",  // Identify Speakers (audio → table) — SPEC-Q238
        "engines.audio_clean.clean_audio",    // Clean Audio (audio → 48 kHz audio) — SPEC-Q239
        "engines.audio_separate.isolate_vocals",   // Isolate Vocals (song → the singing, 44.1 kHz stereo), SPEC-Q282: `IsolateVocalsRow`
        "engines.vad.remove_silence",   // Remove Silence (recording → only the speech), SPEC-Q284: `RemoveSilenceRow`
        "engines.svg.vectorize",   // Vectorize Image (picture → SVG file), SPEC-Q285: `VectorizeImageRow`
        "engines.colorize.colorize_image",   // Colorize Image (photo → the same photo with guessed colours), SPEC-Q287
        "engines.denoise.denoise_photo",   // Denoise Photo (photo → the same photo without its noise), SPEC-Q288
        DetectObjectsRow.refName,   // Detect Objects (photo → table of things and their places), SPEC-Q290
        "engines.dewarp.flatten_page",   // Flatten Page (photo of a curved page → the flat page), SPEC-Q291
        "engines.inpaint.erase_object",   // Erase Object (photo + mask → photo), SPEC-Q286: `EraseObjectRow`
        "engines.matte.remove_background",   // Remove Background (photo → the subject on a see-through background), SPEC-Q283
        // PF-9 (SPEC-Q252): the `Redact` row is served by `RealExecutor.runModel`'s `.redact` branch (the Privacy Filter
        // stage), which is the only implementer of `engines.redact.redact` in this runtime.
        "engines.redact.",                    // Redact (text → redacted text) — PF-9
        // SPEC-Q279 (issue #15 decision 9): the `Forecast` row is served by `RealExecutor.runModel`'s `.forecast` branch,
        // the only implementer of `engines.forecast.forecast` in this runtime.
        "engines.forecast.",                  // Forecast (table → forecast table) — SPEC-Q279
    ]

    /// Whether `RealExecutor` genuinely serves `task` (CFM-R14-FIX-2). A **frame-backed** task
    /// (refKind == .frame — Summarize, Rewrite, the deciders, …) is served: `runModel` renders
    /// the runtime-owned frame and runs the LLM stage on it. An engine task is served only when
    /// its refName matches a served prefix. Anything else has no executor path and therefore no
    /// derived pool, whatever the registry could claim.
    static func isServedByExecutor(_ task: String) -> Bool {
        guard let desc = TaskCatalog.get(task) else { return false }
        if desc.refKind == .frame { return true }
        return servedRefNamePrefixes.contains { desc.refName.hasPrefix($0) }
    }

    /// The `RunnerKind` a model task needs, or nil for a task with no model requirement.
    static func runnerKind(forTask task: String) -> RunnerKind? {
        taskKinds[task]
    }

    /// `models_for_task` — a task's usual model pool (display names), ported from
    /// `catalog/models.py::TASK_MODELS`. **Preference ordering only since CFM-R14-2** — the
    /// pool never filters; it orders the default seed. Candidates come from `derivedModels`.
    /// The seed table itself, for tests that must pin the **ruled order** (CF-8-FIX-1) rather than
    /// the derived pool — the pool also reflects the live catalog, so a table regression there would
    /// hide behind whichever models the catalog happens to hold.
    static func seededModels(forTask task: String) -> [String] {
        taskModels[task] ?? []
    }

    private static let taskModels: [String: [String]] = [
        // MP2-W (owner rulings V and AE, 2026-10-24): "Parakeet TDT 0.6B v3" appended **last** -- the seed
        // ("Whisper Tiny") does not move, and Parakeet is never the default.
        // MP3-W: "Qwen3-ASR 1.7B" appended **last** after Parakeet -- the seed does not move, never the default.
        "Transcribe": ["Whisper Tiny", "Whisper Small", "Whisper Large v3", "Voxtral Mini 4B Realtime",
                       "Parakeet TDT 0.6B v3", "Qwen3-ASR 1.7B", "LFM2.5-Audio 1.5B", MossTranscribeCheckpoint.display,
                       CohereTranscribeCheckpoint.display],
        // MC4-8 (issue #8, decision 7): "Qwen3-VL Embedding 2B" appended **last** to the `Embed` pool.
        // "BGE-M3" stays the seed and the default, and the pool stays text-only: image `Embed` needs a
        // language change (`list(text)` -> `list(text) | list(image)`) that is out of scope here.
        "Embed": ["BGE-M3", "Qwen3-VL Embedding 2B"],
        "Generate": llmModels + ["Inkling 2 Mini 2-bit"],
        "Summarize": llmModels,
        // MC2-6 (owner decision 10): "TranslateGemma 4B" appended **last** — the seed ("Ministral 3B") does not move.
        // It is the only `.translate` entry, so it is menu-reachable for Translate only (`taskExtraKinds`).
        "Translate": llmModels + ["TranslateGemma 4B"],
        "Answer": llmModels + ["Inkling 2 Mini 2-bit"],
        "Rewrite": llmModels,
        "Draft": llmModels,
        "Ask": llmModels,
        "Title": llmModels,
        "Critique": llmModels,
        "Verify": llmModels,
        "Revise": llmModels,
        "Merge": llmModels,
        // MP6-W: "LFM2.5-Audio 1.5B" appended **last** -- the seed ("Kokoro 82M") does not move, never the default.
        "Speak": ["Kokoro 82M", "Qwen3-TTS 1.7B", "Qwen3-TTS 0.6B", "LFM2.5-Audio 1.5B", "VoxCPM2 4-bit", OmniVoiceCheckpoint.display],
        "Rerank": ["BGE Reranker", "Qwen3 Reranker 0.6B", Qwen3VLRerankCheckpoint.display],
        // MC3-8: the one runnable model for the task; nothing else is appended behind it.
        "Reconstruct Splat": ["TripoSplat"],
        "Reconstruct Mesh": ["TRELLIS.2"],
        "Estimate Depth": ["Depth Anything V2 Small"],
        // ER-10: the one runnable model for each task; nothing else is appended behind it.
        "Identify Speakers": ["Sortformer 4spk v2.1"],
        "Clean Audio": ["DeepFilterNet 3"],
        "Isolate Vocals": [DemucsCheckpoint.display],
        "Remove Silence": [SileroVADCheckpoint.display],
        "Vectorize Image": [SVGCheckpoint.display],
        "Erase Object": [LaMaCheckpoint.display],
        "Colorize Image": [DDColorCheckpoint.display],
        "Denoise Photo": [SCUNetCheckpoint.display],
        "Detect Objects": [Florence2Checkpoint.display],
        "Flatten Page": [UVDocCheckpoint.display],
        "Remove Background": [BiRefNetCheckpoint.display],
        // FA-6 (issue #13 decision 8): the `Align` row's only model, so it is the default. Nothing else is appended
        // behind it (the aligner is in no other pool, and no other model serves `Align`).
        "Align": ["Qwen3 Aligner 0.6B"],
        "Text to Table": llmModels,
        // NX: "Ministral 3B" seeds a new row; NuExtract3 is appended last. Without a list here the seed was the catalog's first
        // LLM, Ternary-Bonsai-27B. Owner ruling (Boo, 2026-12-22), asked whether to change that to Ministral 3B, as
        // recommended: "for the question, go with your recommendation".
        "Extract Structured": llmModels + ["NuExtract3"],
        // LY-8 (RSI/DelegateLayaBacklog.md, 2026-09-27 gate D amendment, superseding LY-0's own
        // gate D "never the default"): Classify/Gate/Score had no pool entry before this —
        // `defaultModel(forTask:)` fell through to `derived.first?.displayName`, whichever LLM
        // happened to sort first in the catalog (coincidentally "Ministral 3B"). `"Laya 0.4B"`
        // is **prepended**, not appended, so it becomes these three tasks' real default; the
        // LLMs keep their existing relative order behind it. Every *other* existing gallery row
        // is unaffected (it names its model explicitly) — only a **new** row's seed changes.
        // CL-7 (RSI/DelegateCLMBacklog.md, gate D): `"CLM 8B"` is **appended**, after the LLMs —
        // it joins the pool but is never the default; `defaultModel(forTask:)` for all three
        // stays `"Laya 0.4B"`, unchanged by this addition.
        // CF-8 (RSI/DelegateClefBacklog.md, gate C1): `"Clef Flash"` is **appended last**, after
        // CLM — same discipline, the seed does not move; `defaultModel(forTask:)` for all three
        // stays `"Laya 0.4B"`.
        "Classify": ["Laya 0.4B"] + llmModels + ["CLM 8B", "Clef Flash", DeciderFlashCheckpoint.display],
        "Gate": ["Laya 0.4B"] + llmModels + ["CLM 8B", "Clef Flash", InjectionGuardCheckpoint.display, DeciderFlashCheckpoint.display],
        "Score": ["Laya 0.4B"] + llmModels + ["CLM 8B", "Clef Flash", DeciderFlashCheckpoint.display],
        // MoC-6-2 (RSI/DelegateMoCBacklog.md): appended last, same discipline as MoC-2-4 —
        // the seed ("LFM2-VL 1.6B") does not move.
        // MP1-W: "Gemma 4 E4B Vision" appended last again -- the seed does not move.
        "Describe Image": ["LFM2-VL 1.6B", "Gemma 3 4B", "Qwen3.5 9B Vision", "Gemma 4 E4B Vision", "Inkling 2 Mini VQA", "Qwen3.5 0.8B Vision"],
        // DA-7 (RSI/DelegateDeciderBacklog.md) — `GLM-OCR` **promoted to first**, the deliberate
        // opposite of MoC-2-4's "append last, seed unmoved". Decision C (do not promote, ruled
        // 2026-09-05) was amended on the evidence its own wording asked for: smoke 9b-S2b's
        // head-to-head agreement with PaddleOCR, smoke 81 on a real invoice/receipt scan, and
        // DA-8's finding that the two incumbents (`olmOCR-2 7B` lowercase-leading, `dots.ocr`
        // dotted-suffix) **cannot be written as a row model in either runtime** —
        // `splitModelSettings` routes both to settings. `GLM-OCR` parses. `defaultModel(forTask:)`
        // now seeds it (1.87 GB, MIT) for a new OCR row; gallery 22/30/55 name it explicitly.
        "OCR": ["GLM-OCR", "olmOCR-2 7B", "dots.ocr"],
        "Generate Image": ["Z-Image Turbo", "FLUX.2 Klein 4B"],
        "Edit Image": ["Z-Image Turbo", "FLUX.2 Klein 4B"],
        "Instruct Edit": ["FLUX.1 Kontext", "FLUX.2 Klein 4B"],
        "Inpaint": ["FLUX.1 Fill"],
        "Upscale": ["SeedVR2 3B"],
        "Generate Video": ["Wan2.1 1.3B"],
        "Animate": ["Wan2.1 14B"],
        // MC5-D (owner ruling, Boo, 2026-11-21): ACE-Step 1.5 is the DEFAULT for `Generate Sound` (first here: `defaultModel(forTask:)` returns the first pool entry that is runnable).
        // MusicGen stays in the pool and in the Model menu (it is cc-by-nc-4.0, non-commercial; its Run screen says so). Rows that name a model are unaffected.
        "Generate Sound": ["ACE-Step 1.5", "MusicGen"],
        "Segment": ["SAM Base"],
        "Init Latent": ["Z-Image Turbo", "FLUX.2 Klein 4B", "FLUX.1 Kontext", "FLUX.1 Fill"],
        "Encode Latent": ["Z-Image Turbo", "FLUX.2 Klein 4B", "FLUX.1 Kontext", "FLUX.1 Fill"],
        "Decode Latent": ["Z-Image Turbo", "FLUX.2 Klein 4B", "FLUX.1 Kontext", "FLUX.1 Fill"],
        "Denoise": ["Z-Image Turbo"],
        // PF-9 (SPEC-Q252, owner ruling 2026-11-18): "Privacy Filter" is the one `.redact` model, so it is the seed for the
        // new row. Appended last, same discipline as every other row added since MoC-2-4 — no existing pool moves.
        "Redact": ["Privacy Filter"],
        // SPEC-Q279 (issue #15 decision 9): "Chronos-2" is the one `.forecast` model, so it is the seed for the new row.
        // Appended last, same discipline as every other row added since MoC-2-4 — no existing pool moves.
        "Forecast": ["Chronos-2"],
    ]

    // MoC-2-4 (RSI/DelegateMoCBacklog.md): "Qwen3.5 9B" appended last, per Decision D as ruled
    // 2026-09-05 — reachable from every text row's Model menu, but `defaultModel(forTask:)`
    // walks this array in order and returns the first name that resolves, so appending (not
    // prepending) keeps today's seed ("Ministral 3B") unmoved. Do not reorder this array
    // without re-reading that ruling — moving a name toward the front changes what fourteen
    // task rows and three gallery flows actually run.
    private static let llmModels = ["Ministral 3B", "Llama 3.1 8B", "Qwen3 8B",
                                    "Qwen2.5 14B", "Ternary-Bonsai 4B", "Ternary-Bonsai 8B",
                                    "Qwen3.5 9B",
                                    // Q38-3 (RSI/DelegateQwen38Backlog.md): the 3-bit Qwen3.8 27B
                                    // card, appended **last** per rule 8 / MoC-2-4 D -- the seed
                                    // ("Ministral 3B") walks this array in order and must not move.
                                    "Qwen3.8 27B 3-bit",
                                    // Q38-6 (RSI/DelegateQwen38Backlog.md): the official 4-bit
                                    // card, appended after the 3-bit (rule 8) -- the seed does not move.
                                    "Qwen3.8 27B",
                                    // MM-W (RSI/backlog.md, MM-0 C ruled 2026-10-17): MiMo V2.6 9B,
                                    // appended **last** -- the seed ("Ministral 3B") must not move.
                                    "MiMo V2.6 9B",
                                    // MP1-W (RSI/DelegateModelPackBacklog.md, MP-0 E ruled 2026-10-21):
                                    // Gemma 4 E4B, appended **last** -- the seed ("Ministral 3B") must not move.
                                    "Gemma 4 E4B"]

    /// A task's model pool (display names) — preference ordering for the seed, nothing more.
    static func models(forTask task: String) -> [String] {
        taskModels[task] ?? []
    }

    /// AFM-1 — Phase AFM's system-model registry, keyed by task name, driven by the curated
    /// manifest's own `tasks` list (a policy file, not a hardcoded Swift array — MS-2 left
    /// this empty; the manifest is what fills it in). A **computed** property, not `static
    /// let`: readiness must reflect the current Apple Intelligence state, and a user who
    /// enables it mid-session should see the picker change on next render, not a value
    /// cached from launch. Empty on macOS < 26, when the manifest fails to load, or when its
    /// `kind` isn't `"system"` — "absent from the pool," never an error (AFM-1).
    private static var systemModels: [String: [SystemModelRef]] {
        guard let readiness = AppleFoundationAvailability.currentReadiness(),
              let manifest = CuratedManifest.load(manifestFile: "apple-foundation.json"),
              manifest.kind == "system" else { return [:] }
        let ref = SystemModelRef(id: manifest.id, displayName: manifest.display,
                                 readiness: readiness, resourceNote: "Built into macOS")
        let tasks = manifest.tasks ?? []
        return Dictionary(uniqueKeysWithValues: tasks.map { ($0, [ref]) })
    }

    /// RM-2 — Phase RM's provider-model registry, keyed by task name. Scanned from every
    /// bundled `kind: "provider"` manifest (`CuratedManifest.installedManifests()` — the
    /// same general bundle scan KEY-2 built for the Settings section, not a hardcoded
    /// filename list: a manifest RM-1/WS-1 adds gets picker rows for free, matching KEY-2's
    /// own "never a hardcoded list" reasoning). A **computed** property, not `static let` —
    /// `ProviderCredential.readiness` reads the Keychain, and a key pasted or removed
    /// mid-session must change the picker on next render, same reasoning as `systemModels`.
    private static var providerModels: [String: [ProviderModelRef]] {
        var byTask: [String: [ProviderModelRef]] = [:]
        for manifest in CuratedManifest.installedManifests() where manifest.kind == "provider" {
            let ref = ProviderModelRef(manifest: manifest,
                                       readiness: ProviderCredential.readiness(for: manifest))
            for task in TaskCatalog.expandTaskNames(manifest.tasks ?? []) {
                byTask[task, default: []].append(ref)
            }
        }
        return byTask
    }

    // SPEC-Q221, SPEC-Q225
    /// RM-FIX-1 (SPEC-Q221 corrects RM-4b's original `lanProviderDisplayNames` exemption —
    /// see the journal and `catflow-mlx/SPEC_QUESTIONS.md` Q221) — a provider-kind
    /// manifest's declared `egress` (`"lan"` | `"internet"` | `nil`), by display name.
    /// **Never exempts anything from E120** — every `.provider` row raises it regardless of
    /// egress (Q203 point 5: "both cases need the same flag"). `egress` only picks E120's
    /// wording ("leaves this machine" for `lan`, "leaves this building" otherwise), exactly
    /// the reference's own `_check_offdevice_flag`. Static, bundle-derived,
    /// registry-independent for the same reason `systemDisplayNames` is (SPEC-Q225):
    /// `FlowValidator.checkOffdeviceFlag`'s classification must work with no
    /// `FlowRegistry` (`checkFlow`'s only production callers never construct one —
    /// AFM-FOLLOWUP-3, journal `2026-259`), so this cannot depend on anything a real run
    /// would leave `nil`. Returns `nil` for a display with no known manifest (an unported
    /// provider named directly in a row's text) — the caller reads that as "internet"
    /// (the more disclosure-heavy wording), never silently the milder one.
    static func providerEgress(forDisplay display: String) -> String? {
        CuratedManifest.installedManifests()
            .first { $0.kind == "provider" && $0.display == display }?.egress
    }

    /// AFM-1 — every display name a `kind: "system"` manifest in the bundle names. **Static,
    /// never gated on `AppleFoundationAvailability.currentReadiness()`** — this is
    /// `isRemoteRow`'s classification question ("is this display structurally on-device,
    /// per the manifest"), not the picker's *availability* question ("can this Mac run it
    /// right now"). Those must not share a source: a flow authored on a Mac with Apple
    /// Intelligence on, then opened on one running macOS < 26 or with it off, still names an
    /// on-device model — `systemModels` above correctly reports it **absent from the pool**
    /// on that machine, but `isRemoteRow` must still say **not remote**, or a `.cat` shared
    /// between two Macs would classify differently depending on which one opened it.
    /// (Found the hard way: gating this on `currentReadiness()`, as the first AFM cut did,
    /// happened to work throughout Phase AFM only because this dev machine's real
    /// `SystemLanguageModel` reachability made the registry non-empty by coincidence; AFM-
    /// FOLLOWUP-1's deterministic-absent-by-default test seam exposed it immediately.)
    static var systemDisplayNames: Set<String> {
        guard let manifest = CuratedManifest.load(manifestFile: "apple-foundation.json"),
              manifest.kind == "system" else { return [] }
        return [manifest.display]
    }

    /// Same as `systemDisplayNames`, for Phase RM's provider registry — always empty until
    /// RM-1/RM-2 land.
    static var providerDisplayNames: Set<String> {
        Set(providerModels.values.flatMap { $0 }.map(\.displayName))
    }

    /// The system-model ref backing `display`, if the registry currently offers it —
    /// `CatalogBridge.resolve`'s fallback for a non-cataloged pick (AFM-1).
    static func systemModelRef(forDisplay display: String) -> SystemModelRef? {
        for refs in systemModels.values {
            if let match = refs.first(where: { $0.displayName == display }) { return match }
        }
        return nil
    }

    /// Same as `systemModelRef(forDisplay:)`, for Phase RM's provider registry.
    static func providerModelRef(forDisplay display: String) -> ProviderModelRef? {
        for refs in providerModels.values {
            if let match = refs.first(where: { $0.displayName == display }) { return match }
        }
        return nil
    }

    /// The derived pool for a model task — **the** candidates in this build. Filtered by the
    /// corrected `runnerKind` (never `modelType`), the registry's own claim answer, `ModelSupport`,
    /// **and the executor genuinely serving the task** (CFM-R14-FIX-2 — a model existing for a
    /// kind is not enough; the runtime must have a path for that task). This is the function the
    /// editor, the picker, and availability all read — "check and run can't drift" applied to
    /// the model side.
    ///
    /// MS-2: returns `[ModelSlot]`, not `[ModelEntry]` — the cataloged branch below is
    /// byte-for-byte the pre-MS filter, wrapped in `.cataloged`; `systemModels`/`providerModels`
    /// are appended after it and are empty today, so membership and order are unchanged until
    /// Phase AFM/RM populate them.
    static func derivedModels(for task: String,
                              catalog: [ModelEntry],
                              claimableModelIDs: Set<String>) -> [ModelSlot] {
        guard let kind = taskKinds[task], isServedByExecutor(task) else { return [] }
        let extraKinds = taskExtraKinds[task] ?? []
        let family = taskFamilies[task]?.lowercased()
        let cataloged: [ModelSlot] = catalog.filter { entry in
            guard entry.runnerKind == kind || extraKinds.contains(entry.runnerKind),
                  claimableModelIDs.contains(entry.id),
                  ModelSupport.unsupportedReason(for: entry) == nil else { return false }
            if let tasks = familyTasks[entry.family], !tasks.contains(task) { return false }
            if let family, !(entry.id + " " + entry.hfModelId).lowercased().contains(family) {
                return false
            }
            return true
        }.map { .cataloged($0) }
        let system = (systemModels[task] ?? []).map { ModelSlot.system($0) }
        let provider = (providerModels[task] ?? []).map { ModelSlot.provider($0) }
        return cataloged + system + provider
    }

    /// The display name a `.cat` should write for a derived model: the bridge display name
    /// when the model is a bridge candidate (what the Python's `.cat` files use), else the
    /// catalog's own `displayName` (CFM-R14-FIX-7: a **readable** name, not the raw id — the
    /// `models:` block then pins that name to the `hfModelId`, so display and id stay two
    /// different strings, exactly what the block exists for). A flow naming
    /// `Qwen3-VL-4B-Instruct` with `models: { Qwen3-VL-4B-Instruct = mlx-community/... }`
    /// reads like a flow; the raw id version read like a dump.
    static func displayName(for model: ModelEntry) -> String {
        CatalogBridge.entry(forCandidate: model.hfModelId, modelType: model.modelType)?.display ?? model.displayName
    }

    /// The default model for a model-class task — the **first pool-named derived candidate**
    /// (preference ordering over the derived set; CFM-R14-2). Nil = no runnable model exists.
    static func defaultModel(forTask task: String,
                             catalog: [ModelEntry],
                             claimableModelIDs: Set<String>) -> String? {
        let derived = derivedModels(for: task, catalog: catalog, claimableModelIDs: claimableModelIDs)
        for display in models(forTask: task) {
            if derived.contains(where: { $0.displayName == display }) { return display }
        }
        return derived.first?.displayName
    }
}
