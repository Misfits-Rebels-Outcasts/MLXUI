import CryptoKit
import Foundation

nonisolated struct PinnedComponent: Sendable {
    let repository: String
    let revision: String
    let path: String
    let bytes: Int64
    let sha256: String

    init(_ path: String, bytes: Int64, sha256: String,
         repository: String, revision: String) {
        self.repository = repository
        self.revision = revision
        self.path = path
        self.bytes = bytes
        self.sha256 = sha256
    }

    @concurrent func verify(at url: URL) async throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        var length: Int64 = 0
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
            length += Int64(chunk.count)
        }
        guard length == bytes, hash.finalize().hex == sha256 else {
            throw InstallError.downloadFailed("The checkpoint failed verification: " + path)
        }
    }
}


/// Decides which files of an HF repo to download for an install. Pure (no I/O) so it can be
/// unit-tested directly (see RSI/evals/eval-plan.md, gate G2). Used by
/// `InstallManager.resolveFiles`.
///
/// Covers these repo shapes:
/// - **standard** single (`model.safetensors`) or **sharded** (`model-*.safetensors` +
///   `model.safetensors.index.json`) weights, plus the usual config/tokenizer files;
/// - **component subfolders** that ship their own weights — Kokoro's `voices/`, Qwen3-TTS's
///   `speech_tokenizer/` — where the subfolder's `*.safetensors` (and any per-component
///   `config.json`/metadata it needs to load) must come down too, else the model fails at
///   run time (e.g. "Speech tokenizer not loaded" when `speech_tokenizer/` is missing);
/// - the **fallback**: when none of the standard weight names are present, take any
///   top-level `*.safetensors` so non-standard weight filenames still install.
enum ModelFileSelector {
    /// Small metadata files always included when present.
    static let metadataNames: Set<String> = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        // Some VLM processors (e.g. DeepSeek-OCR-2's `DeepseekVLV2Processor`) are loaded by
        // MLXVLM's factory from `processor_config.json` rather than `preprocessor_config.json`;
        // without it the load fails with `configurationFileError("processor_config.json", …)`.
        "processor_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        // SentencePiece model — some runners read the raw `.model` directly rather than via a
        // fast tokenizer.json (e.g. mlx-audio's MossTTS-Nano TTS and CohereTranscribe ASR).
        // Also shipped alongside tokenizer.json by many LLM/VLM repos; harmless when unused.
        "tokenizer.model",
        // FireRedASR2's word dictionary — its tokenizer loads `dict.txt` from the model root.
        "dict.txt",
        // Mistral "tekken" tokenizer — Voxtral (and other Mistral repos) ship the whole
        // tokenizer as `tekken.json` instead of tokenizer.json; the runner reads it directly
        // and fails with "tekken.json not found" if it's absent.
        "tekken.json",
        // Chat template — many models (e.g. Qwen3-VL) ship it as a separate file rather than
        // embedding it in tokenizer_config.json. Without it the tokenizer can't apply the chat
        // template → no vision/image placeholders → run fails (journal/2026-38).
        "chat_template.json",
        "chat_template.jinja",
        // FLUX.1-family T5 tokenizer ships as `tokenizer_2/spiece.model` (raw SentencePiece,
        // no fast tokenizer.json). Without it the T5 text encoder can't tokenize → the diffusion
        // pipeline can't build conditioning (AM3, journal/2026-67).
        "spiece.model",
        // SDXL-Turbo's scheduler ships as `scheduler/scheduler_config.json` — a JSON-only
        // component with no `.safetensors` of its own, so the dir wouldn't qualify as a
        // component without this (SD-DL1). The engine parses `alphas_cumprod` from it.
        "scheduler_config.json",
        // MusicGen splits the T5-base text encoder's config out of the main `config.json`
        // (MG-DL1). The engine builds the T5 encoder from it; without it the encoder's
        // dimensions default to the wrong T5 variant.
        "t5_config.json",
        // Laya's decision head config: `head_layers`, `max_len`, `head_max_len`, `act_costs`
        // and the per-question-type calibration temperatures (LY-3). Without it LayaEngine
        // (LY-4) has no head weights to load and no calibration to apply.
        "rl_agent_config.json",
        // Clef's joint schema head config — `hidden_size 4096`, `width 1024`, `routing_layers 2`,
        // `layers 4`, `heads 16`, `feedforward 4096` (CF-1 item 1). It is the only file that states
        // the head's dimensions, and it sits beside `joint_head.safetensors`, which is *not* the
        // backbone's weights — so without this entry the install would fetch neither the head nor
        // its dimensions and `ClefHead` could not be built (CF-4, readme T1, CF-A0 #5).
        "joint_head_config.json",
        // OpenAI Privacy Filter's default operating point (PF-2 / Trap 9): the Viterbi decoder's
        // calibration biases, a small JSON file at the repo root next to config.json. The loader
        // fails with a plain sentence without it, so the install must fetch it.
        "viterbi_calibration.json",
    ]

    /// A second HF repo whose files must be bundled into an install, keyed by the catalog
    /// `hfModelId`. Some models ship only part of their weights in their own repo; the rest
    /// lives in a companion repo. Bundling (rather than a runtime fetch) keeps the MLX-first
    /// A2 pattern — the runtime loads only files `InstallManager` already downloaded.
    ///
    /// **`subfolder`** is where the companion's files land inside the installed model folder, so each engine's
    /// load path finds them by name (MC1-3 generalised this from the hard-coded `encodec/`).
    ///
    /// MG-DL1 decision (backlog step 3): `jasonvassallo/mlx-musicgen-small` ships the decoder
    /// and T5 encoder but **no EnCodec weights**; the 32 kHz / 4-codebook codec lives in its
    /// own mlx-community repo (the same one the mlx-examples Python reference hardcodes).
    /// Its files land under `encodec/` in the installed model dir.
    ///
    /// MC1: `mlx-community/sam-audio-base` ships no text encoder, and `SAMAudio` would otherwise download
    /// `t5-base` itself on the first run (`T5TextEncoder.resolveModelFolder` calls `HubApi().snapshot` when the
    /// config's `text_encoder.name` is not a path). `google-t5/t5-base` (Apache-2.0) lands in `t5/`, and
    /// `SAMAudioEngine.load` points the config at that folder.
    ///
    /// KG-1 (R34, `RSI/DelegateKokoroG2PBacklog.md`): a model may have **several** companions, so the lookup returns a list.
    /// Kokoro's English G2P files (`beshkenadze/kitten-tts-g2p`, 4 files, 8.7 MB) land in `g2p/`; they are fetched here, at
    /// install time, and never at run time (the package otherwise asks huggingface.co on every text chunk).
    struct CompanionRepo: Equatable, Sendable {
        let repository: String
        /// Destination inside the installed model folder, with a trailing slash.
        let subfolder: String
        /// Exactly these files, by name, instead of whatever `filesToDownload` selects. For a repo whose files the selector's
        /// vocabulary does not know (`us_bart_config.json`, `us_gold.json`, ...). Every name must exist in the repo or the
        /// install fails by name -- never a partial companion. `nil` = the selector decides (MusicGen, SAM-Audio).
        var only: [String]? = nil
    }

    /// Pinned snapshots with file checksums take precedence over filename inference.
    static func pinnedComponents(for modelID: String) -> [PinnedComponent]? {
        switch modelID {
        case TripoSplatCheckpoint.repository: return TripoSplatCheckpoint.components
        case InklingEngine.repository: return InklingCheckpoint.components
        case Qwen35VisionCheckpoint.repository: return Qwen35VisionCheckpoint.components
        case NuExtractCheckpoint.repository: return NuExtractCheckpoint.components
        case VoxCPM2Checkpoint.repository: return VoxCPM2Checkpoint.components
        case Trellis2Checkpoint.repository: return Trellis2Checkpoint.components
        case InjectionGuardCheckpoint.repository: return InjectionGuardCheckpoint.components
        case OmniVoiceCheckpoint.repository: return OmniVoiceCheckpoint.components
        case SileroVADCheckpoint.repository: return SileroVADCheckpoint.components
        case BiRefNetCheckpoint.repository: return BiRefNetCheckpoint.components
        case RealESRGANCheckpoint.repository: return RealESRGANCheckpoint.components
        case SVGCheckpoint.repository: return SVGCheckpoint.components
        case DemucsCheckpoint.repository: return DemucsCheckpoint.components
        case LaMaCheckpoint.repository: return LaMaCheckpoint.components
        case DDColorCheckpoint.repository: return DDColorCheckpoint.components
        case SCUNetCheckpoint.repository: return SCUNetCheckpoint.components
        case Florence2Checkpoint.repository: return Florence2Checkpoint.components
        case UVDocCheckpoint.repository: return UVDocCheckpoint.components
        case GraniteDoclingCheckpoint.repository: return GraniteDoclingCheckpoint.components
        case MossTranscribeCheckpoint.repository: return MossTranscribeCheckpoint.components
        case CohereTranscribeCheckpoint.repository: return CohereTranscribeCheckpoint.components
        case FaraCheckpoint.repository: return FaraCheckpoint.components
        case Qwen3VLRerankCheckpoint.repository: return Qwen3VLRerankCheckpoint.components
        case DeciderFlashCheckpoint.repository: return DeciderFlashCheckpoint.components
        default: return nil
        }
    }

    static func validatePinnedLayout(_ components: [PinnedComponent], in directory: URL) throws {
        for component in components {
            let file = directory.appendingPathComponent(component.path)
            let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard size == Int(component.bytes) else {
                throw InstallError.downloadFailed("Missing or incomplete checkpoint: " + component.path)
            }
        }
    }

    static func bundledNotices(for modelID: String) -> [String] {
        switch modelID {
        case TripoSplatCheckpoint.repository: return ["TripoSplat", "DINOv3", "BiRefNet", "FLUX2"]
        case Trellis2Checkpoint.repository: return ["TRELLIS2", "DINOv3", "BiRefNet"]
        default: return []
        }
    }

    static func companionRepos(for hfModelId: String) -> [CompanionRepo] {
        switch hfModelId {
        case "jasonvassallo/mlx-musicgen-small":
            return [CompanionRepo(repository: "mlx-community/encodec-32khz-float32", subfolder: "encodec/")]
        case "mlx-community/sam-audio-base":
            return [CompanionRepo(repository: "google-t5/t5-base", subfolder: "t5/")]
        case "mlx-community/Kokoro-82M-bf16":
            return [CompanionRepo(repository: kokoroG2PRepository, subfolder: kokoroG2PSubfolder, only: kokoroG2PFiles)]
        default:
            return []
        }
    }

    /// Kokoro's English G2P companion (KG-1). The runtime copies these into the package's cache folder (KG-2); it never fetches them.
    static let kokoroG2PRepository = "beshkenadze/kitten-tts-g2p"
    static let kokoroG2PSubfolder = "g2p/"
    static let kokoroG2PFiles = ["us_bart.safetensors", "us_bart_config.json", "us_gold.json", "us_silver.json"]

    /// True when `l` (a lowercased `X.safetensors`) has an `X.fp16.safetensors` sibling —
    /// the repo ships the same weights in both fp32 and fp16 (e.g. stabilityai/sdxl-turbo's
    /// `unet/diffusion_pytorch_model[.fp16].safetensors`). The runtime loads the fp16 build
    /// (MLX reads it natively), so the fp32 twin is redundant — downloading it wastes ~15 GB
    /// and the engine would load both into memory. Kept inside the selector so the engine never
    /// has to dedupe weight files (SD-DL1).
    static func isFp16PreferredAway(_ l: String, _ lower: Set<String>) -> Bool {
        guard l.hasSuffix(".safetensors"), !l.contains(".fp16.") else { return false }
        let base = String(l.dropLast(".safetensors".count))
        return lower.contains(base + ".fp16.safetensors")
    }

    /// MC5-3b (R7): repo folders left out of one catalog entry's install, keyed by `hfModelId`. ACE-Step 1.5's repo carries
    /// the optional 1.7B planner LM under `acestep-5Hz-lm-1.7B/` (3.76 GB, not used in v1), which would otherwise download
    /// because it is a weight-bearing component folder. Every other repo returns `[]`, so nothing else changes.
    static func excludedFolders(for hfModelId: String) -> [String] {
        switch hfModelId {
        case "ACE-Step/Ace-Step1.5":
            return ["acestep-5Hz-lm-1.7B/"]
        default:
            return []
        }
    }

    /// The per-model entry point: drops the model's excluded folders, then selects as `filesToDownload(siblings:)` does.
    static func filesToDownload(siblings: [String], forModel hfModelId: String) -> [String] {
        let excluded = excludedFolders(for: hfModelId).map { $0.lowercased() }
        guard !excluded.isEmpty else { return filesToDownload(siblings: siblings) }
        return filesToDownload(siblings: siblings.filter { name in
            let l = name.lowercased()
            return !excluded.contains { l.hasPrefix($0) }
        })
    }

    /// Returns the subset of `siblings` (repo-relative filenames) to download.
    static func filesToDownload(siblings: [String]) -> [String] {
        let lower = Set(siblings.map { $0.lowercased() })
        let hasIndex = lower.contains("model.safetensors.index.json")
        let hasSingleModel = lower.contains("model.safetensors")
        let hasStandardWeights = hasIndex || hasSingleModel
        // A `model_index.json` marks a diffusers-layout repo (component subdirs carry the
        // weights). SDXL-Turbo also ships redundant root full checkpoints
        // (`sd_xl_turbo_1.0*.safetensors`) that duplicate every component — suppress the
        // top-level fallback so they don't download (SD-DL1). Only repos without
        // `model_index.json` (e.g. Kokoro's `kokoro-v1_0.safetensors`) keep the fallback.
        let hasDiffusersLayout = lower.contains("model_index.json")

        // Trap 9 (PF-2): a subfolder holding an upstream project's **alternate packaging** is not a
        // component. `openai/privacy-filter` ships `original/model.safetensors` (the `opf` repo's own
        // layout) beside the transformers `model.safetensors`; the app loads only the top-level weights,
        // so the 2.8 GB duplicate must not download. Only when the repo has its own standard top-level
        // weights — a repo whose only weights live under `original/` keeps the component behaviour
        // below, unchanged.
        let alternatePackagingDirs: Set<String> = hasStandardWeights ? ["original/"] : []

        // Subfolders that ship model weights (e.g. `speech_tokenizer/`, `voices/`) OR tokenizer
        // assets (`tokenizer/`, `tokenizer_2/`). A component whose weights don't download fails
        // when the model loads it, so we pull every `*.safetensors` under such a folder plus the
        // metadata it needs (its own `config.json` etc.). A subfolder is a component if it holds
        // a `.safetensors` **or** a recognized metadata file — FLUX's `tokenizer_2/` has only
        // `spiece.model` + tokenizer configs (no weights), and must still come down or the T5
        // encoder can't tokenize (AM3). Keyed by the lowercased directory prefix incl. trailing "/".
        let componentDirs: Set<String> = Set(lower.compactMap { l in
            guard let slash = l.lastIndex(of: "/") else { return nil }
            let basename = String(l[l.index(after: slash)...])
            if l.hasSuffix(".safetensors") || metadataNames.contains(basename) {
                return String(l[...slash])
            }
            return nil
        })

        return siblings.filter { name in
            let l = name.lowercased()

            // Skip docs, scripts, samples, and the `.pt` voice duplicates Kokoro ships.
            if l.hasSuffix(".gitattributes") || l.hasSuffix(".md") || l.hasSuffix(".py")
                || l.hasSuffix(".ipynb") || l.hasSuffix(".onnx") || l.hasSuffix(".pt")
                || l.hasSuffix(".wav") || l.hasPrefix("samples/") {
                return false
            }

            // fp16 twin present → drop the fp32 original (the runtime loads fp16 only).
            if isFp16PreferredAway(l, lower) { return false }

            if metadataNames.contains(l) { return true }

            // Files inside a weight-bearing subfolder: its `*.safetensors`, plus the metadata
            // it needs to load (matched by basename, e.g. `speech_tokenizer/config.json`). An
            // alternate-packaging folder (`original/`, Trap 9) is never one of them.
            if let slash = l.lastIndex(of: "/") {
                let dir = String(l[...slash])
                if alternatePackagingDirs.contains(dir) { return false }
                if componentDirs.contains(dir) {
                    if l.hasSuffix(".safetensors") { return true }
                    if metadataNames.contains(String(l[l.index(after: slash)...])) { return true }
                }
            }

            // Standard single / sharded weights.
            if hasSingleModel && l == "model.safetensors" { return true }
            if hasIndex && l == "model.safetensors.index.json" { return true }
            if hasIndex && l.hasPrefix("model-") && l.hasSuffix(".safetensors") { return true }

            // Clef's joint schema head — a top-level `.safetensors` that is not the backbone's
            // weights and ships *beside* a standard sharded checkpoint. Both other branches miss it:
            // it matches no standard weight name, and the fallback below is suppressed precisely
            // because the repo *has* standard weights. Without this line the install takes 9 of the
            // 11 required files (CF-1 item 5, readme T1) and the engine fails at load.
            //
            // **Exact name on purpose** (CF-A0 #5): a general "top-level `X.safetensors` whose
            // `X_config.json` sibling exists" rule would silently pull unrelated root checkpoints
            // (SDXL-Turbo's redundant `sd_xl_turbo_1.0*.safetensors`, Wan's VAE) into installs whose
            // runtime never loads them, and would need a regression story for every repo shape.
            if hasStandardWeights && l == "joint_head.safetensors" { return true }

            // Fallback: non-standard top-level weight name (e.g. kokoro-v1_0.safetensors,
            // Wan2.1_VAE.pth). Covers .safetensors and .pth (PyTorch checkpoint — some repos
            // such as Wan-AI/Wan2.1-T2V-1.3B ship weights as .pth; MLX loads them natively).
            // Suppressed for diffusers repos — their components carry the weights and the
            // root files are redundant full checkpoints.
            if !hasStandardWeights && !hasDiffusersLayout && !l.contains("/")
                && (l.hasSuffix(".safetensors") || l.hasSuffix(".pth")) { return true }

            return false
        }
    }
}
