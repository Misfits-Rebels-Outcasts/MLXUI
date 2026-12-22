import Testing
@testable import MLXUIKit

/// Covers `ModelFileSelector.filesToDownload` (backlog K1b-1): which repo files an install
/// fetches. Guards that the Kokoro additions (voices/, non-standard weights) work AND that
/// standard single/sharded model installs are unchanged.
struct ModelFileSelectorTests {
    private func selected(_ siblings: [String]) -> Set<String> {
        Set(ModelFileSelector.filesToDownload(siblings: siblings))
    }

    @Test func standardSingleWeightRepoUnchanged() {
        let out = selected([
            "config.json", "tokenizer.json", "model.safetensors", "README.md", ".gitattributes",
        ])
        #expect(out == ["config.json", "tokenizer.json", "model.safetensors"])
    }

    @Test func shardedWeightsIncludeShardsAndIndex() {
        let out = selected([
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ])
        #expect(out == [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ])
    }

    @Test func strayTopLevelSafetensorsExcludedWhenStandardWeightsPresent() {
        // `model.safetensors` is present, so the non-standard fallback must NOT pull `extra`.
        let out = selected(["config.json", "model.safetensors", "extra.safetensors"])
        #expect(!out.contains("extra.safetensors"))
        #expect(out.contains("model.safetensors"))
    }

    @Test func kokoroRepoIncludesWeightsAndVoicesOnly() {
        let out = selected([
            "config.json",
            "kokoro-v1_0.safetensors",
            "voices/af_heart.safetensors",
            "voices/am_adam.safetensors",
            "voices/af_heart.pt",          // duplicate format — skip
            "samples/demo.wav",            // sample — skip
            "VOICES.md",                   // doc — skip
        ])
        #expect(out == [
            "config.json",
            "kokoro-v1_0.safetensors",
            "voices/af_heart.safetensors",
            "voices/am_adam.safetensors",
        ])
    }

    @Test func qwen3TTSIncludesSpeechTokenizerSubfolder() {
        // Qwen3-TTS ships a `speech_tokenizer/` component (weights + its own config). Without
        // it the model loads but throws "Speech tokenizer not loaded" at generate time.
        let out = selected([
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "speech_tokenizer/config.json",
            "speech_tokenizer/model.safetensors",
            "README.md",
        ])
        #expect(out == [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "speech_tokenizer/config.json",
            "speech_tokenizer/model.safetensors",
        ])
    }

    @Test func voxtralIncludesTekkenTokenizer() {
        // Voxtral ships its tokenizer as `tekken.json` (Mistral tekken format); the runner
        // reads it directly and fails with "tekken.json not found" if it's not downloaded.
        let out = selected([
            "config.json", "tekken.json", "model.safetensors", "README.md",
        ])
        #expect(out.contains("tekken.json"))
        #expect(out == ["config.json", "tekken.json", "model.safetensors"])
    }

    @Test func includesSentencePieceAndDictTokenizers() {
        // Runners that read raw tokenizer assets: SentencePiece `tokenizer.model` (MossTTS-Nano,
        // CohereTranscribe) and FireRedASR2's `dict.txt`. Both must download or the model can't
        // build its tokenizer at run time.
        let out = selected([
            "config.json", "tokenizer.model", "dict.txt", "model.safetensors", "README.md",
        ])
        #expect(out.contains("tokenizer.model"))
        #expect(out.contains("dict.txt"))
    }

    @Test func skipsDocsScriptsAndPtFiles() {
        let out = selected(["README.md", "convert.py", "notes.ipynb", "voice.pt", "config.json"])
        #expect(out == ["config.json"])
    }

    @Test func includesSeparateChatTemplate() {
        // Qwen3-VL etc. ship the chat template as its own file — must be downloaded, else the
        // tokenizer can't apply it (journal/2026-38).
        let out = selected([
            "config.json", "tokenizer.json", "tokenizer_config.json",
            "chat_template.json", "model.safetensors",
        ])
        #expect(out.contains("chat_template.json"))
    }

    @Test func sdxlTurboRepoIncludesComponentsOnly() {
        // SD-DL1 — `stabilityai/sdxl-turbo` (diffusers layout). Every component subdir must
        // download its **fp16** weights (the fp32 twin is redundant — the engine loads fp16),
        // both tokenizers, and the JSON-only `scheduler/scheduler_config.json`. The root
        // full checkpoints and docs/scripts must NOT come down.
        let out = selected([
            "model_index.json",
            "README.md",
            "convert.py",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.safetensors",
            "text_encoder_2/model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.fp16.safetensors",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer_2/vocab.json",
            "tokenizer_2/merges.txt",
            "tokenizer_2/tokenizer_config.json",
            "tokenizer_2/special_tokens_map.json",
            "scheduler/scheduler_config.json",
            "sd_xl_turbo_1.0.safetensors",
            "sd_xl_turbo_1.0_fp16.safetensors",
        ])
        // fp16 component weights included…
        #expect(out.contains("unet/diffusion_pytorch_model.fp16.safetensors"))
        #expect(out.contains("text_encoder/model.fp16.safetensors"))
        #expect(out.contains("text_encoder_2/model.fp16.safetensors"))
        #expect(out.contains("vae/diffusion_pytorch_model.fp16.safetensors"))
        // …their fp32 twins excluded…
        #expect(!out.contains("unet/diffusion_pytorch_model.safetensors"))
        #expect(!out.contains("text_encoder/model.safetensors"))
        #expect(!out.contains("text_encoder_2/model.safetensors"))
        #expect(!out.contains("vae/diffusion_pytorch_model.safetensors"))
        // tokenizers + scheduler metadata included…
        #expect(out.contains("tokenizer/vocab.json"))
        #expect(out.contains("tokenizer/merges.txt"))
        #expect(out.contains("tokenizer_2/vocab.json"))
        #expect(out.contains("tokenizer_2/merges.txt"))
        #expect(out.contains("scheduler/scheduler_config.json"))
        // …and the redundant root full checkpoints + docs excluded.
        #expect(!out.contains("sd_xl_turbo_1.0.safetensors"))
        #expect(!out.contains("sd_xl_turbo_1.0_fp16.safetensors"))
        #expect(!out.contains("README.md"))
        #expect(!out.contains("convert.py"))
    }

    @Test func fp16TwinPreferenceDropsFp32Original() {
        // The fp16-preference rule on its own: when a dir ships `X.safetensors` + the
        // `X.fp16.safetensors` twin, only the fp16 file is selected.
        let out = selected([
            "unet/weights.safetensors",
            "unet/weights.fp16.safetensors",
            "config.json",
        ])
        #expect(out == ["unet/weights.fp16.safetensors", "config.json"])
    }

    @Test func diffusersLayoutSuppressesRootFallback() {
        // A diffusers repo must not hit the top-level single-file fallback — its root
        // `.safetensors` are full checkpoints duplicating the components. Kokoro-style repos
        // (no model_index.json) keep the fallback (covered by kokoroRepoIncludesWeightsAndVoicesOnly).
        let out = selected([
            "model_index.json",
            "config.json",
            "sd_xl_turbo_1.0_fp16.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
        ])
        #expect(!out.contains("sd_xl_turbo_1.0_fp16.safetensors"))
        #expect(out.contains("unet/diffusion_pytorch_model.fp16.safetensors"))
    }

    @Test func musicgenRepoIncludesDecoderT5AndTokenizers() {
        // MG-DL1 — `jasonvassallo/mlx-musicgen-small` ships the decoder + T5 as two
        // non-standard top-level safetensors (both must download), the split-out
        // `t5_config.json` (new metadata name), the fast tokenizer, and configs. Docs,
        // licences and the SPM-less repo must NOT pull `spiece.model` (none ships).
        let out = selected([
            ".gitattributes",
            "LICENSE",
            "LICENSE.t5-apache-2.0",
            "NOTICE",
            "README.md",
            "config.json",
            "decoder.safetensors",
            "t5.safetensors",
            "t5_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ])
        #expect(out.contains("decoder.safetensors"))
        #expect(out.contains("t5.safetensors"))
        #expect(out.contains("config.json"))
        #expect(out.contains("t5_config.json"))
        #expect(out.contains("tokenizer.json"))
        #expect(out.contains("tokenizer_config.json"))
        // Docs / licence / VCS files excluded.
        #expect(!out.contains("README.md"))
        #expect(!out.contains("LICENSE"))
        #expect(!out.contains(".gitattributes"))
    }

    @Test func musicgenBundlesCompanionEncodecRepo() {
        // MG-DL1 decision — the jasonvassallo repo has no EnCodec weights; the installer
        // bundles the mlx-community EnCodec repo so the engine loads only installed files.
        #expect(ModelFileSelector.companionRepos(for: "jasonvassallo/mlx-musicgen-small")
                == [ModelFileSelector.CompanionRepo(repository: "mlx-community/encodec-32khz-float32", subfolder: "encodec/")])
        // KG-1: Kokoro now has one companion, the English G2P repo (see `KokoroG2PInstallTests`).
        #expect(ModelFileSelector.companionRepos(for: "mlx-community/Kokoro-82M-bf16").map(\.repository) == ["beshkenadze/kitten-tts-g2p"])
    }

    @Test func wan21RepoDownloadsAllThreeWeightFiles() {
        // WAN-AM3: Wan-AI/Wan2.1-T2V-1.3B ships three top-level weight files — a .safetensors
        // DiT, a .pth VAE, and a .pth T5 encoder — plus tokenizer JSON files under
        // google/umt5-xxl/. All weight files must be selected; assets/ images must be excluded.
        let siblings = [
            ".gitattributes",
            "LICENSE.txt",
            "README.md",
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/special_tokens_map.json",
            "google/umt5-xxl/spiece.model",
            "google/umt5-xxl/tokenizer.json",
            "google/umt5-xxl/tokenizer_config.json",
            "assets/logo.png",
            "assets/video_dit_arch.jpg",
            "examples/i2v_input.JPG",
        ]
        let out = selected(siblings)
        // All three weight files selected.
        #expect(out.contains("diffusion_pytorch_model.safetensors"))
        #expect(out.contains("Wan2.1_VAE.pth"))
        #expect(out.contains("models_t5_umt5-xxl-enc-bf16.pth"))
        // Config and tokenizer files selected.
        #expect(out.contains("config.json"))
        #expect(out.contains("google/umt5-xxl/tokenizer.json"))
        #expect(out.contains("google/umt5-xxl/tokenizer_config.json"))
        #expect(out.contains("google/umt5-xxl/special_tokens_map.json"))
        #expect(out.contains("google/umt5-xxl/spiece.model"))
        // Docs, assets, and examples excluded.
        #expect(!out.contains("README.md"))
        #expect(!out.contains("LICENSE.txt"))
        #expect(!out.contains(".gitattributes"))
        #expect(!out.contains("assets/logo.png"))
        #expect(!out.contains("examples/i2v_input.JPG"))
    }

    @Test func pthExcludedWhenStandardWeightsPresent() {
        // A .pth file must NOT be pulled in when a standard model.safetensors is present —
        // it may be a legacy or test checkpoint, not required at runtime.
        let out = selected(["config.json", "model.safetensors", "old_weights.pth"])
        #expect(out.contains("model.safetensors"))
        #expect(!out.contains("old_weights.pth"))
    }

    @Test func sam3DownloadsWeightsAndProcessorConfig() {
        // SA-AM3: mlx-community/sam3-4bit ships model.safetensors + config.json +
        // processor_config.json + tokenizer files. All are covered by existing
        // metadataNames / standard single-weight paths — no new selectors needed.
        let out = selected([
            "model.safetensors",
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "README.md",
            ".gitattributes",
        ])
        #expect(out.contains("model.safetensors"))
        #expect(out.contains("config.json"))
        #expect(out.contains("processor_config.json"))
        #expect(out.contains("tokenizer.json"))
        #expect(out.contains("tokenizer_config.json"))
        #expect(!out.contains("README.md"))
        #expect(!out.contains(".gitattributes"))
    }

    @Test func seedvr2RepoDownloadsAllRequiredFiles() {
        // SV-AM3: mlx-community/SeedVR2-3B-mlx-int8 ships three top-level non-standard
        // weight files (transformer, vae, pos_emb) plus config.json. No standard
        // model.safetensors → the fallback path selects all top-level *.safetensors.
        let out = selected([
            "transformer.safetensors",
            "vae.safetensors",
            "pos_emb.safetensors",
            "config.json",
            "README.md",
            ".gitattributes",
        ])
        #expect(out.contains("transformer.safetensors"))
        #expect(out.contains("vae.safetensors"))
        #expect(out.contains("pos_emb.safetensors"))
        #expect(out.contains("config.json"))
        #expect(!out.contains("README.md"))
        #expect(!out.contains(".gitattributes"))
    }

    @Test func clmRepoDownloadsTenFilesNotNine() {
        // CL-3 — §0 of DelegateCLMBacklog.md said the repo root has no config.json and
        // expected exactly 9 files. Live listing fetched 2026-09-28 from
        // https://huggingface.co/api/models/RealityCat/CLM-v0.1-8B-MLX-8bit (28 files, not
        // the 27 §0 counted) now has a root config.json — the repo was pushed to after CL-0
        // was written (see CL-2 journal's sha-drift note, 2026-338). The real selector picks
        // it up via the existing bare "config.json" in `metadataNames`
        // (ModelFileSelector.swift:19) — no code change, per CL-3's "no selector change
        // expected". Owner ruling 2026-09-28: the extra root config.json is harmless bycatch
        // (CL-4b's plan loads the encoder from `<model>/encoder/config.json` explicitly and
        // never reads root config.json) — accepted, 10 is the correct expected count.
        let out = selected([
            ".gitattributes", "LICENSE", "NOTICE", "README.md", "clm_mlx.json",
            "clm_mlx/__init__.py",
            "clm_mlx/__pycache__/__init__.cpython-313.pyc",
            "clm_mlx/__pycache__/encoder.cpython-313.pyc",
            "clm_mlx/__pycache__/engine.cpython-313.pyc",
            "clm_mlx/__pycache__/heads.cpython-313.pyc",
            "clm_mlx/__pycache__/schema.cpython-313.pyc",
            "clm_mlx/encoder.py", "clm_mlx/engine.py", "clm_mlx/heads.py", "clm_mlx/schema.py",
            "config.json",
            "encoder/chat_template.jinja", "encoder/clm_source.json", "encoder/config.json",
            "encoder/generation_config.json",
            "encoder/model-00001-of-00002.safetensors", "encoder/model-00002-of-00002.safetensors",
            "encoder/model.safetensors.index.json",
            "encoder/tokenizer.json", "encoder/tokenizer_config.json",
            "heads/CLM_v0.1-8B.safetensors", "heads/config.json",
            "parity.json",
        ])
        #expect(out == [
            "config.json",
            "encoder/config.json",
            "encoder/generation_config.json",
            "encoder/chat_template.jinja",
            "encoder/model-00001-of-00002.safetensors",
            "encoder/model-00002-of-00002.safetensors",
            "encoder/tokenizer.json",
            "encoder/tokenizer_config.json",
            "heads/config.json",
            "heads/CLM_v0.1-8B.safetensors",
        ])
    }

    @Test func layaRepoDownloadsExactlyFiveFiles() {
        // LY-3: aac6fef/laya-mlx's real sibling listing (fetched live from the HF API
        // 2026-09-24, see the LY-3 journal) — 11 real files plus .gitattributes. Only the
        // encoder weights, the decision-head config, and the tokenizer subfolder are needed
        // at run time; mlx_config.json/manifest.json/validation.json are check-time-only
        // (§0 of RSI/DelegateLayaBacklog.md), and LICENSE/NOTICE/README.md are docs.
        let out = selected([
            ".gitattributes",
            "LICENSE",
            "NOTICE",
            "README.md",
            "encoder/config.json",
            "manifest.json",
            "mlx_config.json",
            "model.safetensors",
            "rl_agent_config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "validation.json",
        ])
        #expect(out == [
            "model.safetensors",
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ])
    }

    // MARK: - Clef Flash (CF-4)

    @Test func clefRepoDownloadsTheJointHeadAndItsConfigInTreeOrder() {
        // CF-4, T1. The real `mlx-community/clef-flash-4bit` listing — all 17 files of
        // `RSI/notes/clef/hf/mlx-community_clef-flash-4bit/tree.json` at revision `b5adbe2c…`, in the
        // order the Hub's tree API returns them (CF-1 item 5, journal 2026-490 §5) — and the exact 11
        // files the install must take. The two `joint_head*` files are what the selector used to drop:
        // the head is not the backbone's weights, and the top-level fallback is suppressed because
        // this repo *does* have standard weights.
        let siblings = [
            ".eval_results/typed-decisions.yaml",
            ".gitattributes",
            "LICENSE",
            "README.md",
            "__pycache__/clef_mlx.cpython-312.pyc",
            "chat_template.jinja",
            "clef_mlx.py",
            "config.json",
            "generation_config.json",
            "joint_head.safetensors",
            "joint_head_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        let out = ModelFileSelector.filesToDownload(siblings: siblings)
        // Order is asserted here, and only here, because the install downloads in this order
        // (`InstallManager.resolveFiles`: small metadata first, large weights last) and CF-4 asks for
        // the tree's order rather than a set.
        #expect(out == [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "joint_head.safetensors",
            "joint_head_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ])
        // Everything else is dropped, and nothing else is missing.
        #expect(Set(siblings).subtracting(out) == [
            "clef_mlx.py", "__pycache__/clef_mlx.cpython-312.pyc", ".eval_results/typed-decisions.yaml",
            "README.md", "LICENSE", ".gitattributes",
        ])
    }

    @Test func unrelatedTopLevelWeightsWithAConfigSiblingAreStillDropped() {
        // CF-4 / CF-A0 #5 — the Clef rule is the **exact name** `joint_head.safetensors`, not a
        // general "top-level `X.safetensors` whose `X_config.json` sibling exists" rule. This is the
        // shape that generalisation would have started pulling: a standard sharded repo that also
        // ships an unrelated root checkpoint with its own config. SDXL-Turbo's redundant root
        // `sd_xl_turbo_1.0*.safetensors` (SD-DL1) is the catalog's real instance of that shape, and
        // both files must stay out here.
        let out = ModelFileSelector.filesToDownload(siblings: [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "sd_xl_turbo_1.0.safetensors",
            "sd_xl_turbo_1.0_config.json",
        ])
        #expect(out == [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ])
    }

    @Test func jointHeadWithoutStandardWeightsKeepsTheFallbackSelection() {
        // CF-4 also has to leave a head-only repo alone: with no `model.safetensors` and no index,
        // `hasStandardWeights` is false, so the new exact-name rule is inert and the pre-existing
        // top-level fallback keeps `joint_head.safetensors` exactly as it did before this task. The
        // config joins it only because it is a metadata name now — that is the one intended delta.
        let out = ModelFileSelector.filesToDownload(siblings: [
            "README.md", "joint_head.safetensors", "joint_head_config.json",
        ])
        #expect(out == ["joint_head.safetensors", "joint_head_config.json"])
    }
}
