import Foundation

/// Normalized routing key for dispatch. The catalog's `modelType` is unreliable
/// (some audio-LLMs are tagged `asr`, some `asr` entries are really TTS), so all
/// corrections live in `ModelEntry.runnerKind` below — the single source of truth.
/// See `Design/pipeline-stage-sketch.md` §routing.
nonisolated enum RunnerKind: String, Sendable {
    case llm, asr, tts, vision, embedding, ocr, image, music, segmentation, video, upscale, rerank, decision, diarization, enhance, voice, interpolate, separate, translate, depth, redact, align, splat, mesh, forecast, extract, voiceclone, transcript, webagent, vad, matte, inpaint, vectorize, colorize, denoise, detection, dewarp, unsupported
}

nonisolated extension ModelEntry {
    /// Normalized routing key: start from `modelType`, then override known catalog
    /// mislabels by family. This is the only place dispatch decisions are made.
    var runnerKind: RunnerKind {
        // Known overrides first (mislabeled in the catalog):
        switch family {
        case "Llama-OuteTTS":               return .tts          // catalog tags it asr
        case "LFM2.5-Audio":                return .voice        // speech-to-speech conversation; engine lives in Modules/LFMAudio (MP6-3)
        case "sam-audio":                   return .separate    // MC1: isolate a named sound; engine lives in Modules/SAMAudio
        // MC2: TranslateGemma is a Gemma 3 fine-tune with a strict, structured translation request. Plain `.llm`
        // would hand it to the chat sheet, the Local Server and every generic LLM workflow task; the dedicated
        // kind keeps all of those `.llm`-only paths from offering it (the LFM2.5-Audio → `.voice` pattern).
        case "translategemma":              return .translate
        // NX: NuExtract3 is a Qwen3.5 vision fine-tune that only fills a JSON template. Its own kind keeps it out of chat, the
        // Local Server, Describe Image, OCR and the generic LLM rows (the `.translate` pattern).
        case "nuextract":                   return .extract
        // OmniVoice's weights are non-commercial. Its own kind keeps it out of `Speak`, the generic TTS engine, Model Tools
        // and the Local Server, which all read `.tts`.
        case "OmniVoice":                   return .voiceclone
        // MOSS writes speakers and times with the words. Its own kind keeps it out of `Transcribe`, which hands on plain text,
        // and out of the generic speech-to-text module.
        case "MOSS-Transcribe-Diarize":     return .transcript
        // Fara1.5 is a Qwen3.5 vision fine-tune that only answers with a browser action. Its own kind keeps it out of chat, the
        // Local Server and Describe Image (the `.extract` pattern).
        case "fara":                        return .webagent
        default:                            break
        }
        switch modelType {
        case .llm:       return .llm
        case .asr:       return .asr
        case .tts:       return .tts
        case .vision:    return .vision
        case .embedding: return .embedding
        case .ocr:       return .ocr           // catalog OCR repos are MLX VLMs → run via MLXVLM (OCRModule), no Apple Vision
        case .image:         return .image          // text → image (diffusion); engine lives in Modules/Flux
        case .music:         return .music          // text → music (autoregressive); engine lives in Modules/MusicGen
        case .segmentation:  return .segmentation   // image + prompts → masks; engine lives in Modules/SegmentAnything
        case .video:         return .video           // text → video (diffusion); engine lives in Modules/WanVideo
        case .upscale:       return .upscale         // image → upscaled image (diffusion); engine lives in Modules/SeedVR2
        case .rerank:        return .rerank          // [text] + query → [text], reordered; engine lives in Modules/Rerank (MoC-4)
        case .decision:      return .decision        // text + typed question → label + probabilities; engine lives in Modules/Laya
        case .diarization:   return .diarization     // audio → speaker segments (who spoke when); engine lives in Modules/Sortformer (MP4-3)
        case .enhance:       return .enhance         // audio → cleaned 48 kHz audio; engine lives in Modules/DeepFilterNet (MP5-3)
        case .voice:         return .voice           // speech in → speech out (also ASR/TTS modes); engine lives in Modules/LFMAudio (MP6-3)
        case .interpolate:   return .interpolate     // video → video at 2x/4x the frame rate (RIFE); engine lives in Modules/RIFE (RIFE-3). Not .upscale: that is SeedVR2's dispatch.
        case .separate:      return .separate        // audio + a description → isolated sound + everything else; engine lives in Modules/SAMAudio (MC1)
        case .splat:         return .splat
        case .mesh:          return .mesh            // image → textured GLB mesh; engine lives in Modules/Trellis2 (AM4e)
        case .depth:         return .depth           // image → grayscale relative-depth map; engine lives in Modules/DepthAnything (MC3)
        case .redact:        return .redact          // text → same text with PII spans replaced by placeholders; engine lives in Modules/PrivacyFilter (PF-1)
        case .align:         return .align           // audio + the transcript → a time-coded table; engine lives in Modules/ForcedAligner (FA-1)
        case .vad:           return .vad             // audio → where people speak; engine lives in Modules/SileroVAD
        case .matte:         return .matte           // photo → the subject with a see-through background; engine lives in Modules/BiRefNet
        case .vectorize:     return .vectorize        // picture → the text of an SVG file; engine lives in Modules/UnlimitedSVG
        case .colorize:      return .colorize         // photo → the same photo with guessed colours; engine lives in Modules/DDColor
        case .denoise:       return .denoise          // photo → the same photo without its noise; engine lives in Modules/SCUNet
        case .detection: return .detection   // photo → a list of the things in it with their places; engine lives in Modules/Florence2
        case .dewarp: return .dewarp   // photo of a curved page → the flat page; engine lives in Modules/UVDoc
        case .inpaint:       return .inpaint          // photo + a painted area → the photo with that area filled in; engine lives in Modules/LaMa
        case .forecast:      return .forecast        // one target column's history → the next values with quantiles; engine lives in Modules/Chronos2 (CH-1)
        }
    }
}
