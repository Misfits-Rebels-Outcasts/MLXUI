import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS

/// Generic MLX text-to-speech for the non-Kokoro TTS families (Qwen3-TTS, chatterbox,
/// orpheus) via mlx-audio-swift's `TTS.loadModel`, which auto-detects the architecture from
/// the installed `config.json` and dispatches to the right model. Loads the **installed**
/// model directory (the A2 pattern). Kokoro keeps its own `KokoroEngine` (claimed `.exact`);
/// this is the `.generic` fallback for every other MLX TTS repo. Isolates the import to one file.
enum MLXAudioTTSEngine {
    /// The installed-model directory for a catalog id, mirroring `InstallManager`'s layout
    /// (`Application Support/AI Browser/models/{id}`).
    nonisolated static func installedModelDirectory(id: String) -> URL {
        ModelStore.shared.directory(forModelID: id)
    }

    /// PA-3a: the parameters for one call, or nil to keep today's call exactly (`generationParameters` omitted, so the model
    /// uses its own `defaultGenerationParameters`). Only the set fields replace the model's defaults; a repetition penalty
    /// of 1 or less means off.
    nonisolated static func generationParameters(
        base: MLXAudioCore.GenerateParameters, sampling: ChatGenerationSettings?
    ) -> MLXAudioCore.GenerateParameters? {
        guard let sampling, sampling != .none else { return nil }
        var p = base
        if let t = sampling.temperature { p.temperature = t }
        if let topP = sampling.topP { p.topP = topP }
        if let r = sampling.repetitionPenalty { p.repetitionPenalty = r > 1 ? r : nil }
        if let seed = sampling.seed { p.seed = seed }
        return p
    }

    /// Synthesize `text` to an `AudioBuffer` using the installed model directory.
    /// - `voice`: optional named voice id (nil = the model's default speaker).
    /// - `referenceAudio`: optional reference clip for zero-shot voice cloning (chatterbox).
    ///   The model's public generate path treats `refAudio` as 24 kHz, so the clip is
    ///   resampled to 24 kHz before being passed.
    /// Loads the model per call (matches the other engines).
    nonisolated static func synthesize(
        _ text: String,
        voice: String?,
        referenceAudio: AudioBuffer? = nil,
        sampling: ChatGenerationSettings? = nil,
        modelDirectory: URL
    ) async throws -> AudioBuffer {
        // WW2-3-6: load, generate and read on the one audio thread — see `MLXAudioThread` for why.
        try await MLXAudioThread.run {
            try await synthesizeOnAudioThread(text, voice: voice, referenceAudio: referenceAudio, sampling: sampling,
                                              modelDirectory: modelDirectory)
        }
    }

    private nonisolated static func synthesizeOnAudioThread(
        _ text: String,
        voice: String?,
        referenceAudio: AudioBuffer?,
        sampling: ChatGenerationSettings?,
        modelDirectory: URL
    ) async throws -> AudioBuffer {
        do {
            let model = try await TTS.loadModel(modelRepo: modelDirectory.path)
            if let vox = model as? VoxCPM2Model, voice == nil, referenceAudio == nil, sampling == nil {
                return try await synthesizeVoxCPM2(text, model: vox)
            }
            let refArray: MaterializedArray? = referenceAudio.map { buffer in
                let resampled = (try? AudioResampler.resample(buffer, to: 24_000)) ?? buffer
                return MLXArray(resampled.samples).materialized()
            }
            let audio: MLXArray
            if let parameters = generationParameters(base: model.defaultGenerationParameters, sampling: sampling) {
                // The TTS models read temperature/top_p/repetition from the parameters but not `seed`, so the seed
                // seeds MLX's RNG here (as `KokoroEngine` does for a row's `seed=`).
                if let seed = parameters.seed { MLXRandom.seed(seed) }
                audio = try await model.generate(
                    text: text, voice: voice, refAudio: refArray, refText: nil, language: nil,
                    generationParameters: parameters)
            } else {
                audio = try await model.generate(
                    text: text, voice: voice, refAudio: refArray, refText: nil, language: nil)
            }
            return AudioBuffer(samples: try MLXErrorGuard.read(audio, as: Float.self), sampleRate: model.sampleRate)   // WW2-3-6 (C)
        } catch {
            throw StageError.engineFailure(stage: "MLXAudio TTS", underlying: error)
        }
    }

    /// Bound each VAE decode. Decoding an entire passage at once can exhaust unified memory
    /// even with an empty MLX buffer cache. Load the model once and join the resulting PCM.
    private nonisolated static func synthesizeVoxCPM2(_ text: String, model: VoxCPM2Model) async throws -> AudioBuffer {
        let maxCharacters = 220
        let chunks = TextChunker.chunks(text, maxCharacters: maxCharacters)
            .flatMap { KokoroEngine.subChunks($0, maxLength: maxCharacters) }
        guard !chunks.isEmpty else { throw AudioGenerationError.invalidInput("Enter some text to speak.") }
        guard chunks.allSatisfy({ $0.unicodeScalars.count <= maxCharacters }) else {
            throw AudioGenerationError.invalidInput("Add a space to break up the long unbroken text.")
        }

        let maxPatches = 224
        let samplesPerPatch = model.config.patchSize * model.config.audioVaeConfig.decoderRates.reduce(1, *)
        var parameters = model.defaultGenerationParameters
        parameters.maxTokens = maxPatches

        var samples: [Float] = []
        for chunk in chunks {
            try Task.checkCancellation()
            let audio = try await model.generate(text: chunk, voice: nil, refAudio: nil, refText: nil,
                                                 language: nil, generationParameters: parameters)
            let segment = try MLXErrorGuard.read(audio, as: Float.self)
            guard !segment.isEmpty, segment.allSatisfy(\.isFinite) else {
                throw AudioGenerationError.generationFailed("VoxCPM2 did not produce usable audio.")
            }
            guard segment.count < maxPatches * samplesPerPatch else {
                throw AudioGenerationError.generationFailed("VoxCPM2 reached its audio limit. Try shorter sentences.")
            }
            samples.append(contentsOf: segment)
        }
        return AudioBuffer(samples: samples, sampleRate: model.sampleRate)
    }
}
