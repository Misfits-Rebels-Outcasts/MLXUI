import Foundation
import MLX
import MLXAudioTTS

/// MLX-native text-to-speech via mlx-audio-swift's `KokoroModel`. Isolates the
/// `MLXAudioTTS` import to one file (mirrors `WhisperEngine` / `MLXWhisperEngine`).
///
/// Loads the **installed** model directory (config + `kokoro-v1_0.safetensors` + the
/// `voices/` subfolder), which `InstallManager` downloads in full — so there's no separate
/// first-use download. The model emits 24 kHz mono samples.
enum KokoroEngine {
    /// Default MLX Kokoro repo id — the catalog entry installs this (config + weights + voices).
    nonisolated static let defaultRepo = "mlx-community/Kokoro-82M-bf16"
    /// Default voice shipped in that repo.
    nonisolated static let defaultVoice = "af_heart"

    /// Synthesize `text` to a 24 kHz mono `AudioBuffer` using the installed model directory.
    /// `speed` scales pacing (1.0 = normal; higher = faster). Loads the model per call
    /// (matches the other engines); instance caching is a later optimization.
    ///
    /// **Long-text handling (CFM-FIX-4).** The Python `mlx_audio` Kokoro pipeline splits the
    /// input on `re.split(r"\n+", text.strip())` and synthesizes each segment; the model
    /// itself is one-shot with a 510-token cap. This Swift engine mirrors that:
    /// `textSegments` splits on runs of `\n` **after stripping the whole text** (CR, VT, FF
    /// and U+2028/9 are *not* split points — only `\n`, exactly as the Python), each segment
    /// is further `subChunks`d at sentence/clause boundaries so it stays under the cap, and
    /// the audio is concatenated. Nothing is dropped: where the Python **truncates** an
    /// over-long phoneme batch to 510 (a warning, not a refusal), the Swift speaks the whole
    /// text in sub-chunks. Empty or whitespace-only input raises "Speak produced no audio"
    /// rather than returning a zero-length WAV (the Python's own error).
    nonisolated static func synthesize(
        _ text: String,
        voice: String = defaultVoice,
        speed: Float = 1.0,
        seed: UInt64? = nil,
        trimSilence: Bool? = nil,
        modelDirectory: URL
    ) async throws -> AudioBuffer {
        // SH-F43: a voice of another language would make the package download that language's speech files at run
        // time (`prepare(for:)` -> `downloadSnapshot`), which the app never does behind the user's back. Refused first, by name.
        if let sentence = refusal(forVoice: voice) { throw VoiceRefusal(sentence: sentence) }
        // KG-2 (R34): the English G2P files come from the install (`g2p/`), never the network. Once per synthesis, before the audio
        // thread and before any chunk; thrown unwrapped so the sentence reaches a flow row and the Run screen as written. Every Kokoro
        // path (flow row, Run screen) comes through here.
        try KokoroG2PCache.ensure(modelDirectory: modelDirectory)
        // WW2-3-6: load, generate and read on the one audio thread — see `MLXAudioThread` for why.
        return try await MLXAudioThread.run {
            try await synthesizeOnAudioThread(text, voice: voice, speed: speed, seed: seed,
                                              trimSilence: trimSilence, modelDirectory: modelDirectory)
        }
    }

    private nonisolated static func synthesizeOnAudioThread(
        _ text: String,
        voice: String,
        speed: Float,
        seed: UInt64?,
        trimSilence: Bool?,
        modelDirectory: URL
    ) async throws -> AudioBuffer {
        do {
            let model = try await KokoroModel.fromModelDirectory(
                modelDirectory, textProcessor: KokoroMultilingualProcessor())
            model.speed = speed
            // BS-6 (R6): mlx-audio-swift's Kokoro `generate` has no seed parameter, so a row's `seed=` seeds MLX's RNG here, on the
            // audio thread, immediately before the first generate call (same thread as the generate, `MLXAudioThread`). Kokoro's
            // synthesis draws no random numbers today, so this makes the seed part of the run's identity without changing the audio.
            if let seed { MLXRandom.seed(seed) }
            let segments = textSegments(text)
            var allSamples: [Float] = []
            var sampleRate = model.sampleRate
            for segment in segments {
                for chunk in subChunks(segment) {
                    let audio = try await model.generate(
                        text: chunk, voice: voice, refAudio: nil, refText: nil, language: nil)
                    allSamples.append(contentsOf: try MLXErrorGuard.read(audio, as: Float.self))   // WW2-3-6 (C): never read a failed array
                    sampleRate = model.sampleRate
                }
            }
            // FIX-4a: empty/whitespace input (or every segment producing nothing) is an
            // error — never a silent zero-length WAV.
            guard !allSamples.isEmpty else {
                throw SpeakProducedNoAudio()
            }
            // BS-6 (R7): only an explicit `trim_silence=true` trims. Unset keeps the pre-BS-6 behaviour (no trim): the manifest's
            // declared default is `true`, and trimming every Speak row would change the audio of every existing flow; owner question.
            // SPEC-Q244 (see the comment above): unset = no trim, as the reference.
            if trimSilence == true {
                let trimmed = trimmedSilence(allSamples)
                guard !trimmed.isEmpty else { throw SpeakProducedNoAudio() }
                return AudioBuffer(samples: trimmed, sampleRate: sampleRate)
            }
            return AudioBuffer(samples: allSamples, sampleRate: sampleRate)
        } catch {
            throw StageError.engineFailure(stage: "Kokoro TTS", underlying: error)
        }
    }

    /// Drops leading and trailing samples whose magnitude is below `threshold` (about -60 dBFS), keeping `padSeconds` of
    /// lead-in/out so a word never starts or ends abruptly. All-quiet input returns empty. Pure, so it is unit-testable.
    nonisolated static func trimmedSilence(_ samples: [Float], sampleRate: Int = 24_000,
                                           threshold: Float = 0.001, padSeconds: Double = 0.05) -> [Float] {
        guard let first = samples.firstIndex(where: { abs($0) >= threshold }),
              let last = samples.lastIndex(where: { abs($0) >= threshold }) else { return [] }
        let pad = Int(padSeconds * Double(sampleRate))
        return Array(samples[max(0, first - pad)...min(samples.count - 1, last + pad)])
    }

    /// Split the text into the segments the Kokoro pipeline synthesizes separately — the
    /// Swift mirror of `re.split(r"\n+", text.strip())`. The whole text is stripped first,
    /// only runs of `\n` are split points (a blank line between paragraphs), and empty
    /// segments are dropped. Pure so it is unit-testable without a model.
    nonisolated static func textSegments(_ text: String) -> [String] {
        let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)
        var result: [String] = []
        var current = String.UnicodeScalarView()
        var lastWasNewline = false
        for scalar in stripped.unicodeScalars {
            if scalar == "\n" {
                if lastWasNewline { continue }
                result.append(String(current))
                current = String.UnicodeScalarView()
                lastWasNewline = true
            } else {
                current.append(scalar)
                lastWasNewline = false
            }
        }
        result.append(String(current))
        return result.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    /// Sub-chunk one `\n+` segment at sentence/clause boundaries so each piece fits under
    /// the model's 510-token cap (CFM-FIX-4d). A single over-long "sentence" is hard-split
    /// at whitespace. Pure, so it is unit-testable without a model.
    nonisolated static func subChunks(_ text: String, maxLength: Int = 350) -> [String] {
        guard text.unicodeScalars.count > maxLength else { return [text] }
        let regex = NSRegularExpression.compiled(#"[.!?;:]\s+"#)
        let ns = NSRange(text.startIndex..<text.endIndex, in: text)
        var sentences: [String] = []
        var last = text.startIndex
        for match in regex.matches(in: text, range: ns) {
            guard let range = Range(match.range, in: text) else { continue }
            sentences.append(String(text[last...range.lowerBound]))
            last = range.upperBound
        }
        sentences.append(String(text[last...]))
        var chunks: [String] = []
        var current = ""
        for sentence in sentences {
            let sentence = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !sentence.isEmpty else { continue }
            if sentence.unicodeScalars.count > maxLength {
                if !current.isEmpty { chunks.append(current); current = "" }
                chunks.append(contentsOf: hardSplit(sentence, maxLength: maxLength))
            } else if current.isEmpty {
                current = sentence
            } else if current.unicodeScalars.count + sentence.unicodeScalars.count + 1 <= maxLength {
                current += " " + sentence
            } else {
                chunks.append(current)
                current = sentence
            }
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks.filter { !$0.isEmpty }
    }

    /// Split a too-long string at whitespace boundaries into ≤`maxLength` pieces.
    private nonisolated static func hardSplit(_ text: String, maxLength: Int) -> [String] {
        let words = text.split(whereSeparator: \.isWhitespace).map(String.init)
        var chunks: [String] = []
        var current = ""
        for word in words {
            if current.isEmpty {
                current = word
            } else if current.unicodeScalars.count + word.unicodeScalars.count + 1 <= maxLength {
                current += " " + word
            } else {
                chunks.append(current)
                current = word
            }
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks
    }

    /// The installed-model directory for a catalog id, mirroring `InstallManager`'s layout
    /// (`Application Support/AI Browser/models/{id}`).
    nonisolated static func installedModelDirectory(id: String) -> URL {
        ModelStore.shared.directory(forModelID: id)
    }

    /// SH-F43: why `voice` can't run here, or `nil` when it can. The package infers a language from the voice's first letter
    /// (`KokoroMultilingualProcessor.languageForVoice`) and, for any language but English, downloads speech files from
    /// huggingface.co when the voice is first used. A voice with no mapped first letter has no language and downloads nothing.
    nonisolated static func refusal(forVoice voice: String) -> String? {
        guard let language = KokoroMultilingualProcessor.languageForVoice(voice)?.lowercased() else { return nil }
        if language == "en" || language == "en-us" || language == "en-gb" || language.hasPrefix("en") { return nil }
        return "The voice \"\(voice)\" isn't English: only English voices run in this app, because the other languages' "
            + "speech files would be downloaded when the row runs."
    }

    /// SH-F43: the voices the Run screen offers: those with no refusal.
    nonisolated static func englishVoices(_ names: [String]) -> [String] {
        names.filter { refusal(forVoice: $0) == nil }
    }

    /// Voice names available in an installed Kokoro model's `voices/` folder, sorted.
    /// Reads the directory directly (no model load), so the run view can populate a picker
    /// before any synthesis.
    nonisolated static func availableVoices(modelID: String) -> [String] {
        let voicesDir = installedModelDirectory(id: modelID)
            .appendingPathComponent("voices", isDirectory: true)
        let files = (try? FileManager.default.contentsOfDirectory(atPath: voicesDir.path)) ?? []
        return englishVoices(voiceNames(inDirectoryContents: files))
    }

    /// Pure mapping of a `voices/` directory listing to sorted voice names (drops the
    /// `.safetensors` extension, ignores anything else). Unit-tested (gate G2).
    nonisolated static func voiceNames(inDirectoryContents files: [String]) -> [String] {
        files
            .filter { $0.hasSuffix(".safetensors") }
            .map { String($0.dropLast(".safetensors".count)) }
            .sorted()
    }
}

/// SH-F43: the sentence from `KokoroEngine.refusal(forVoice:)` as an error, so a flow row and the Run screen show it as written.
private nonisolated struct VoiceRefusal: Error, CustomStringConvertible, Sendable {
    let sentence: String
    var description: String { sentence }
}

/// CFM-FIX-4a: the Python's `RuntimeError("Speak produced no audio")` — empty/whitespace
/// input is an error, never a zero-length WAV. `CustomStringConvertible` so the error-voice
/// bridge surfaces the sentence, not an opaque NSError.
private struct SpeakProducedNoAudio: Error, CustomStringConvertible {
    var description: String { "Speak produced no audio" }
}
