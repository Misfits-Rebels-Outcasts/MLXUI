import Foundation
import MLX
import MLXAudioSTT

nonisolated enum CohereTranscribeError: LocalizedError, Equatable {
    case notInstalled
    case noAudio
    case noText

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .noAudio: "This recording has no sound in it."
        case .noText: "The model found no speech in this recording."
        }
    }
}

/// A 16 kHz mono recording in, its text out, with a time for every word when asked. Loads the installed folder for each run and
/// frees it afterwards.
nonisolated enum CohereTranscribeEngine {
    static let sampleRate = 16_000
    /// The longest stretch the model takes at once.
    static let partSeconds = 35
    private static let searchSeconds = 5
    private static let silence: Float = 1e-4

    /// Cuts the recording as the package does, at the quietest tenth of a second in the last 5 seconds of each part. It is done
    /// here so the run can report progress, and so one part whose words can't be timed doesn't lose the others.
    static func parts(_ samples: [Float]) -> [Range<Int>] {
        let window = sampleRate / 10
        var parts: [Range<Int>] = []
        var start = 0
        while samples.count - start > partSeconds * sampleRate {
            let searchStart = start + (partSeconds - searchSeconds) * sampleRate
            var cut = searchStart
            var lowest = Float.infinity
            for offset in stride(from: 0, to: searchSeconds * sampleRate - window, by: window) {
                let energy = samples[searchStart + offset ..< searchStart + offset + window].reduce(0) { $0 + $1 * $1 }
                if energy < lowest { (lowest, cut) = (energy, searchStart + offset) }
            }
            parts.append(start ..< cut)
            start = cut
        }
        if start < samples.count { parts.append(start ..< samples.count) }
        return parts
    }

    /// `language` is one of `CohereTranscribeCheckpoint.languages`; nil lets the model find it.
    @concurrent
    static func transcribe(_ samples: [Float], modelDirectory: URL, language: String?, timesWords: Bool,
                           progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws -> TimedTranscript {
        guard samples.contains(where: { abs($0) > silence }) else { throw CohereTranscribeError.noAudio }
        for component in CohereTranscribeCheckpoint.components
        where !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(component.path).path) {
            throw CohereTranscribeError.notInstalled
        }
        defer { Memory.clearCache() }
        return try await run(samples, modelDirectory: modelDirectory, language: language, timesWords: timesWords, progress: progress)
    }

    @concurrent
    private static func run(_ samples: [Float], modelDirectory: URL, language: String?, timesWords: Bool,
                            progress: @Sendable (Double) -> Void) async throws -> TimedTranscript {
        let model = try await CohereTranscribe2Model.fromModelDirectory(modelDirectory)
        progress(0.05)
        var written: [TimedTranscript.Part] = []
        for part in parts(samples) {
            try Task.checkCancellation()
            if samples[part].contains(where: { abs($0) > silence }) {
                let audio = MLXArray(Array(samples[part]))
                try MLXErrorGuard.evaluate(audio)
                written.append(try transcribe(audio, from: Double(part.lowerBound) / Double(sampleRate), with: model,
                                              language: language, timesWords: timesWords))
            }
            progress(0.05 + 0.95 * Double(part.upperBound) / Double(samples.count))
        }
        let transcript = TimedTranscript(parts: written)
        guard !transcript.text.isEmpty else { throw CohereTranscribeError.noText }
        return transcript
    }

    /// Uses the package's throwing call: its plain `generate` stops the app on any error.
    private static func transcribe(_ audio: MLXArray, from start: Double, with model: CohereTranscribe2Model,
                                   language: String?, timesWords: Bool) throws -> TimedTranscript.Part {
        let base = model.defaultGenerationParameters
        let parameters = STTGenerateParameters(maxTokens: base.maxTokens, temperature: 0, topP: base.topP, topK: base.topK,
                                               language: language ?? "auto")
        func output(timed: Bool) throws -> STTOutput {
            try model.generate(audio: audio, generationParameters: parameters, options: .init(wordTimestamps: timed))
        }
        guard timesWords else { return .init(text: try output(timed: false).text, words: []) }
        do {
            let timed = try output(timed: true)
            let words = (timed.segments ?? []).flatMap { $0["words"] as? [[String: Any]] ?? [] }.compactMap { word in
                word["start"].flatMap { $0 as? Double }.flatMap { from in
                    (word["end"] as? Double).flatMap { to in
                        (word["word"] as? String).map {
                            TimedTranscript.Word(text: $0.trimmingCharacters(in: .whitespacesAndNewlines),
                                                 start: start + from, end: start + to)
                        }
                    }
                }
            }
            return .init(text: timed.text, words: TimedTranscript.withMarks(words, from: timed.text))
        } catch let error as STTError {
            // The words of this part can't be placed in the sound. The text is still good, so keep it without times.
            guard case .invalidInput = error else { throw error }
            return .init(text: try output(timed: false).text, words: nil)
        }
    }
}
