import Foundation
import MLX
import MLXAudioSTT

nonisolated enum MossTranscribeError: LocalizedError, Equatable {
    case notInstalled
    case noAudio
    case tooLong(seconds: Double)
    case noText

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .noAudio: "This recording has no sound in it."
        case .tooLong(let seconds):
            "This recording is \(SortformerEngine.spoken(seconds)) long. This model handles up to "
                + "\(SortformerEngine.spoken(MossTranscribeEngine.maxSeconds)) at a time. Split it and run the parts."
        case .noText: "The model found no speech in this recording."
        }
    }
}

/// A 16 kHz mono recording in, a transcript with speakers and times out. Loads the installed folder for each run and frees it
/// afterwards.
nonisolated enum MossTranscribeEngine {
    static let sampleRate = 16_000
    /// The whole recording goes through in one pass, because the package numbers the speakers afresh in every part. Memory grows
    /// with the length, so longer recordings are refused.
    static let maxSeconds: Double = 1_800

    /// Room for fast speech with a speaker and two times on every short line.
    static func maxTokens(seconds: Double) -> Int { max(512, Int((seconds * 16).rounded(.up))) }

    static func check(sampleCount: Int) throws -> Double {
        let seconds = Double(sampleCount) / Double(sampleRate)
        guard sampleCount > 0 else { throw MossTranscribeError.noAudio }
        guard seconds <= maxSeconds else { throw MossTranscribeError.tooLong(seconds: seconds) }
        return seconds
    }

    static func transcribe(_ samples: [Float], modelDirectory: URL,
                           progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws -> SpokenTranscript {
        let seconds = try check(sampleCount: samples.count)
        guard samples.contains(where: { abs($0) > 1e-4 }) else { throw MossTranscribeError.noAudio }
        for component in MossTranscribeCheckpoint.components
        where !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(component.path).path) {
            throw MossTranscribeError.notInstalled
        }
        defer { Memory.clearCache() }
        return try await run(samples, seconds: seconds, modelDirectory: modelDirectory, progress: progress)
    }

    /// Uses the package's streaming call: its plain `generate` stops the app on any error, and can't be cancelled.
    private static func run(_ samples: [Float], seconds: Double, modelDirectory: URL,
                            progress: @Sendable (Double) -> Void) async throws -> SpokenTranscript {
        let model = try await MossTranscribeDiarizeModel.fromModelDirectory(modelDirectory)
        let audio = MLXArray(samples)
        try MLXErrorGuard.evaluate(audio)
        progress(0.05)

        let limit = maxTokens(seconds: seconds)
        let base = model.defaultGenerationParameters
        let parameters = STTGenerateParameters(
            maxTokens: limit, temperature: base.temperature, topP: base.topP, topK: base.topK, verbose: false,
            language: base.language, chunkDuration: Float(seconds) + 1, minChunkDuration: base.minChunkDuration,
            repetitionPenalty: base.repetitionPenalty, repetitionContextSize: base.repetitionContextSize)
        var recent = ""
        var output: STTOutput?
        for try await event in model.generateStream(audio: audio, generationParameters: parameters) {
            switch event {
            case .token(let text):
                // The last time the model wrote says how far into the recording it is.
                recent = String((recent + text).suffix(24))
                if let tag = recent.matches(of: #/\[(\d+(?:\.\d+)?)\]/#).last, let time = Double(tag.output.1) {
                    progress(min(0.99, 0.1 + 0.89 * time / seconds))
                }
            case .result(let result): output = result
            default: break
            }
        }
        // The package ends the stream without a result when it is cancelled.
        try Task.checkCancellation()
        guard let output else { throw CancellationError() }
        let transcript = SpokenTranscript(
            modelText: output.text, duration: seconds, reachedLimit: output.generationTokens >= limit)
        guard !transcript.lines.isEmpty else { throw MossTranscribeError.noText }
        progress(1)
        return transcript
    }
}
