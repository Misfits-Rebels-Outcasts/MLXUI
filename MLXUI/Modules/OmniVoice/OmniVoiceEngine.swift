import Foundation
import MLX
import MLXAudioTTS

/// Text (and a voice) in, 24 kHz mono speech out. Loads the installed folder for each run and frees it afterwards.
nonisolated enum OmniVoiceEngine {
    static let sampleRate = 24_000
    /// Audio codes per second, and samples per code frame.
    static let framesPerSecond = 25
    static let hop = 960
    /// Text that would make more than 30 seconds is spoken in parts of about 15 seconds, as the original model does: it was
    /// trained on short clips. Without a clip, the first part's voice is the reference for the rest.
    ///
    /// A clip longer than 20 seconds leaves room for only about 8 seconds of speech. Measured 2026-12-23 with Whisper on a
    /// 70-word text, three seeds each: with a 28-second clip, one 19-second pass got 27 to 49 % of the words wrong and 8-second
    /// parts 0 to 1.4 %; with clips of 11 and 20 seconds one 19-second pass got 0 to
    /// 1.4 % wrong, while a 23-second pass after a 19-second clip skipped a sentence.
    static func limits(clipFrames: Int?) -> (longestPass: Int, part: Int) {
        guard let clipFrames else { return (30, 15) }
        return clipFrames > 20 * framesPerSecond ? (8, 8) : (20, 15)
    }

    static func synthesize(_ request: OmniVoiceRequest, modelDirectory: URL,
                           progress: @Sendable @escaping (Double) -> Void = { _ in }) async throws -> AudioBuffer {
        let request = try request.validated()
        for component in OmniVoiceCheckpoint.components
        where !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(component.path).path) {
            throw OmniVoiceError.notInstalled
        }
        // Load, generate and read on the one audio thread; see `MLXAudioThread`.
        return try await MLXAudioThread.run {
            defer { Memory.clearCache() }
            try Task.checkCancellation()
            let model = try await OmniVoiceRunner.load(directory: modelDirectory)
            progress(0.1)
            let samples = try speak(request, model: model) { progress(0.1 + 0.9 * $0) }
            guard !samples.isEmpty, samples.allSatisfy(\.isFinite), samples.contains(where: { abs($0) > 1e-4 }) else {
                throw OmniVoiceError.noAudio
            }
            return AudioBuffer(samples: samples, sampleRate: sampleRate)
        }
    }

    /// Runs on the audio thread.
    static func speak(_ request: OmniVoiceRequest, model: OmniVoiceRunner, progress: (Double) -> Void) throws -> [Float] {
        let parameters = request.quality.parameters
        var instruct: String?
        var reference: MLXArray?
        var transcript: String?
        var clipLevel: Float?
        switch request.voice {
        case .standard: break
        case let .design(description): instruct = description
        case let .clone(clip, words):
            let prepared = try prepare(clip)
            clipLevel = prepared.level
            reference = try model.encodeReference(prepared.samples)
            transcript = OmniVoiceText.punctuated(words)
        }

        let frames = model.estimateTargetTokens(text: request.text, speed: parameters.speed, duration: nil,
                                                refText: transcript, refFrames: reference?.dim(1))
        let parts: [String]
        let limits = limits(clipFrames: reference?.dim(1))
        if frames > limits.longestPass * framesPerSecond {
            let framesPerCharacter = Double(frames) / Double(request.text.count)
            parts = OmniVoiceText.parts(of: request.text, limit: Int(Double(limits.part * framesPerSecond) / framesPerCharacter))
        } else {
            parts = [request.text]
        }

        MLXRandom.seed(request.seed)
        var spoken: [[Float]] = []
        for (index, part) in parts.enumerated() {
            let codes = try model.generateCodes(
                text: part, instruct: instruct, refAudioTokens: reference, refText: transcript,
                language: request.language, ovParameters: parameters
            ) { step, total in
                progress((Double(index) + Double(step) / Double(total)) / Double(parts.count))
            }
            spoken.append(try decode(codes, model: model))
            if reference == nil, parts.count > 1 {
                reference = codes
                transcript = part
            }
            Memory.clearCache()
        }
        return finished(joined(spoken), clipLevel: clipLevel)
    }

    /// Sound from codes, `[codebooks, frames]`, in windows of 5 seconds. The decoder's memory grows with the length it
    /// decodes at once. It looks only a few frames to each side, so one second of context gives the same samples as a
    /// single pass.
    static func decode(_ codes: MLXArray, model: OmniVoiceRunner) throws -> [Float] {
        let window = 5 * framesPerSecond, context = framesPerSecond, frames = codes.dim(1)
        var samples: [Float] = []
        samples.reserveCapacity(frames * hop)
        for start in stride(from: 0, to: frames, by: window) {
            try Task.checkCancellation()
            let end = min(frames, start + window)
            let from = max(0, start - context), to = min(frames, end + context)
            let part = try MLXErrorGuard.read(try model.decode(codes[0..., from ..< to]), as: Float.self)
            guard part.count == (to - from) * hop else { throw OmniVoiceError.noAudio }
            samples += part[(start - from) * hop ..< (end - from) * hop]
            Memory.clearCache()
        }
        return samples
    }

    /// The clip at the model's rate, whole code frames only, with a quiet clip raised to a level of 0.1.
    static func prepare(_ clip: AudioBuffer) throws -> (samples: [Float], level: Float) {
        var samples = try AudioResampler.resample(clip, to: sampleRate).samples
        samples.removeLast(samples.count % hop)
        guard !samples.isEmpty else { throw OmniVoiceError.clipLength }
        let level = (samples.reduce(Float(0)) { $0 + $1 * $1 } / Float(samples.count)).squareRoot()
        if level > 0, level < 0.1 { samples = samples.map { $0 * 0.1 / level } }
        return (samples, level)
    }

    /// Parts joined with 0.1 s fades and 0.1 s of silence between them.
    static func joined(_ parts: [[Float]]) -> [Float] {
        guard parts.count > 1 else { return parts.first ?? [] }
        let gap = sampleRate / 10
        var result: [Float] = []
        for (index, part) in parts.enumerated() {
            if index > 0 { result.append(contentsOf: repeatElement(0, count: gap)) }
            result.append(contentsOf: faded(part, count: gap, start: index > 0, end: index < parts.count - 1))
        }
        return result
    }

    /// A cloned voice keeps its clip's loudness; any other voice peaks at 0.5. Short fades prevent clicks at both ends.
    static func finished(_ samples: [Float], clipLevel: Float?) -> [Float] {
        var gain: Float = 1
        let peak = samples.reduce(Float(0)) { max($0, abs($1)) }
        if let clipLevel {
            if clipLevel < 0.1 { gain = clipLevel / 0.1 }
            if peak * gain > 1 { gain = 1 / peak }
        } else if peak > 1e-6 {
            gain = 0.5 / peak
        }
        return faded(gain == 1 ? samples : samples.map { $0 * gain }, count: sampleRate / 50, start: true, end: true)
    }

    private static func faded(_ samples: [Float], count: Int, start: Bool, end: Bool) -> [Float] {
        var samples = samples
        let count = min(count, samples.count / 2)
        for index in 0 ..< count {
            let gain = Float(index) / Float(count)
            if start { samples[index] *= gain }
            if end { samples[samples.count - 1 - index] *= gain }
        }
        return samples
    }
}
