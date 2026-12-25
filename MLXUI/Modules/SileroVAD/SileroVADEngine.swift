import Foundation
import MLX
import MLXAudioVAD
import MLXNN

nonisolated enum SileroVADError: LocalizedError, Equatable {
    case notInstalled
    case noAudio
    case tooLong(seconds: Double)
    case unreadable(String)

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .noAudio: "This recording has no sound in it."
        case .tooLong(let seconds):
            "This recording is \(SortformerEngine.spoken(seconds)) long. This model handles up to "
                + "\(SileroVADEngine.maxSeconds / 3_600) hours at a time. Split it and run the parts."
        case .unreadable(let reason): "This recording can't be read. \(reason)"
        }
    }
}

/// How likely it is that someone is speaking, for every 32 ms of a recording. The stretches are worked out from this, so the
/// sensitivity can change without running the model again.
nonisolated struct SpeechActivity: Codable, Equatable, Sendable {
    let probabilities: [Float]
    let sampleCount: Int

    static let sampleRate = 16_000
    static let chunkSamples = 512
    static let defaultThreshold: Float = 0.5

    var duration: Double { Double(sampleCount) / Double(Self.sampleRate) }

    /// The package's own rule: speech starts at the threshold and ends 0.15 below it, after `minSilence` seconds of quiet.
    func stretches(threshold: Float = defaultThreshold, minSilence: Double = 0.1) -> [SpeechStretch] {
        guard !probabilities.isEmpty else { return [] }
        return SileroVAD.probsToTimestamps(
            MLXArray(probabilities), audioLen: sampleCount, sampleRate: Self.sampleRate, threshold: threshold,
            minSpeechDurationMs: 250, minSilenceDurationMs: Int((minSilence * 1_000).rounded()), speechPadMs: 30
        ).map { SpeechStretch(start: Double($0.start) / Double(Self.sampleRate), end: Double($0.end) / Double(Self.sampleRate)) }
    }
}

nonisolated struct SpeechStretch: Equatable, Sendable, Identifiable {
    let start: Double
    let end: Double
    var id: Double { start }
    var duration: Double { end - start }

    static func csv(_ stretches: [SpeechStretch]) -> String {
        (["start,end"] + stretches.map { "\(SpeakerSegments.seconds($0.start)),\(SpeakerSegments.seconds($0.end))" })
            .joined(separator: "\n") + "\n"
    }

    static func text(_ stretches: [SpeechStretch]) -> String {
        stretches.map { "\(SpeakerSegments.clock($0.start)) – \(SpeakerSegments.clock($0.end))" }.joined(separator: "\n")
    }
}

/// Runs mlx-audio-swift's `SileroVAD` over a 16 kHz mono recording, 32 ms at a time. The model reads in order, so a long
/// recording is cut into equal lanes that are read side by side, each starting a little early to get its memory going.
///
/// Always on the GPU: on the CPU, MLX compiles this model's layers with the developer tools, which an installed app can't do.
nonisolated enum SileroVADEngine {
    static let maxSeconds = 10_800
    /// One minute: the shortest lane worth starting.
    static let minLaneChunks = 1_875
    static let maxLanes = 32
    /// Ten seconds read before a lane begins, and thrown away.
    static let warmUpChunks = 313

    static func check(sampleCount: Int) throws {
        guard sampleCount > 0 else { throw SileroVADError.noAudio }
        let seconds = Double(sampleCount) / Double(SpeechActivity.sampleRate)
        guard seconds <= Double(maxSeconds) else { throw SileroVADError.tooLong(seconds: seconds) }
    }

    @concurrent
    static func detect(_ samples: [Float], modelDirectory: URL, maxLanes: Int = maxLanes,
                       progress: @Sendable (Double) -> Void = { _ in }) async throws -> SpeechActivity {
        try check(sampleCount: samples.count)
        for component in SileroVADCheckpoint.components
        where !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent(component.path).path) {
            throw SileroVADError.notInstalled
        }
        defer { Memory.clearCache() }
        return try run(samples, modelDirectory: modelDirectory, maxLanes: maxLanes, progress: progress)
    }

    /// The package's own loader insists on the 8 kHz half of the model, which v6 doesn't have.
    static func load(_ directory: URL) throws -> SileroVAD {
        let config = try JSONDecoder().decode(
            SileroVADConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let weights = SileroVAD.sanitize(weights: try loadArrays(url: directory.appendingPathComponent("model.safetensors")))
        let model = SileroVAD(config)
        let needed = Set(model.parameters().flattened().map(\.0).filter { $0.hasPrefix("branch16k.") })
        guard !needed.isEmpty, needed.isSubset(of: weights.keys) else { throw SileroVADError.notInstalled }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])
        return model
    }

    private static func run(_ samples: [Float], modelDirectory: URL, maxLanes: Int,
                            progress: (Double) -> Void) throws -> SpeechActivity {
        let model = try load(modelDirectory)
        let size = SpeechActivity.chunkSamples
        let count = (samples.count + size - 1) / size
        let lanes = max(1, min(maxLanes, count / minLaneChunks))
        let laneChunks = (count + lanes - 1) / lanes
        let warmUp = lanes == 1 ? 0 : warmUpChunks
        let steps = laneChunks + warmUp

        var state = try model.initialState(batchSize: lanes)
        var pending: [MLXArray] = []
        var probabilities = [[Float]](repeating: [], count: lanes)
        for step in 0 ..< steps {
            var chunk = [Float](repeating: 0, count: lanes * size)
            for lane in 0 ..< lanes {
                let start = (lane * laneChunks + step - warmUp) * size
                guard start >= 0, start < samples.count else { continue }
                let part = samples[start ..< min(start + size, samples.count)]
                chunk.replaceSubrange(lane * size ..< lane * size + part.count, with: part)
            }
            let (probability, next) = try model.feed(chunk: MLXArray(chunk, [lanes, size]), state: state)
            state = next
            pending.append(probability)
            // Evaluated about every four seconds of sound, so it can be stopped and memory stays flat.
            if pending.count == 128 || step == steps - 1 {
                try Task.checkCancellation()
                let block = concatenated(pending, axis: 1)
                try MLXErrorGuard.evaluate(block, state.context, state.lstmState ?? block)
                let width = pending.count
                let values = try MLXErrorGuard.read(block, as: Float.self)
                for lane in 0 ..< lanes { probabilities[lane] += values[lane * width ..< (lane + 1) * width] }
                pending.removeAll(keepingCapacity: true)
                progress(Double(step + 1) / Double(steps))
            }
        }
        let joined = probabilities.flatMap { $0.dropFirst(warmUp) }
        return SpeechActivity(probabilities: Array(joined.prefix(count)), sampleCount: samples.count)
    }
}
