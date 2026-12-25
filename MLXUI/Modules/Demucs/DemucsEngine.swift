import AVFoundation
import Foundation
import MLX

nonisolated enum DemucsError: LocalizedError, Equatable {
    case notInstalled
    case noAudio
    case tooLong(minutes: Int)
    case unreadable(String)

    var errorDescription: String? {
        switch self {
        case .notInstalled: "This model's files are missing. Uninstall the model and install it again."
        case .noAudio: "This file has no sound in it."
        case let .tooLong(minutes): "This recording is \(minutes) minutes long. The limit is \(DemucsEngine.maxSeconds / 60) minutes."
        case let .unreadable(reason): "This file couldn't be read as audio. \(reason)"
        }
    }
}

/// The two files a run makes, side by side in a folder of their own.
nonisolated struct DemucsTracks: Equatable, Sendable {
    let folder: URL
    var vocals: URL { folder.appendingPathComponent("vocals.wav") }
    var instrumental: URL { folder.appendingPathComponent("instrumental.wav") }

    static func temporary() -> DemucsTracks {
        DemucsTracks(folder: FileManager.default.temporaryDirectory.appendingPathComponent("vocals-\(UUID().uuidString)", isDirectory: true))
    }
}

/// Splits a song into the singing and the rest. It goes through the song in pieces of 7.8 seconds, each overlapping the next by a quarter,
/// and writes as it goes, so a long song needs no more memory than a short one.
nonisolated enum DemucsEngine {
    static let maxSeconds = 30 * 60
    static let step = DemucsNetwork.length * 3 / 4

    @concurrent
    static func split(_ song: URL, into tracks: DemucsTracks, modelDirectory: URL, progress: @Sendable (Double) -> Void = { _ in }) async throws {
        let file = modelDirectory.appendingPathComponent(DemucsCheckpoint.weights)
        guard FileManager.default.fileExists(atPath: file.path) else { throw DemucsError.notInstalled }
        let level = try await measure(song)
        // Here and not beside the work: the model's own memory is only free once that has returned.
        defer {
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        try await split(song, level: level, into: tracks, weights: file, progress: progress)
    }

    private static func split(_ song: URL, level: Level, into tracks: DemucsTracks, weights file: URL,
                              progress: @Sendable (Double) -> Void) async throws {
        let network = DemucsNetwork(weights: try loadArrays(url: file))
        try await split(song, level: level, into: tracks, progress: progress) { piece in
            try MLXErrorGuard.read(network(MLXArray(piece, [DemucsNetwork.length, 2])).reshaped(-1), as: Float.self)
        }
    }

    /// How long the song is and how loud, which the model wants evened out.
    struct Level: Equatable { var samples = 0, mean: Float = 0, spread: Float = 1 }

    static func measure(_ song: URL) async throws -> Level {
        var count = 0, sum = 0.0, squares = 0.0
        try await read(song) { block in
            for at in stride(from: 0, to: block.count - 1, by: 2) {
                let value = Double(block[at] + block[at + 1]) / 2
                sum += value
                squares += value * value
            }
            count += block.count / 2
            // A file can say it is shorter than it is.
            guard count <= maxSeconds * DemucsNetwork.sampleRate else { throw DemucsError.tooLong(minutes: count / DemucsNetwork.sampleRate / 60 + 1) }
        }
        guard count > 0 else { throw DemucsError.noAudio }
        let mean = sum / Double(count)
        return Level(samples: count, mean: Float(mean), spread: Float(max((squares / Double(count) - mean * mean).squareRoot(), 1e-5)))
    }

    /// Where each piece starts. The last one ends with the song, so only a song shorter than one piece is made up with silence.
    static func starts(samples: Int) -> [Int] {
        let last = max(0, samples - DemucsNetwork.length)
        return Array(stride(from: 0, to: last, by: step)) + [last]
    }

    /// `vocals` takes one piece, `[left, right, left, …]`, and gives back the singing in it.
    static func split(_ song: URL, level: Level, into tracks: DemucsTracks, progress: @Sendable (Double) -> Void,
                      vocals: ([Float]) throws -> [Float]) async throws {
        let length = DemucsNetwork.length, starts = starts(samples: level.samples)
        try FileManager.default.createDirectory(at: tracks.folder, withIntermediateDirectories: true)
        let sung = try writer(tracks.vocals), rest = try writer(tracks.instrumental)
        // Everything below starts at `from`: the song so far unread, and the pieces' singing added up with how much each counted.
        var from = 0, piece = 0
        var mix: [Float] = [], voice = [Float](repeating: 0, count: length * 2), share = [Float](repeating: 0, count: length)

        func run() throws {
            try Task.checkCancellation()
            var input = [Float](repeating: 0, count: length * 2)
            for at in 0 ..< min(input.count, mix.count) { input[at] = (mix[at] - level.mean) / level.spread }
            let found = try vocals(input)
            for at in 0 ..< length {
                let weight = Float(min(at + 1, length - at)) / Float(length / 2)
                voice[at * 2] += (found[at * 2] * level.spread + level.mean) * weight
                voice[at * 2 + 1] += (found[at * 2 + 1] * level.spread + level.mean) * weight
                share[at] += weight
            }
            piece += 1
            // Nothing after this piece touches what lies before the next one.
            let done = (piece < starts.count ? starts[piece] : level.samples) - from
            var singing = [Float](repeating: 0, count: done * 2), others = singing
            for at in 0 ..< done * 2 {
                singing[at] = voice[at] / share[at / 2]
                others[at] = (at < mix.count ? mix[at] : 0) - singing[at]
            }
            try write(singing, to: sung)
            try write(others, to: rest)
            mix.removeFirst(min(mix.count, done * 2))
            voice.removeFirst(done * 2); voice += [Float](repeating: 0, count: done * 2)
            share.removeFirst(done); share += [Float](repeating: 0, count: done)
            from += done
            progress(Double(piece) / Double(starts.count))
        }

        try await read(song) { block in
            mix += block
            while piece < starts.count, mix.count >= length * 2 { try run() }
        }
        // A song shorter than one piece.
        if piece < starts.count { try run() }
    }

    // MARK: Files

    /// The song as `[left, right, left, …]` at 44.1 kHz, block by block. One channel is played on both sides.
    private static func read(_ song: URL, block: ([Float]) throws -> Void) async throws {
        do {
            let asset = AVURLAsset(url: song, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            guard let track = try await asset.loadTracks(withMediaType: .audio).first else { throw DemucsError.noAudio }
            let seconds = try await asset.load(.duration).seconds
            if seconds.isFinite, seconds > Double(maxSeconds) + 1 { throw DemucsError.tooLong(minutes: Int((seconds / 60).rounded(.up))) }
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: DemucsNetwork.sampleRate, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
            ])
            reader.add(output)
            guard reader.startReading() else { throw DemucsError.unreadable(reader.error?.localizedDescription ?? "") }
            while let buffer = output.copyNextSampleBuffer() {
                try Task.checkCancellation()
                guard let data = buffer.dataBuffer else { continue }
                try block(data.dataBytes().withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
            }
            guard reader.status == .completed else { throw DemucsError.unreadable(reader.error?.localizedDescription ?? "") }
        } catch let error as DemucsError {
            throw error
        } catch let error as NSError where error.domain == AVFoundationErrorDomain {
            throw DemucsError.unreadable(error.localizedDescription)
        }
    }

    /// 32-bit float, so taking the singing out can't clip what is left.
    private static func writer(_ url: URL) throws -> AVAudioFile {
        try AVAudioFile(forWriting: url, settings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: DemucsNetwork.sampleRate, AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
        ], commonFormat: .pcmFormatFloat32, interleaved: true)
    }

    private static func write(_ samples: [Float], to file: AVAudioFile) throws {
        let frames = AVAudioFrameCount(samples.count / 2)
        guard frames > 0 else { return }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames), let target = buffer.floatChannelData else {
            throw DemucsError.unreadable("There isn't enough memory.")
        }
        samples.withUnsafeBufferPointer { source in
            if let base = source.baseAddress { target[0].update(from: base, count: samples.count) }
        }
        buffer.frameLength = frames
        try file.write(from: buffer)
    }
}
