import AVFoundation

/// Reads a long recording at 16 kHz without holding the original in memory, and copies parts of it out at full quality.
nonisolated enum SpeechAudioFile {
    @concurrent
    static func read(_ url: URL) async throws -> AudioBuffer {
        let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        do {
            guard let track = try await asset.loadTracks(withMediaType: .audio).first else { throw SileroVADError.noAudio }
            let seconds = try await asset.load(.duration).seconds
            if seconds.isFinite, seconds > Double(SileroVADEngine.maxSeconds) { throw SileroVADError.tooLong(seconds: seconds) }
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: SpeechActivity.sampleRate, AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ])
            reader.add(output)
            guard reader.startReading() else { throw SileroVADError.unreadable(reader.error?.localizedDescription ?? "") }
            var samples: [Float] = []
            if seconds.isFinite { samples.reserveCapacity(Int(seconds + 1) * SpeechActivity.sampleRate) }
            while let block = output.copyNextSampleBuffer() {
                try Task.checkCancellation()
                guard let data = block.dataBuffer else { continue }
                let bytes = try data.dataBytes()
                bytes.withUnsafeBytes { samples.append(contentsOf: $0.bindMemory(to: Float.self)) }
            }
            guard reader.status == .completed else {
                throw SileroVADError.unreadable(reader.error?.localizedDescription ?? "")
            }
            return AudioBuffer(samples: samples, sampleRate: SpeechActivity.sampleRate)
        } catch let error as SileroVADError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw SileroVADError.unreadable(error.localizedDescription)
        }
    }

    /// Writes the given stretches one after another as a 16-bit WAV, with the recording's own sample rate and channels.
    @concurrent
    static func writeSpeech(from source: URL, stretches: [SpeechStretch], to target: URL) async throws {
        let input = try AVAudioFile(forReading: source)
        let format = input.processingFormat
        let output = try AVAudioFile(forWriting: target, settings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: format.sampleRate, AVNumberOfChannelsKey: format.channelCount,
            AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
        ], commonFormat: format.commonFormat, interleaved: format.isInterleaved)
        guard let block = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65_536) else {
            throw SileroVADError.unreadable("There isn't enough memory.")
        }
        for stretch in stretches {
            let end = min(input.length, AVAudioFramePosition(stretch.end * format.sampleRate))
            input.framePosition = min(end, AVAudioFramePosition(stretch.start * format.sampleRate))
            while input.framePosition < end {
                try Task.checkCancellation()
                try input.read(into: block, frameCount: AVAudioFrameCount(min(65_536, end - input.framePosition)))
                guard block.frameLength > 0 else { break }
                try output.write(from: block)
            }
        }
    }
}
