import Foundation

/// The `Remove Silence` row (`audio -> audio`, SPEC-Q284): a recording in, the same recording without its silent parts out, at its own
/// sample rate and with its own channels. Silero VAD is its only model.
nonisolated enum RemoveSilenceRow {
    static let refName = "engines.vad.remove_silence"
    /// Pauses shorter than this stay, as on the Run screen, so the speech keeps its rhythm.
    static let shortestCut = 0.5

    static func run(_ inputs: [Asset], model: ModelEntry, path: String, in blobDirectory: URL,
                    makeStage: () async throws -> any PipelineStage) async throws -> Asset {
        guard model.hfModelId == SileroVADCheckpoint.repository else {
            throw FlowError.stageFailure(row: path, message: "\(model.displayName) can't remove silence; use \(SileroVADCheckpoint.display).")
        }
        let items = inputs.flatMap(\.items)
        guard items.count == 1, let item = items.first else {
            throw FlowError.badInputCardinality(row: path, expected: "one audio input", got: items.count)
        }
        guard item.kind == .audio else { throw FlowError.unsupportedKind(row: path, kind: item.kind) }
        guard let recording = item.path else { throw FlowError.fileReadFailed(row: path, path: "audio item") }

        let audio = try await SpeechAudioFile.read(recording)
        let output = try await makeStage().run(.audio(audio)) { _ in }
        guard case let .text(json) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
        let stretches = try JSONDecoder().decode(SpeechActivity.self, from: Data(json.utf8)).stretches(minSilence: shortestCut)
        guard !stretches.isEmpty else {
            throw FlowError.stageFailure(row: path, message: "No speech was found in this recording, so there is nothing to keep.")
        }
        try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
        let speech = blobDirectory.appendingPathComponent("\(path).\(UUID().uuidString).wav")
        do {
            try await SpeechAudioFile.writeSpeech(from: recording, stretches: stretches, to: speech)
        } catch {
            try? FileManager.default.removeItem(at: speech)
            throw error
        }
        return Asset(items: [Item(kind: .audio, value: nil, path: speech, sourceText: nil)])
    }
}
