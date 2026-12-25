import Foundation

/// The `Isolate Vocals` row (`audio -> audio`, SPEC-Q282): a song in, only the singing out, in stereo at 44.1 kHz. HTDemucs is its only model.
nonisolated enum IsolateVocalsRow {
    static let refName = "engines.audio_separate.isolate_vocals"

    static func run(_ inputs: [Asset], model: ModelEntry, path: String, in blobDirectory: URL,
                    makeStage: () async throws -> any PipelineStage) async throws -> Asset {
        // SAM-Audio is a `.separate` model too, and its stage takes something else.
        guard model.hfModelId == DemucsCheckpoint.repository else {
            throw FlowError.stageFailure(row: path, message: "\(model.displayName) can't isolate vocals; use \(DemucsCheckpoint.display).")
        }
        let items = inputs.flatMap(\.items)
        guard items.count == 1, let item = items.first else {
            throw FlowError.badInputCardinality(row: path, expected: "one audio input", got: items.count)
        }
        guard item.kind == .audio else { throw FlowError.unsupportedKind(row: path, kind: item.kind) }
        guard let song = item.path else { throw FlowError.fileReadFailed(row: path, path: "audio item") }

        let output = try await makeStage().run(.text(song.path)) { _ in }
        guard case let .text(folder) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
        let tracks = DemucsTracks(folder: URL(fileURLWithPath: folder, isDirectory: true))
        defer { try? FileManager.default.removeItem(at: tracks.folder) }   // the music without the singing goes with it
        try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
        let vocals = blobDirectory.appendingPathComponent("\(path).\(UUID().uuidString).wav")
        try FileManager.default.moveItem(at: tracks.vocals, to: vocals)
        return Asset(items: [Item(kind: .audio, value: nil, path: vocals, sourceText: nil)])
    }
}
