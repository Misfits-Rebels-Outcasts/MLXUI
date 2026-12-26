import Foundation

/// The `Vectorize Image` row (`image -> file`, SPEC-Q285): a picture in, the same picture redrawn as an SVG file out. Unlimited-SVG is its
/// only model. It draws without variety, the original's advice for logos and diagrams, so one picture always gives the same file.
nonisolated enum VectorizeImageRow {
    static let refName = "engines.svg.vectorize"

    static func run(_ inputs: [Asset], model: ModelEntry, path: String, in blobDirectory: URL,
                    makeStage: () async throws -> any PipelineStage) async throws -> Asset {
        guard model.hfModelId == SVGCheckpoint.repository else {
            throw FlowError.stageFailure(row: path, message: "\(model.displayName) can't redraw a picture as SVG; use \(SVGCheckpoint.display).")
        }
        let items = inputs.flatMap(\.items)
        guard items.count == 1, let item = items.first else {
            throw FlowError.badInputCardinality(row: path, expected: "one image input", got: items.count)
        }
        guard item.kind == .image else { throw FlowError.unsupportedKind(row: path, kind: item.kind) }
        guard let picture = item.path else { throw FlowError.fileReadFailed(row: path, path: "image item") }

        // Upright, as on the Run screen.
        guard let image = try? TripoSplatImage.readImage(picture) else { throw SVGError.unreadable }
        let output = try await makeStage().run(.image(ImageMedia(cgImage: image))) { _ in }
        guard case let .text(svg) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
        try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
        let drawing = blobDirectory.appendingPathComponent("\(path).\(UUID().uuidString).svg")
        try Data(svg.utf8).write(to: drawing, options: .atomic)
        return Asset(items: [Item(kind: .file, value: nil, path: drawing, sourceText: nil)])
    }
}

/// The rows that read their input files and write their output file themselves, by `refName`. None of them takes a setting.
nonisolated enum FileRows {
    typealias Run = @Sendable (_ inputs: [Asset], _ model: ModelEntry, _ path: String, _ blobDirectory: URL,
                               _ makeStage: () async throws -> any PipelineStage) async throws -> Asset

    static let run: [String: Run] = [
        IsolateVocalsRow.refName: { try await IsolateVocalsRow.run($0, model: $1, path: $2, in: $3, makeStage: $4) },
        RemoveSilenceRow.refName: { try await RemoveSilenceRow.run($0, model: $1, path: $2, in: $3, makeStage: $4) },
        EraseObjectRow.refName: { try await EraseObjectRow.run($0, model: $1, path: $2, in: $3, makeStage: $4) },
        VectorizeImageRow.refName: { try await VectorizeImageRow.run($0, model: $1, path: $2, in: $3, makeStage: $4) },
    ]
}
