import CoreGraphics
import Foundation

/// A document in (its text or its page image), JSON text out. The template and instructions are the stage's own values, so one
/// stage serves one kind of document.
///
/// `PipelineStage.accepts` names a single kind; the page image is declared because it is what this model adds. `run` takes
/// either kind.
nonisolated struct NuExtractStage: PipelineStage {
    let id: String
    let name: String
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }

    let template: String?
    let instructions: String?
    /// The seam unit tests use: no weights, no folder.
    private let extract: @Sendable (NuExtractEngine.Request) async throws -> NuExtractEngine.Outcome

    init(id: String, name: String, template: String?, instructions: String? = nil,
         extract: @escaping @Sendable (NuExtractEngine.Request) async throws -> NuExtractEngine.Outcome) {
        self.id = id
        self.name = name
        self.template = template
        self.instructions = instructions
        self.extract = extract
    }

    /// The real engine on a folder; the app and the real-weights tests both come through here.
    init(modelDirectory: URL, id: String, name: String, template: String?, instructions: String? = nil) {
        self.init(id: id, name: name, template: template, instructions: instructions) { request in
            try await NuExtractEngine.extract(request, modelDirectory: modelDirectory)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        guard let template else { throw NuExtractError.missingTemplate }
        let request: NuExtractEngine.Request
        switch input {
        case .text(let text):
            request = .init(text: text, template: template, instructions: instructions)
        case .image(let media):
            request = .init(image: media.cgImage, template: template, instructions: instructions)
        case .audio, .embedding, .splat, .mesh:
            throw StageError.kindMismatch(expected: .image, got: input.kind)
        }
        try NuExtractEngine.validate(request)
        progress(0.05)
        let outcome = try await extract(request)
        progress(1)
        return .text(outcome.json)
    }
}
