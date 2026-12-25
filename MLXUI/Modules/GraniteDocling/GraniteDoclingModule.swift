import CoreGraphics
import Foundation

/// Granite Docling V2: a page picture to Markdown, keeping headings, lists and tables. Registered before `OCRModule`, which would
/// otherwise claim it and fail (its architecture isn't in mlx-swift-lm).
enum GraniteDoclingModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "granite-docling",
        displayName: "Granite Docling",
        modalities: ["image", "text"],
        modelTypes: [.ocr],
        backingPackage: "Swift/MLX port written from mlx-vlm's granite_docling (MIT)",
        packageLicense: "Apache-2.0 weights",
        maintainers: ["IBM"],
        notes: "Page picture → Markdown. The model writes DocLang; DocLangMarkdown converts it. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: GraniteDoclingSDK(), ui: OCRUI(), descriptor: descriptor)
    }
}

nonisolated struct GraniteDoclingSDK: ModelSDK {
    let id = "granite-docling"

    func claim(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .ocr && model.source == .mlx && model.hfModelId == GraniteDoclingCheckpoint.repository ? .exact : .no
    }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        GraniteDoclingStage(modelID: model.id)
    }
}

nonisolated struct GraniteDoclingStage: PipelineStage {
    typealias Read = @Sendable (CGImage, @Sendable @escaping (Double) -> Void) async throws -> GraniteDoclingEngine.Reading

    /// The published limit for a page. With the largest prompt it still fits the model's 32,768-token window.
    static let maxTokens = 16_384

    let id: String
    let name = GraniteDoclingCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }
    private let read: Read

    init(modelID: String, read: Read? = nil) {
        id = "granite-docling.\(modelID)"
        self.read = read ?? { page, progress in
            try await GraniteDoclingEngine.read(page, modelDirectory: ModelStore.shared.directory(forModelID: modelID),
                                                maxTokens: Self.maxTokens, progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let reading = try await MLXErrorGuard.guardedRun { try await read(media.cgImage, progress) }
        // Half a page that looks whole is worse than an error.
        guard !reading.reachedLimit else { throw GraniteDoclingError.tooLong }
        progress(1)
        return .text(DocLangMarkdown.convert(reading.markup))
    }
}
