import Foundation
import SwiftUI

/// UVDoc: turns a photo of a curved page into a flat one.
enum UVDocModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "uvdoc",
        displayName: "UVDoc (page flattening)",
        modalities: ["image"],
        modelTypes: [.dewarp],
        backingPackage: "PaddlePaddle/UVDoc (Swift/MLX port)",
        packageLicense: "Apache-2.0",
        maintainers: ["Floor Verhoeven et al.", "PaddleOCR"],
        notes: "One photo of a page in, the flat page out. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: UVDocSDK(), ui: UVDocUI(), descriptor: descriptor)
    }
}

nonisolated struct UVDocSDK: ModelSDK {
    let id = "uvdoc"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .dewarp && model.source == .mlx && model.hfModelId == UVDocCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { UVDocStage(modelID: model.id) }
}

/// `image → image`: the page in the photo, flat.
nonisolated struct UVDocStage: PipelineStage {
    typealias Flatten = @Sendable (CGImage, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = UVDocCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    private let flatten: Flatten

    init(modelID: String, flatten: Flatten? = nil) {
        id = "uvdoc.\(modelID)"
        self.flatten = flatten ?? { image, progress in
            try await UVDocEngine.flatten(image, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await flatten(media.cgImage, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct UVDocUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { UVDocSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(UVDocRunView(entry: model, stage: stage))
    }
}
