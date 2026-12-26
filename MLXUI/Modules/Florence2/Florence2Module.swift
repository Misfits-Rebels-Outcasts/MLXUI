import Foundation
import SwiftUI

/// Florence-2 Base: lists the things in a photo with their places.
enum Florence2Module: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "florence2",
        displayName: "Florence-2 (object detection)",
        modalities: ["image", "text"],
        modelTypes: [.detection],
        backingPackage: "microsoft/Florence-2-base-ft (Swift/MLX port)",
        packageLicense: "MIT",
        maintainers: ["Microsoft"],
        notes: "One photo in, a list of the things in it out, each with a box in the photo's pixels. The model's captions, text reading and masks aren't used. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: Florence2SDK(), ui: Florence2UI(), descriptor: descriptor)
    }
}

nonisolated struct Florence2SDK: ModelSDK {
    let id = "florence2"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .detection && model.source == .mlx && model.hfModelId == Florence2Checkpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { Florence2Stage(modelID: model.id) }
}

/// `image → text`: the list as CSV (`DetectedObjects.csv`), because there is no kind of `Media` for a table.
nonisolated struct Florence2Stage: PipelineStage {
    typealias Detect = @Sendable (CGImage, @Sendable (Double) -> Void) async throws -> [DetectedObject]

    let id: String
    let name = Florence2Checkpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }
    private let detect: Detect

    init(modelID: String, detect: Detect? = nil) {
        id = "florence2.\(modelID)"
        self.detect = detect ?? { image, progress in
            try await Florence2Engine.detect(image, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let found = try await MLXErrorGuard.guardedRun { try await detect(media.cgImage, progress) }
        return .text(DetectedObjects.csv(found))
    }
}

struct Florence2UI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { Florence2SDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(Florence2RunView(entry: model, stage: stage))
    }
}
