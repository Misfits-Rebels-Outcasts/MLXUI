import Foundation
import SwiftUI

/// BiRefNet: cuts the subject out of a photo.
enum BiRefNetModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "birefnet",
        displayName: "BiRefNet (background removal)",
        modalities: ["image"],
        modelTypes: [.matte],
        backingPackage: "ZhengPeng7/BiRefNet (Swift/MLX port shared with TripoSplat)",
        packageLicense: "MIT",
        maintainers: ["Peng Zheng et al."],
        notes: "One photo in, the same photo with a see-through background out. Runs TripoSplat's matte on its own weights. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: BiRefNetSDK(), ui: BiRefNetUI(), descriptor: descriptor)
    }
}

nonisolated struct BiRefNetSDK: ModelSDK {
    let id = "birefnet"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .matte && model.source == .mlx && model.hfModelId == BiRefNetCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        BiRefNetStage(modelID: model.id)
    }
}

/// `image → image`: the subject, with a see-through background, at the photo's own size.
nonisolated struct BiRefNetStage: PipelineStage {
    typealias CutOut = @Sendable (CGImage) async throws -> CGImage

    let id: String
    let name = BiRefNetCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    private let cutOut: CutOut

    init(modelID: String, cutOut: CutOut? = nil) {
        id = "birefnet.\(modelID)"
        self.cutOut = cutOut ?? {
            try await BiRefNetEngine.cutOut($0, modelDirectory: ModelStore.shared.directory(forModelID: modelID))
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await cutOut(media.cgImage) }
        progress(1)
        return .image(ImageMedia(cgImage: result))
    }
}

struct BiRefNetUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { BiRefNetSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(BiRefNetRunView(entry: model, stage: stage))
    }
}
