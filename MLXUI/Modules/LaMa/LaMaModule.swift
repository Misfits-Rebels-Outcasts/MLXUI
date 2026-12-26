import Foundation
import SwiftUI

/// LaMa: removes what you paint over from a photo.
enum LaMaModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "lama",
        displayName: "LaMa (object eraser)",
        modalities: ["image"],
        modelTypes: [.inpaint],
        backingPackage: "advimman/lama (Swift/MLX port, after xocialize/mlx-lama-swift)",
        packageLicense: "Apache-2.0",
        maintainers: ["Roman Suvorov et al."],
        notes: "One photo and a painted area in, the photo with that area filled from its surroundings out. No text prompt. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: LaMaSDK(), ui: LaMaUI(), descriptor: descriptor)
    }
}

nonisolated struct LaMaSDK: ModelSDK {
    let id = "lama"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .inpaint && model.source == .mlx && model.hfModelId == LaMaCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    /// Without a painted area: `Erase Object` hands it over at the run, which says so when there is none. The Run screen makes its own stage
    /// for each area.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { LaMaStage(modelID: model.id, mask: nil) }
}

/// The mask of the `Erase Object` row that is running. It is run input, not part of the engine's settings, so it travels beside the photo,
/// as `Flux2KleinEditPhoto` does. A new `Task {}` between the row and the stage would lose it.
nonisolated enum LaMaMask {
    @TaskLocal static var current: ImageMedia?
}

/// `image → image`: the same picture with the white part of `mask` filled in, or of the row's mask when the stage has none.
nonisolated struct LaMaStage: PipelineStage {
    typealias Erase = @Sendable (CGImage, CGImage, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = LaMaCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    let mask: CGImage?
    private let erase: Erase

    init(modelID: String, mask: CGImage?, erase: Erase? = nil) {
        id = "lama.\(modelID)"
        self.mask = mask
        self.erase = erase ?? { image, mask, progress in
            try await LaMaEngine.erase(image, mask: mask, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        guard let mask = mask ?? LaMaMask.current?.cgImage else { throw LaMaError.nothingPainted }
        let result = try await MLXErrorGuard.guardedRun { try await erase(media.cgImage, mask, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct LaMaUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { LaMaSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(LaMaRunView(entry: model, model: LaMaRunModel { mask in
            LeasingStage.perRun(stage, config: StageConfig()) { _ in LaMaStage(modelID: model.id, mask: mask) }
        }))
    }
}
