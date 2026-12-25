import Foundation
import SwiftUI

/// Real-ESRGAN General: a small, quick picture enlarger.
enum RealESRGANModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "realesrgan",
        displayName: "Real-ESRGAN General (picture enlarging)",
        modalities: ["image"],
        modelTypes: [.upscale],
        backingPackage: "xinntao/Real-ESRGAN (Swift/MLX port)",
        packageLicense: "BSD-3-Clause",
        maintainers: ["Xintao Wang et al."],
        notes: "One picture in, the same picture up to four times wider and higher out. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: RealESRGANSDK(), ui: RealESRGANUI(), descriptor: descriptor)
    }
}

nonisolated struct RealESRGANSDK: ModelSDK {
    let id = "realesrgan"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .upscale && model.source == .mlx && model.hfModelId == RealESRGANCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        // A workflow row can name these; the model has no use for them, so they are refused and not ignored.
        let unused = [("seed", config.seed != nil), ("width", config.width != nil), ("height", config.height != nil), ("steps", config.steps != nil)]
        if let setting = unused.first(where: \.1)?.0 { throw StageError.unsupportedSetting(setting: setting) }
        return RealESRGANStage(modelID: model.id, scale: config.scale ?? SeedVR2SDK.defaultScale)
    }
}

/// `image → image`, `scale` times wider and higher.
nonisolated struct RealESRGANStage: PipelineStage {
    typealias Enlarge = @Sendable (CGImage, Int, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = RealESRGANCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    let scale: Int
    private let enlarge: Enlarge

    init(modelID: String, scale: Int, enlarge: Enlarge? = nil) {
        id = "realesrgan.\(modelID)"
        self.scale = scale
        self.enlarge = enlarge ?? { image, scale, progress in
            try await RealESRGANEngine.enlarge(image, scale: scale, modelDirectory: ModelStore.shared.directory(forModelID: modelID),
                                               progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await enlarge(media.cgImage, scale, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct RealESRGANUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { RealESRGANSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(RealESRGANRunView(entry: model, model: RealESRGANRunModel { scale in
            LeasingStage.perRun(stage, config: StageConfig(scale: scale)) { _ in RealESRGANStage(modelID: model.id, scale: scale) }
        }))
    }
}
