import Foundation
import SwiftUI

/// SCUNet: takes the noise out of a photo.
enum SCUNetModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "scunet",
        displayName: "SCUNet (photo noise removal)",
        modalities: ["image"],
        modelTypes: [.denoise],
        backingPackage: "cszn/SCUNet (Swift/MLX port)",
        packageLicense: "Apache-2.0",
        maintainers: ["Kai Zhang et al."],
        notes: "One photo in, the same photo with less noise out, at its own size. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: SCUNetSDK(), ui: SCUNetUI(), descriptor: descriptor)
    }
}

nonisolated struct SCUNetSDK: ModelSDK {
    let id = "scunet"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .denoise && model.source == .mlx && model.hfModelId == SCUNetCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { SCUNetStage(modelID: model.id) }
}

/// `image → image`: the same photo without its noise.
nonisolated struct SCUNetStage: PipelineStage {
    typealias Denoise = @Sendable (CGImage, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = SCUNetCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    private let denoise: Denoise

    init(modelID: String, denoise: Denoise? = nil) {
        id = "scunet.\(modelID)"
        self.denoise = denoise ?? { image, progress in
            try await SCUNetEngine.denoise(image, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await denoise(media.cgImage, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct SCUNetUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { SCUNetSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(SCUNetRunView(entry: model, stage: stage))
    }
}
