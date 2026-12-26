import Foundation
import SwiftUI

/// NAFNet: puts colours on a black and white photo.
enum NAFNetModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "nafnet",
        displayName: "NAFNet (photo noise removal)",
        modalities: ["image"],
        modelTypes: [.denoise],
        backingPackage: "megvii-research/NAFNet (Swift/MLX port, after xocialize/mlx-nafnet-swift)",
        packageLicense: "MIT",
        maintainers: ["Liangyu Chen et al."],
        notes: "One photo in, the same photo with less noise out, at its own size. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: NAFNetSDK(), ui: NAFNetUI(), descriptor: descriptor)
    }
}

nonisolated struct NAFNetSDK: ModelSDK {
    let id = "nafnet"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .denoise && model.source == .mlx && model.hfModelId == NAFNetCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { NAFNetStage(modelID: model.id) }
}

/// `image → image`: the same photo in colour.
nonisolated struct NAFNetStage: PipelineStage {
    typealias Denoise = @Sendable (CGImage, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = NAFNetCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    private let denoise: Denoise

    init(modelID: String, denoise: Denoise? = nil) {
        id = "nafnet.\(modelID)"
        self.denoise = denoise ?? { image, progress in
            try await NAFNetEngine.denoise(image, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await denoise(media.cgImage, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct NAFNetUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { NAFNetSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(NAFNetRunView(entry: model, stage: stage))
    }
}
