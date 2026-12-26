import Foundation
import SwiftUI

/// DDColor: puts colours on a black and white photo.
enum DDColorModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "ddcolor",
        displayName: "DDColor (photo coloring)",
        modalities: ["image"],
        modelTypes: [.colorize],
        backingPackage: "piddnad/DDColor (Swift/MLX port, after xocialize/mlx-ddcolor-swift)",
        packageLicense: "Apache-2.0",
        maintainers: ["Xiaoyang Kang et al."],
        notes: "One photo in, the same photo with guessed colors out, at its own size. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: DDColorSDK(), ui: DDColorUI(), descriptor: descriptor)
    }
}

nonisolated struct DDColorSDK: ModelSDK {
    let id = "ddcolor"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .colorize && model.source == .mlx && model.hfModelId == DDColorCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { DDColorStage(modelID: model.id) }
}

/// `image → image`: the same photo in colour.
nonisolated struct DDColorStage: PipelineStage {
    typealias Colorize = @Sendable (CGImage, @Sendable (Double) -> Void) async throws -> CGImage

    let id: String
    let name = DDColorCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .image }
    private let colorize: Colorize

    init(modelID: String, colorize: Colorize? = nil) {
        id = "ddcolor.\(modelID)"
        self.colorize = colorize ?? { image, progress in
            try await DDColorEngine.colorize(image, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let result = try await MLXErrorGuard.guardedRun { try await colorize(media.cgImage, progress) }
        return .image(ImageMedia(cgImage: result))
    }
}

struct DDColorUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { DDColorSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(DDColorRunView(entry: model, stage: stage))
    }
}
