import CoreGraphics
import Foundation
import SwiftUI

/// Unlimited-SVG: redraws a picture as an SVG file.
enum SVGModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "unlimited-svg",
        displayName: "Unlimited-SVG (picture to SVG)",
        modalities: ["image", "text"],
        modelTypes: [.vectorize],
        backingPackage: "baidu/Unlimited-SVG (Swift/MLX port on Modules/DeepSeekOCR, after Blaizzy/mlx-vlm)",
        packageLicense: "MIT",
        maintainers: ["Baidu ERNIE Multimodal Team"],
        notes: "A picture in, the text of an SVG file out. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: SVGSDK(), ui: SVGUI(), descriptor: descriptor)
    }
}

nonisolated struct SVGSDK: ModelSDK {
    let id = "unlimited-svg"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .vectorize && model.source == .mlx && model.hfModelId == SVGCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { SVGStage(modelID: model.id, variety: 0) }
}

/// `image → text`: the text is a whole SVG file, checked.
nonisolated struct SVGStage: PipelineStage {
    typealias Draw = @Sendable (CGImage, Float, @Sendable (Double) -> Void) async throws -> String

    let id: String
    let name = SVGCheckpoint.display
    let variety: Float
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }
    private let draw: Draw

    init(modelID: String, variety: Float, draw: Draw? = nil) {
        id = "unlimited-svg.\(modelID)"
        self.variety = variety
        self.draw = draw ?? { picture, variety, progress in
            try await SVGEngine.draw(picture, variety: variety, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        return .text(try await MLXErrorGuard.guardedRun { try await draw(media.cgImage, variety, progress) })
    }
}

struct SVGUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { SVGSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(SVGRunView(entry: model, model: SVGRunModel { variety in
            LeasingStage.perRun(stage, config: StageConfig()) { _ in SVGStage(modelID: model.id, variety: variety) }
        }))
    }
}
