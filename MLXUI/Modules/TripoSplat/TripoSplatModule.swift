import Foundation
import SwiftUI

nonisolated struct TripoSplatSDK: ModelSDK {
    let id = "triposplat"

    func claim(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .splat && model.source == .mlx && model.family == "triposplat" &&
            model.hfModelId == TripoSplatCheckpoint.repository ? .exact : .no
    }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        TripoSplatStage(directory: ModelStore.shared.directory(forHFModelID: model.hfModelId), seed: config.seed ?? 42)
    }
}

struct TripoSplatUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { TripoSplatSDK().claim(model) }
    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(TripoSplatRunView(stage: stage))
    }
}

enum TripoSplatModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "triposplat", displayName: "TripoSplat", modalities: ["image", "file"], modelTypes: [.splat],
        backingPackage: "TripoSplat (Swift MLX port)", packageLicense: "MIT / DINOv3 / Apache-2.0",
        maintainers: ["VAST"], notes: "Reconstruct one foreground object as a binary Gaussian splat.")
    static func register(into registry: ModelRegistry) {
        registry.add(sdk: TripoSplatSDK(), ui: TripoSplatUI(), descriptor: descriptor)
    }
}
