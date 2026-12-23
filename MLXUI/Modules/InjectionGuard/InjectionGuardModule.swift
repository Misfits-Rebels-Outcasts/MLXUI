import SwiftUI

/// Prompt Injection Guard: a ModernBERT encoder with a two-label head. Text in, one injection score out.
enum InjectionGuardModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "injection-guard",
        displayName: "Prompt Injection Guard",
        modalities: ["text"],
        modelTypes: [.decision],
        backingPackage: "ml-explore/mlx-swift",
        packageLicense: "MIT",
        maintainers: ["Apple MLX"],
        notes: """
        Scores how likely a text is to contain a prompt injection. Uses the shared ModernBERT encoder and a small head; \
        long texts are read in overlapping 2,048-token windows. Claims the pinned Horizon-Labs checkpoint only.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: InjectionGuardSDK(), ui: InjectionGuardUI(), descriptor: descriptor)
    }
}

struct InjectionGuardUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { InjectionGuardSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(InjectionGuardRunView(modelDisplayName: model.displayName, license: model.license, modelID: model.id))
    }
}
