import CoreGraphics
import Foundation
import SwiftUI

/// Fara1.5 4B: looks at a picture of a web page and says what to do next.
enum FaraModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "fara",
        displayName: "Fara1.5 (web pages, one step at a time)",
        modalities: ["text", "image"],
        modelTypes: [.vision],
        backingPackage: "ml-explore/mlx-swift-lm",
        packageLicense: "MIT",
        maintainers: ["Microsoft Research", "Apple MLX"],
        notes: """
        A screenshot and a goal in, one suggested step out, through mlx-swift-lm's qwen3_5 vision runner and Microsoft's own \
        prompt. The screenshot half suggests only. The Browse half acts in a web view of its own, on listed sites, and asks before \
        anything that could submit, buy or send. Claims the pinned entry only.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: FaraSDK(), ui: FaraUI(), descriptor: descriptor)
    }
}

/// `StageBooksOwnWeights`: the engine leases its container from `ModelContainerPool.vlm`.
nonisolated struct FaraSDK: ModelSDK, StageBooksOwnWeights {
    let id = "fara"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .webagent && model.source == .mlx && model.hfModelId == FaraCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        FaraStage(modelID: model.id, goal: config.prompt)
    }
}

/// `image → text`: the model's reply, checked to hold one readable step. `FaraStep(reply:)` reads it again on the other side,
/// because no `Media` case holds a step.
nonisolated struct FaraStage: PipelineStage {
    typealias Reply = @Sendable (String, CGImage) async throws -> String

    let id: String
    let name = FaraCheckpoint.display
    var accepts: MediaKind { .image }
    var produces: MediaKind { .text }
    let goal: String?
    private let reply: Reply

    init(modelID: String, goal: String?, reply: Reply? = nil) {
        id = "fara.\(modelID)"
        self.goal = goal
        self.reply = reply ?? { goal, image in
            try await FaraEngine.reply(goal: goal, image: image, modelDirectory: ModelStore.shared.directory(forModelID: modelID))
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case let .image(media) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        let goal = try FaraEngine.checkedGoal(goal)
        progress(0.05)
        let text = try await reply(goal, media.cgImage)
        _ = try FaraStep(reply: text)
        progress(1)
        return .text(text)
    }
}

struct FaraUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { FaraSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(FaraRunView(entry: model, handedStage: stage))
    }
}
