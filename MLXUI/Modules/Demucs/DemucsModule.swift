import Foundation
import SwiftUI

/// HTDemucs: splits a song into the singing and the rest.
enum DemucsModule: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "demucs",
        displayName: "HTDemucs (vocals and instrumental)",
        modalities: ["audio"],
        modelTypes: [.separate],
        backingPackage: "facebookresearch/demucs (Swift/MLX port, after xocialize/demucs-mlx-swift)",
        packageLicense: "MIT",
        maintainers: ["Alexandre Défossez et al."],
        notes: "A song in, two stereo files out: the singing and everything else. Claims the pinned entry only."
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: DemucsSDK(), ui: DemucsUI(), descriptor: descriptor)
    }
}

nonisolated struct DemucsSDK: ModelSDK {
    let id = "demucs"

    static func claims(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .separate && model.source == .mlx && model.hfModelId == DemucsCheckpoint.repository ? .exact : .no
    }

    func claim(_ model: ModelEntry) -> ClaimScore { Self.claims(model) }

    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage { DemucsStage(modelID: model.id) }
}

/// `text → text`, as `RIFEStage` is: the path of a song in, the path of the folder with its `DemucsTracks` out. `AudioBuffer` has one channel
/// and one sound, and this has two of each.
nonisolated struct DemucsStage: PipelineStage {
    typealias Split = @Sendable (URL, DemucsTracks, @Sendable (Double) -> Void) async throws -> Void

    let id: String
    let name = DemucsCheckpoint.display
    var accepts: MediaKind { .text }
    var produces: MediaKind { .text }
    private let split: Split

    init(modelID: String, split: Split? = nil) {
        id = "demucs.\(modelID)"
        self.split = split ?? { song, tracks, progress in
            try await DemucsEngine.split(song, into: tracks, modelDirectory: ModelStore.shared.directory(forModelID: modelID), progress: progress)
        }
    }

    func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
        try require(input, .text)
        guard case let .text(path) = input else { throw StageError.kindMismatch(expected: .text, got: input.kind) }
        let tracks = DemucsTracks.temporary()
        do {
            try await MLXErrorGuard.guardedRun { try await split(URL(fileURLWithPath: path), tracks, progress) }
        } catch {
            try? FileManager.default.removeItem(at: tracks.folder)
            throw error
        }
        return .text(tracks.folder.path)
    }
}

struct DemucsUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { DemucsSDK.claims(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(DemucsRunView(entry: model, stage: LeasingStage.perRun(stage, config: StageConfig()) { _ in DemucsStage(modelID: model.id) }))
    }
}
