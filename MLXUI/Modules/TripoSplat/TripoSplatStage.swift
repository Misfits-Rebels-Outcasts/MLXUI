import Foundation

nonisolated struct TripoSplatStage: PipelineStage {
    let id = "triposplat"
    let name = "TripoSplat"
    let accepts = MediaKind.image
    let produces = MediaKind.splat
    let directory: URL
    let seed: UInt64

    @concurrent func run(_ input: Media, progress: @escaping @Sendable (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case .image(let image) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        try Task.checkCancellation()
        try ModelFileSelector.validatePinnedLayout(TripoSplatCheckpoint.components, in: directory)
        progress(0)
        let data = try TripoSplatEngine.generate(image: image.cgImage, directory: directory, seed: seed) { step, total in
            progress(0.1 + 0.8 * Double(step) / Double(total))
        }
        try Task.checkCancellation()
        progress(1)
        return .splat(data)
    }
}
