import Foundation

/// Photo → textured GLB. Books its whole run on the shared `MemoryBudget` (one booking held from the first model load
/// to the GLB, the ForcedAligner pattern), refuses a Mac whose budget cannot hold it, and takes the checkpoint folder so
/// tests can point it anywhere.
nonisolated struct Trellis2Stage: PipelineStage {
    let id = "trellis2"
    let name = "TRELLIS.2"
    let accepts = MediaKind.image
    let produces = MediaKind.mesh
    let directory: URL
    let settings: Trellis2Engine.Settings
    var budget: MemoryBudget = .shared
    var maxWait: Duration = MemoryBudget.defaultMaxWait

    /// Measured on real weights (AM-T, journal 2026-879): a cut-out photo peaks at 2.7 GiB of MLX memory, an opaque one at
    /// 5.2 GiB (background removal adds BiRefNet), and preparing a 4096 x 4096 opaque photo at 6.1 GB of process memory.
    /// Booked at 6 GiB to cover the opaque path; AM4e's 4 GiB came from the car alone.
    static let bookingBytes: Int64 = 6 * 1_073_741_824

    typealias StepProgress = @Sendable (Trellis2Engine.Step, Double) -> Void
    typealias Run = @Sendable (_ image: ImageMedia, _ directory: URL, _ settings: Trellis2Engine.Settings,
                               _ progress: @escaping StepProgress) throws -> Trellis2Engine.Output
    /// The work inside the booking; tests pass their own.
    var run: Run = { image, directory, settings, progress in
        try Trellis2Engine.generate(image: image.cgImage, directory: directory, settings: settings) { progress($0, $1) }
    }

    private nonisolated final class Booking: MemoryBudgetParticipant {
        func evictLeastRecentlyUsed() async -> Bool { false }
    }
    private static let bookingOwner = Booking()

    @concurrent func run(_ input: Media, progress: @escaping @Sendable (Double) -> Void) async throws -> Media {
        try require(input, .image)
        guard case .image(let image) = input else { throw StageError.kindMismatch(expected: .image, got: input.kind) }
        progress(0)
        let output = try await generate(image) { step, fraction in progress(step.overall(fraction)) }
        progress(1)
        return .mesh(output.glb)
    }

    /// The Run window's entry: the GLB with the mesh and textures for its preview, and step-by-step progress.
    @concurrent func generate(_ image: ImageMedia, progress: @escaping StepProgress) async throws -> Trellis2Engine.Output {
        let settings = try settings.validated()
        try Task.checkCancellation()
        try ModelFileSelector.validatePinnedLayout(Trellis2Checkpoint.components, in: directory)
        guard Self.bookingBytes <= budget.capacityBytes else {
            throw StageError.insufficientRAM(requiredGB: Double(Self.bookingBytes) / 1_073_741_824,
                                             availableGB: Double(budget.capacityBytes) / 1_073_741_824)
        }
        let holder = MemoryBudget.RunWindowScope.holder ?? .flow
        let label = directory.path
        let reservation: MemoryBudget.Reservation
        do {
            reservation = try await budget.reserveBounded(bytes: Self.bookingBytes, for: Self.bookingOwner, label: label,
                                                          maxWait: maxWait, pinned: .access(for: holder))
        } catch let error as MemoryBudget.WaitError {
            try Task.checkCancellation()
            throw error
        }
        let hold = budget.hold(reservation, label: label, holder: holder)
        budget.commit(reservation)
        defer {
            budget.release(reservation)
            hold.release()
        }
        // AM-T: hold MLX's 1 GiB buffer-cache cap for the run (BCC-1). A flow row and a leased run already hold it and this
        // nests; the Run window calls here directly, and without it the pool grew to a 13 GB process peak on the car.
        let output = try await ServeMLXMemory.shared.scoped { try run(image, directory, settings, progress) }
        try Task.checkCancellation()
        return output
    }
}

nonisolated struct Trellis2SDK: ModelSDK {
    let id = "trellis2"

    func claim(_ model: ModelEntry) -> ClaimScore {
        model.runnerKind == .mesh && model.source == .mlx && model.family == "trellis2" &&
            model.hfModelId == Trellis2Checkpoint.repository ? .exact : .no
    }

    /// Seed, texture size and face target are honoured; width, height, steps, scale and quantize are refused by name.
    func makeStage(for model: ModelEntry, config: StageConfig) throws -> any PipelineStage {
        if config.width != nil || config.height != nil {
            throw StageError.unsupportedSetting(setting: config.width != nil ? "width" : "height")
        }
        if config.steps != nil { throw StageError.unsupportedSetting(setting: "steps") }
        if config.scale != nil { throw StageError.unsupportedSetting(setting: "scale") }
        if config.quantize != nil { throw StageError.unsupportedSetting(setting: "quantize") }
        var settings = Trellis2Engine.Settings()
        if let seed = config.seed { settings.seed = seed }
        if let size = config.meshTextureSize { settings.textureSize = size }
        if let faces = config.meshFaceTarget { settings.faceTarget = faces }
        settings = try settings.validated()
        return Trellis2Stage(directory: ModelStore.shared.directory(forHFModelID: model.hfModelId), settings: settings)
    }
}
