import CoreGraphics
import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4e: the engine, stage and SDK.
struct Trellis2EngineTests {
    static func catalogEntry() throws -> ModelEntry {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        return try #require(catalog.domains.flatMap(\.allModels).first { $0.hfModelId == Trellis2Checkpoint.repository })
    }

    /// A folder whose files have the pinned sizes (sparse, so no disk is used).
    static func fakeCheckpoint() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("trellis2-fake-\(UUID().uuidString)")
        for component in Trellis2Checkpoint.components {
            let file = root.appendingPathComponent(component.path)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: file.path, contents: nil)
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: UInt64(component.bytes))
            try handle.close()
        }
        return root
    }

    static func image() throws -> ImageMedia {
        let context = try #require(CGContext(data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 32,
                                             space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        return ImageMedia(cgImage: try #require(context.makeImage()))
    }

    @Test func theCatalogEntryResolvesToTheStage() throws {
        let model = try Self.catalogEntry()
        #expect(model.runnerKind == .mesh)
        #expect(Trellis2SDK().claim(model) == .exact)
        var config = StageConfig()
        config.seed = 7
        let stage = try #require(try Trellis2SDK().makeStage(for: model, config: config) as? Trellis2Stage)
        #expect(stage.settings == Trellis2Engine.Settings(seed: 7, textureSize: 1024, faceTarget: 200_000))
        #expect(stage.accepts == .image && stage.produces == .mesh)
    }

    @Test(arguments: ["width", "height", "steps", "scale", "quantize"])
    func unsupportedSettingsAreRefusedByName(_ name: String) throws {
        let model = try Self.catalogEntry()
        var config = StageConfig()
        switch name {
        case "width": config.width = 512
        case "height": config.height = 512
        case "steps": config.steps = 20
        case "scale": config.scale = 2
        default: config.quantize = 8
        }
        do {
            _ = try Trellis2SDK().makeStage(for: model, config: config)
            Issue.record("\(name) was accepted")
        } catch StageError.unsupportedSetting(let setting) {
            #expect(setting == name)
        }
    }

    @Test func settingsOutOfRangeAreRefused() {
        #expect(throws: StageError.self) { try Trellis2Engine.Settings(textureSize: 1000).validated() }
        #expect(throws: StageError.self) { try Trellis2Engine.Settings(textureSize: 4096).validated() }
        #expect(throws: StageError.self) { try Trellis2Engine.Settings(faceTarget: 10).validated() }
        #expect((try? Trellis2Engine.Settings(textureSize: 512, faceTarget: 50_000).validated()) != nil)
    }

    @Test func progressWeightsCoverTheRun() {
        let total = Trellis2Engine.Step.allCases.reduce(0) { $0 + $1.weight }
        #expect(abs(total - 1) < 1e-9)
        #expect(Trellis2Engine.Step.prepare.overall(0) == 0)
        #expect(abs(Trellis2Engine.Step.bake.overall(1) - 1) < 1e-9)
    }

    @Test func aMissingCheckpointIsAnInstallError() async throws {
        let stage = Trellis2Stage(directory: FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString),
                                  settings: .init())
        await #expect(throws: InstallError.self) { _ = try await stage.run(.image(Self.image()), progress: { _ in }) }
    }

    @Test func aMacWithTooLittleMemoryIsRefusedBeforeLoading() async throws {
        let directory = try Self.fakeCheckpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        var stage = Trellis2Stage(directory: directory, settings: .init())
        stage.budget = MemoryBudget(capacityBytes: 2 * 1_073_741_824)
        stage.run = { _, _, _, _ in Issue.record("ran without room"); return Data() }
        do {
            _ = try await stage.run(.image(Self.image()), progress: { _ in })
            Issue.record("no refusal")
        } catch StageError.insufficientRAM(let required, let available) {
            #expect(required == 4 && available == 2)
        }
    }

    /// The booking is held for the run and returned afterwards, also when the run is cancelled; a cancelled run
    /// returns no GLB.
    @Test func theBookingCoversTheRunAndIsReturnedOnCancel() async throws {
        let directory = try Self.fakeCheckpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let budget = MemoryBudget(capacityBytes: 16 * 1_073_741_824)
        var stage = Trellis2Stage(directory: directory, settings: .init())
        stage.budget = budget
        stage.run = { _, _, _, progress in
            progress(0.5)
            #expect(budget.ledgerItems().map(\.bytes).reduce(0, +) == Trellis2Stage.bookingBytes)
            return Data("glTF".utf8)
        }
        let output = try await stage.run(.image(Self.image()), progress: { _ in })
        guard case .mesh(let data) = output else { Issue.record("not a mesh"); return }
        #expect(data == Data("glTF".utf8))
        #expect(budget.ledgerItems().isEmpty)

        stage.run = { _, _, _, _ in
            while true { try Task.checkCancellation(); Thread.sleep(forTimeInterval: 0.01) }
        }
        let task = Task { try await stage.run(.image(Self.image()), progress: { _ in }) }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        await #expect(throws: CancellationError.self) { _ = try await task.value }
        #expect(budget.ledgerItems().isEmpty)
    }

    @Test func aTextStageInputIsRefused() async throws {
        let stage = Trellis2Stage(directory: FileManager.default.temporaryDirectory, settings: .init())
        await #expect(throws: StageError.self) { _ = try await stage.run(.text("a car"), progress: { _ in }) }
    }
}

/// The engine draws the reference's noise: seed 42, sparse then shape then texture (`dump_flows.py`). Set
/// `TEST_RUNNER_TRELLIS2_FLOW_REFERENCE`.
struct Trellis2EngineNoiseTests {
    static var folder: URL? { ProcessInfo.processInfo.environment["TRELLIS2_FLOW_REFERENCE"].map { URL(fileURLWithPath: $0) } }

    @Test(.enabled(if: folder != nil))
    func seed42DrawsTheReferenceNoise() throws {
        let base = try #require(Self.folder)
        func load(_ name: String) throws -> MLXArray { try MLX.loadArray(url: base.appendingPathComponent(name)) }
        let random = MLXRandom.RandomState(seed: 42)
        let sparse = MLXRandom.normal([1, 8, 16, 16, 16], key: random).asType(.bfloat16)
        let n = try load("coords.npy").dim(0)
        let shape = MLXRandom.normal([n, 32], key: random).asType(.bfloat16)
        let texture = MLXRandom.normal([n, 32], key: random).asType(.bfloat16)
        for (got, name) in [(sparse, "ss-noise.npy"), (shape, "shape-noise.npy"), (texture, "tex-noise.npy")] {
            let difference = try MLXErrorGuard.item(abs(got.asType(.float32) - load(name)).max(), as: Float.self)
            #expect(difference == 0, "\(name)")
        }
    }
}

/// End to end on the real checkpoint: the RGBA car → a GLB, with time and peak memory. Set
/// `TEST_RUNNER_TRELLIS2_WEIGHTS` (the full pinned layout, BiRefNet included), `TEST_RUNNER_TRELLIS2_PREPROCESS_REFERENCE`
/// (holds `car-alpha.png`). The sandboxed test host cannot write outside its container, so the GLB is not saved.
struct Trellis2EngineEndToEndTests {
    static let env = ProcessInfo.processInfo.environment
    static var ready: Bool { env["TRELLIS2_WEIGHTS"] != nil && env["TRELLIS2_PREPROCESS_REFERENCE"] != nil }

    @Test(.enabled(if: ready))
    func theCarBecomesATexturedGLB() async throws {
        let directory = URL(fileURLWithPath: try #require(Self.env["TRELLIS2_WEIGHTS"]))
        let photo = URL(fileURLWithPath: try #require(Self.env["TRELLIS2_PREPROCESS_REFERENCE"]))
            .appendingPathComponent("car-alpha.png")
        let stage = Trellis2Stage(directory: directory, settings: .init())
        let image = try TripoSplatImage.readImage(photo)
        let steps = StepLog()
        var timed = stage
        timed.run = { image, directory, settings, progress in
            try Trellis2Engine.generate(image: image.cgImage, directory: directory, settings: settings) { step, fraction in
                steps.record(step)
                progress(step.overall(fraction))
            }
        }
        GPU.resetPeakMemory()
        let start = Date()
        let output = try await timed.run(.image(ImageMedia(cgImage: image)), progress: { _ in })
        guard case .mesh(let glb) = output else { Issue.record("not a mesh"); return }
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        print("TRELLIS2-E2E", glb.count, "bytes", String(format: "%.0fs", Date().timeIntervalSince(start)),
              "GPU peak", String(format: "%.2f GB", Double(GPU.peakMemory) / 1e9),
              "process max RSS", String(format: "%.2f GB", Double(usage.ru_maxrss) / 1e9))
        print("TRELLIS2-E2E steps", steps.summary())
        #expect(glb.prefix(4) == Data("glTF".utf8))
        #expect(glb.count > 1_000_000)
        #expect(Double(GPU.peakMemory) < Double(Trellis2Stage.bookingBytes))
    }

    final class StepLog: @unchecked Sendable {
        private let lock = NSLock()
        private var current: Trellis2Engine.Step?
        private var started = Date()
        private var seconds: [(Trellis2Engine.Step, Double)] = []

        func record(_ step: Trellis2Engine.Step) {
            lock.lock(); defer { lock.unlock() }
            guard step != current else { return }
            if let current { seconds.append((current, Date().timeIntervalSince(started))) }
            current = step
            started = Date()
        }

        func summary() -> String {
            lock.lock(); defer { lock.unlock() }
            var all = seconds
            if let current { all.append((current, Date().timeIntervalSince(started))) }
            return all.map { "\($0.0)=\(String(format: "%.0fs", $0.1))" }.joined(separator: " ")
        }
    }
}
