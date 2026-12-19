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

    static func output() -> Trellis2Engine.Output {
        Trellis2Engine.Output(glb: Data("glTF".utf8),
                              mesh: Trellis2UVMesh(vertices: [], faces: [], uvs: [], chartIDs: [], stats: [:]),
                              texture: Trellis2Texture.Baked(size: 0, baseColor: [], metallicRoughness: [], coverage: [], stats: [:]))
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
        stage.run = { _, _, _, _ in Issue.record("ran without room"); throw CancellationError() }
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
            progress(.shape, 0.5)
            #expect(budget.ledgerItems().map(\.bytes).reduce(0, +) == Trellis2Stage.bookingBytes)
            return Self.output()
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
/// (holds `car-alpha.png`). With `TEST_RUNNER_TRELLIS2_E2E_REFERENCE` (holds `car-alpha.glb`, mlx-spatial's own run on the
/// same image, `RSI/trellis2-reference/e2e/`) it is also the AM5 golden: the flows match the reference to a tolerance,
/// not bit for bit, so the GLBs are compared by their geometry and textures rather than byte for byte. The sandboxed
/// test host cannot write outside its container, so the GLB is not saved.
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
                progress(step, fraction)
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

        guard let folder = Self.env["TRELLIS2_E2E_REFERENCE"] else { return }
        let reference = try GLBStats(Data(contentsOf: URL(fileURLWithPath: folder).appendingPathComponent("car-alpha.glb")))
        let got = try GLBStats(glb)
        print("TRELLIS2-GOLDEN vertices", got.vertices, "vs", reference.vertices, "faces", got.faces, "vs", reference.faces,
              "min", got.minimum, "vs", reference.minimum, "max", got.maximum, "vs", reference.maximum,
              "images", got.imageBytes, "vs", reference.imageBytes, "GLB", glb.count, "vs", reference.size)
        #expect(abs(Double(got.faces - reference.faces)) / Double(reference.faces) < 0.02)
        #expect(abs(Double(got.vertices - reference.vertices)) / Double(reference.vertices) < 0.05)
        for axis in 0..<3 {
            #expect(abs(got.minimum[axis] - reference.minimum[axis]) < 0.01, "min \(axis)")
            #expect(abs(got.maximum[axis] - reference.maximum[axis]) < 0.01, "max \(axis)")
        }
        #expect(got.imageBytes.count == 2)
        for (a, b) in zip(got.imageBytes, reference.imageBytes) { #expect(abs(Double(a - b)) / Double(b) < 0.15) }
    }

    /// Totals over a GLB's primitives: vertices, faces, the position bounds and the embedded image sizes.
    struct GLBStats {
        var size = 0, vertices = 0, faces = 0
        var minimum = [Double](repeating: .infinity, count: 3), maximum = [Double](repeating: -.infinity, count: 3)
        var imageBytes: [Int] = []

        struct Malformed: Error {}

        init(_ data: Data) throws {
            size = data.count
            let bytes = [UInt8](data)
            func word(_ at: Int) -> Int { Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24 }
            guard bytes.count > 20, word(0) == 0x4654_6C67,
                  let json = try JSONSerialization.jsonObject(with: Data(bytes[20..<(20 + word(12))])) as? [String: Any],
                  let accessors = json["accessors"] as? [[String: Any]], let views = json["bufferViews"] as? [[String: Any]],
                  let meshes = json["meshes"] as? [[String: Any]] else { throw Malformed() }
            for mesh in meshes {
                for primitive in mesh["primitives"] as? [[String: Any]] ?? [] {
                    guard let attributes = primitive["attributes"] as? [String: Int], let p = attributes["POSITION"],
                          let count = accessors[p]["count"] as? Int,
                          let low = accessors[p]["min"] as? [Double], let high = accessors[p]["max"] as? [Double],
                          let i = primitive["indices"] as? Int, let indices = accessors[i]["count"] as? Int else { throw Malformed() }
                    vertices += count
                    faces += indices / 3
                    for axis in 0..<3 { minimum[axis] = min(minimum[axis], low[axis]); maximum[axis] = max(maximum[axis], high[axis]) }
                }
            }
            for image in json["images"] as? [[String: Any]] ?? [] {
                guard let v = image["bufferView"] as? Int, let length = views[v]["byteLength"] as? Int else { throw Malformed() }
                imageBytes.append(length)
            }
        }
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
