import Foundation
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM-W: the `Reconstruct Mesh` row (TR-0 Q5, Boo, 2026-12-18; SPEC-Q271).
@MainActor
struct Trellis2WorkflowWiringTests {
    private var input: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat/cube.png")
    }

    /// Stands in for the real stage; records the config it was built with and counts runs.
    nonisolated final class Recorder: @unchecked Sendable {
        private let lock = NSLock()
        private var _runs = 0
        private var _configs: [StageConfig] = []
        var runs: Int { lock.withLock { _runs } }
        var configs: [StageConfig] { lock.withLock { _configs } }
        func built(_ config: StageConfig) { lock.withLock { _configs.append(config) } }
        func ran() { lock.withLock { _runs += 1 } }
    }

    nonisolated private struct FixtureStage: PipelineStage {
        let recorder: Recorder
        let id = "trellis2-fixture", name = "TRELLIS.2"
        let accepts = MediaKind.image, produces = MediaKind.mesh
        func run(_ input: Media, progress: @escaping @Sendable (Double) -> Void) async throws -> Media {
            try require(input, .image)
            recorder.ran()
            return .mesh(Data("glTF".utf8) + Data(repeating: 9, count: 12))
        }
    }

    private func executor(_ root: URL, _ entry: ModelEntry, _ recorder: Recorder) -> RealExecutor {
        RealExecutor(workspace: FlowWorkspace(root: root), flowID: "trellis2", blobDirectory: root,
                     makeModelStage: { _, config in recorder.built(config); return FixtureStage(recorder: recorder) },
                     installedModelIDs: [entry.id], catalog: [entry])
    }

    private var image: Asset { Asset(items: [Item(kind: .image, value: nil, path: input, sourceText: nil)]) }

    @Test func theTaskBridgeAndManifestAgree() throws {
        let entry = try ModelSmoke.catalogEntry(Trellis2Checkpoint.repository)
        let desc = try #require(TaskCatalog.get("Reconstruct Mesh"))
        #expect(desc.refName == "engines.trellis2.reconstruct" && desc.taskClass == .model)
        #expect(TaskModels.runnerKind(forTask: "Reconstruct Mesh") == .mesh)
        #expect(TaskModels.isServedByExecutor("Reconstruct Mesh"))
        let bridge = try #require(CatalogBridge.entry(for: "TRELLIS.2"))
        #expect(bridge.pinnedID == entry.hfModelId && bridge.equivalence == .same && bridge.manifestFile == "trellis2.json")
        let manifest = try #require(CuratedManifest.load(manifestFile: "trellis2.json"))
        #expect(manifest.id == entry.hfModelId && manifest.tasks == ["Reconstruct Mesh"])
        #expect(Set(manifest.settings.keys) == Set(RealExecutor.meshSettingKeys))
        #expect(manifest.resources?.ramGB == entry.ramGB)
        #expect(manifest.resources?.diskGB == entry.downloadSizeGB)
        #expect(manifest.settings["texture_size"]?.defaultValue?.settingString == String(Trellis2Engine.Settings().textureSize))
        #expect(manifest.settings["face_target"]?.defaultValue?.settingString == String(Trellis2Engine.Settings().faceTarget))
        #expect(RowSettingKeys.menu(for: Row(task: "Reconstruct Mesh", model: "TRELLIS.2"), catalog: [entry])
            == RealExecutor.meshSettingKeys)
    }

    /// The other image-to-3D pool is untouched.
    @Test func theSplatRowIsUnchanged() {
        #expect(TaskModels.runnerKind(forTask: "Reconstruct Splat") == .splat)
        #expect(CatalogBridge.entry(for: "TripoSplat")?.manifestFile == "triposplat.json")
    }

    @Test func aOneRowFlowWritesAGLBWithTheRowsSettings() async throws {
        let entry = try ModelSmoke.catalogEntry(Trellis2Checkpoint.repository)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let recorder = Recorder()
        let result = try await executor(root, entry, recorder).execute(
            path: "1", row: Row(task: "Reconstruct Mesh", model: "TRELLIS.2",
                                settings: "seed=7; texture_size=512; face_target=50000"),
            inputs: [image])
        let item = try #require(result.items.first)
        #expect(item.kind == .file)
        let url = try #require(item.path)
        #expect(url.pathExtension == "glb")
        #expect(try Data(contentsOf: url).prefix(4) == Data("glTF".utf8))
        let config = try #require(recorder.configs.first)
        #expect(config.seed == 7 && config.meshTextureSize == 512 && config.meshFaceTarget == 50_000)
        let stage = try #require(try Trellis2SDK().makeStage(for: entry, config: config) as? Trellis2Stage)
        #expect(stage.settings == Trellis2Engine.Settings(seed: 7, textureSize: 512, faceTarget: 50_000))
    }

    @Test(arguments: ["width=512", "steps=4", "texture_size=1000", "face_target=5", "seed=-1", "a car"])
    func badSettingsAreRefusedBeforeAnyLoad(_ settings: String) async throws {
        let entry = try ModelSmoke.catalogEntry(Trellis2Checkpoint.repository)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let recorder = Recorder()
        await #expect(throws: (any Error).self) {
            _ = try await executor(root, entry, recorder).execute(
                path: "1", row: Row(task: "Reconstruct Mesh", model: "TRELLIS.2", settings: settings), inputs: [image])
        }
        #expect(recorder.runs == 0)
    }

    /// Through the caching wrapper a real Run uses: the second identical run reuses the first one's GLB.
    @Test func theSecondRunIsACacheHit() async throws {
        let entry = try ModelSmoke.catalogEntry(Trellis2Checkpoint.repository)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("trellis2-cache-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let recorder = Recorder()
        let caching = CachingExecutor(inner: executor(base, entry, recorder),
                                      store: FlowCacheStore(root: base.appendingPathComponent("cache")),
                                      cacheTier: "real", catalog: [entry], runSeed: 0, workspace: workspace, flowID: "f")
        let row = Row(id: UUID(), task: "Reconstruct Mesh", model: "TRELLIS.2", settings: nil)
        let first = try await caching.execute(path: "1", row: row, inputs: [image], transcript: nil, context: nil,
                                              usedFlowContent: nil)
        #expect(!caching.lastCacheHit)
        let second = try await caching.execute(path: "1", row: row, inputs: [image], transcript: nil, context: nil,
                                               usedFlowContent: nil)
        #expect(caching.lastCacheHit)
        #expect(recorder.runs == 1)
        let a = try #require(first.items.first?.path), b = try #require(second.items.first?.path)
        #expect(try Data(contentsOf: a) == Data(contentsOf: b))
        // The row had no seed, so the cache made one concrete from the row, the same on both runs.
        #expect(recorder.configs.first?.seed != nil)
    }
}
