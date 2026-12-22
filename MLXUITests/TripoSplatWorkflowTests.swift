import Foundation
import SceneKit
import Testing
@testable import MLXUIKit

@MainActor
struct TripoSplatWorkflowTests {
    private var input: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat/cube.png")
    }

    nonisolated private struct FixtureStage: PipelineStage {
        enum Outcome: Sendable { case success, failure, wait }
        let outcome: Outcome
        let id = "tripo-fixture", name = "TripoSplat"
        let accepts = MediaKind.image, produces = MediaKind.splat
        func run(_ input: Media, progress: @escaping @Sendable (Double) -> Void) async throws -> Media {
            try require(input, .image)
            switch outcome {
            case .success: return .splat(Data(repeating: 7, count: 32))
            case .failure: throw CocoaError(.fileReadCorruptFile)
            case .wait: try await Task.sleep(for: .seconds(30)); throw CancellationError()
            }
        }
    }

    @Test func orbitPreviewPreservesEncodedColors() throws {
        var data = Data(repeating: 0, count: 32)
        data.replaceSubrange(24..<28, with: [255, 128, 64, 192])
        let scene = TripoSplatPreview.scene(data)
        let geometry = try #require(scene.rootNode.childNodes.first?.geometry)
        let colors = try #require(geometry.sources(for: .color).first)
        #expect(colors.usesFloatComponents)
        let rgba = colors.data.withUnsafeBytes { $0.loadUnaligned(as: SIMD4<Float>.self) }
        #expect(rgba == SIMD4<Float>(255, 128, 64, 192) / 255)
    }

    @Test func failedAndCancelledRunsPreserveTheExport() async throws {
        let model = TripoSplatRunModel()
        model.choose(input)
        for outcome in [FixtureStage.Outcome.success, .failure, .wait] {
            let run = try #require(model.start(stage: FixtureStage(outcome: outcome)))
            if case .wait = outcome { model.cancel() }
            await run.value
            #expect(model.result == Data(repeating: 7, count: 32))
            #expect(!model.running)
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".splat")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.save(to: url)
        #expect(try Data(contentsOf: url) == model.result)
    }

    @Test func rowReturnsAnExportableSplatFile() async throws {
        let entry = try ModelSmoke.catalogEntry(TripoSplatCheckpoint.repository)
        let manifest = try #require(CuratedManifest.load(manifestFile: "triposplat.json"))
        #expect(manifest.id == entry.hfModelId)
        #expect(manifest.tasks == ["Reconstruct Splat"])
        #expect(manifest.resources?.ramGB == entry.ramGB)
        #expect(manifest.resources?.diskGB == entry.downloadSizeGB)
        #expect(TripoSplatSDK().claim(entry) == .exact)
        #expect(TaskModels.runnerKind(forTask: "Reconstruct Splat") == .splat)
        #expect(TaskModels.isServedByExecutor("Reconstruct Splat"))
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let exec = RealExecutor(workspace: FlowWorkspace(root: root), flowID: "tripo", blobDirectory: root,
                                makeModelStage: { _, _ in FixtureStage(outcome: .success) },
                                installedModelIDs: [entry.id], catalog: [entry])
        let result = try await exec.execute(path: "1", row: Row(task: "Reconstruct Splat", model: "TripoSplat"),
            inputs: [Asset(items: [Item(kind: .image, value: nil, path: input, sourceText: nil)])])
        let item = try #require(result.items.first)
        #expect(item.kind == .file)
        let url = try #require(item.path)
        #expect(url.pathExtension == "splat")
        #expect(try Data(contentsOf: url) == Data(repeating: 7, count: 32))
    }
}
