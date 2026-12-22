import CoreGraphics
import Foundation
import SceneKit
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM5: the Run model and preview.
@MainActor
struct Trellis2RunModelTests {
    nonisolated static func stage(_ run: @escaping Trellis2Stage.Run) throws -> Trellis2Stage {
        var stage = Trellis2Stage(directory: try Trellis2EngineTests.fakeCheckpoint(), settings: .init())
        stage.budget = MemoryBudget(capacityBytes: 16 * 1_073_741_824)
        stage.run = run
        return stage
    }

    /// A unit cube with UVs and a 2² texture, as the engine would hand it back.
    nonisolated static func cubeOutput() -> Trellis2Engine.Output {
        let mesh = Trellis2SpatialKitTests.cube
        let uvs = (0..<mesh.vertexCount).flatMap { [Float($0 % 2), Float($0 / 2 % 2)] }
        return Trellis2Engine.Output(
            glb: Data("glTF".utf8) + Data(count: 16),
            mesh: Trellis2UVMesh(vertices: mesh.vertices, faces: mesh.faces, uvs: uvs, chartIDs: [], stats: [:]),
            texture: Trellis2Texture.Baked(size: 2, baseColor: [UInt8](repeating: 200, count: 16),
                                           metallicRoughness: [UInt8](repeating: 128, count: 12), coverage: [1, 1, 1, 1],
                                           stats: [:]))
    }

    @Test func theSampleLoadsAndAMissingSampleIsAnErrorLine() throws {
        let model = Trellis2RunModel()
        model.useSample()
        #expect(model.image != nil && model.errorText == nil)
        #expect(model.filename == "Sample: flowered mug")
        #expect(try #require(model.image).alphaInfo != .none)
        let missing = Trellis2RunModel()
        missing.useSample(imageURL: nil)
        #expect(missing.image == nil && missing.errorText != nil)
    }

    @Test func aRunReportsStepsThenKeepsTheResultForExport() async throws {
        let model = Trellis2RunModel()
        model.useSample()
        let stage = try Self.stage { _, _, _, progress in
            progress(.shape, 0.5)
            return Self.cubeOutput()
        }
        let task = try #require(model.start(stage: stage))
        #expect(model.running && model.step == .prepare)
        await task.value
        #expect(!model.running && model.errorText == nil)
        #expect(model.output?.mesh.faceCount == Trellis2SpatialKitTests.cube.faceCount)
        #expect(model.document?.data.prefix(4) == Data("glTF".utf8))
        #expect(model.resultName == "Trellis2Sample")
        #expect(model.finishedSeconds != nil)
    }

    @Test func aCancelledRunKeepsNoResultAndShowsNoError() async throws {
        let model = Trellis2RunModel()
        model.useSample()
        let stage = try Self.stage { _, _, _, _ in
            while true { try Task.checkCancellation(); Thread.sleep(forTimeInterval: 0.01) }
        }
        let task = try #require(model.start(stage: stage))
        try await Task.sleep(for: .milliseconds(100))
        model.cancel()
        await task.value
        #expect(model.output == nil && model.document == nil && model.errorText == nil && !model.running)
    }

    @Test func aFailedRunShowsASentence() async throws {
        let model = Trellis2RunModel()
        model.useSample()
        let stage = try Self.stage { _, _, _, _ in throw Trellis2Image.NoObject() }
        await model.start(stage: stage)?.value
        #expect(model.output == nil)
        #expect(model.errorText?.contains("No object was found") == true)
    }

    @Test func thePreviewBuildsATexturedMesh() throws {
        let scene = Trellis2Preview.scene(Self.cubeOutput())
        let geometry = try #require(scene.rootNode.childNodes.compactMap(\.geometry).first)
        #expect(geometry.sources(for: .vertex).first?.vectorCount == Trellis2SpatialKitTests.cube.vertexCount)
        #expect(geometry.sources(for: .texcoord).count == 1 && geometry.sources(for: .normal).count == 1)
        #expect(geometry.elements.first?.primitiveCount == Trellis2SpatialKitTests.cube.faceCount)
        #expect(geometry.firstMaterial?.diffuse.contents != nil)
        #expect(Trellis2RunModel.elapsed(125.9) == "2:05")
    }

    /// AM-T: the app's Run sheet hands the view a `LeasingStage`; the window still gets a stage it can generate with,
    /// and a lease books nothing on top of the stage's own booking.
    @Test func theRunSheetsLeasedStageStillGenerates() throws {
        let entry = try ModelSmoke.catalogEntry(Trellis2Checkpoint.repository)
        let probe = try Trellis2SDK().makeStage(for: entry, config: .default)
        let leased = LeasingStage(model: entry, config: .default, probe: probe, booksWeights: false)
        #expect(!(leased as any PipelineStage is Trellis2Stage))
        let stage = try #require(Trellis2UI.runStage(for: entry, from: leased))
        #expect(stage.settings == Trellis2Engine.Settings())
        #expect(stage.directory == ModelStore.shared.directory(forHFModelID: entry.hfModelId))
        #expect((Trellis2SDK() as any ModelSDK) is StageBooksOwnWeights)
    }

    /// AM-T: a Run-window run holds MLX's buffer-cache cap and is booked as a Run-window holder.
    @Test func aRunHoldsTheCacheCapAndIsARunWindowRun() async throws {
        final class Seen: @unchecked Sendable { var cap = false; var holder: MemoryBudget.HolderKind? }
        let seen = Seen()
        let model = Trellis2RunModel()
        model.useSample()
        let stage = try Self.stage { _, _, _, _ in
            seen.cap = ServeMLXMemory.shared.isCapActive
            seen.holder = MemoryBudget.RunWindowScope.holder
            throw Trellis2Image.NoObject()
        }
        await model.start(stage: stage)?.value
        #expect(seen.cap)
        #expect(seen.holder == .runWindow)
        #expect(!ServeMLXMemory.shared.isCapActive)
    }
}
