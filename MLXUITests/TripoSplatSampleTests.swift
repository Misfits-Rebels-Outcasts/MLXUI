import Foundation
import SceneKit
import Testing
@testable import MLXUIKit

// TS-S2: the Run model's bundled example. The assets are read from the checkout's Resources/Samples, the files the app bundles.
@MainActor
struct TripoSplatSampleTests {
    private static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    private static let samples = root.appendingPathComponent("MLXUI/Resources/Samples", isDirectory: true)
    private let sampleImage = samples.appendingPathComponent("TripoSplatSample.png")
    private let sampleSplat = samples.appendingPathComponent("TripoSplatSample.splat")
    private let fixture = root.appendingPathComponent("Fixtures/TripoSplat/cube.png")

    private static var samplesURL: URL { samples }
    private var samples: URL { Self.samples }

    nonisolated private struct StubStage: PipelineStage {
        enum Outcome: Sendable { case success, failure, wait }
        let outcome: Outcome
        let id = "tripo-sample-stub", name = "TripoSplat"
        let accepts = MediaKind.image, produces = MediaKind.splat
        func run(_ input: Media, progress: @escaping @Sendable (Double) -> Void) async throws -> Media {
            switch outcome {
            case .success: return .splat(Data(repeating: 9, count: 32 * 4))
            case .failure: throw CocoaError(.fileReadCorruptFile)
            case .wait: try await Task.sleep(for: .seconds(30)); throw CancellationError()
            }
        }
    }

    private func loaded() -> TripoSplatRunModel {
        let model = TripoSplatRunModel()
        model.useSample(imageURL: sampleImage, splatURL: sampleSplat)
        return model
    }

    @Test func useSampleSetsTheImageTheExampleResultAndTheFlag() throws {
        let model = loaded()
        #expect(model.errorText == nil)
        #expect(model.image != nil)
        #expect(model.filename == "Sample: \(TripoSplatSample.subject)")
        #expect(model.isExample)
        #expect(model.result == (try Data(contentsOf: sampleSplat)))
    }

    @Test func choosingAFileClearsTheExample() {
        let model = loaded()
        model.choose(fixture)
        #expect(!model.isExample)
        #expect(model.result == nil)
        #expect(model.filename == "cube.png")
    }

    @Test func aFailedChoiceKeepsTheExample() {
        let model = loaded()
        model.choose(URL(fileURLWithPath: "/nonexistent/none.png"))
        #expect(model.errorText != nil)
        #expect(model.isExample)
        #expect(model.result != nil)
    }

    @Test func aCompletedRunReplacesTheExample() async throws {
        let model = loaded()
        let run = try #require(model.start(stage: StubStage(outcome: .success)))
        await run.value
        #expect(!model.isExample)
        #expect(model.result == Data(repeating: 9, count: 128))
        #expect(model.resultName == "TripoSplatSample")
    }

    @Test func aFailedOrCancelledRunKeepsTheExample() async throws {
        let model = loaded()
        let example = model.result
        for outcome in [StubStage.Outcome.failure, .wait] {
            let run = try #require(model.start(stage: StubStage(outcome: outcome)))
            if case .wait = outcome { model.cancel() }
            await run.value
            #expect(model.isExample)
            #expect(model.result == example)
        }
    }

    @Test func saveRefusesTheExampleAndAcceptsAResultTheUserMade() async throws {
        let model = loaded()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".splat")
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: TripoSplatRunError.self) { try model.save(to: url) }
        #expect(!FileManager.default.fileExists(atPath: url.path))
        await model.start(stage: StubStage(outcome: .success))?.value
        try model.save(to: url)
        #expect(try Data(contentsOf: url) == Data(repeating: 9, count: 128))
    }

    @Test func aMissingAssetIsAnErrorLineNotACrash() {
        let model = TripoSplatRunModel()
        model.useSample(imageURL: nil, splatURL: nil)
        #expect(model.errorText != nil)
        #expect(!model.isExample && model.image == nil)
        model.useSample(imageURL: sampleImage, splatURL: URL(fileURLWithPath: "/nonexistent/x.splat"))
        #expect(model.errorText != nil)
        #expect(!model.isExample && model.result == nil)
    }

    @Test func theBundledSplatIsAWellFormedReducedExampleUnderTheBudget() throws {
        let size = try #require(try FileManager.default.attributesOfItem(atPath: sampleSplat.path)[.size] as? Int)
        #expect(size.isMultiple(of: 32))
        #expect(size / 32 >= TripoSplatSample.recordCount)
        #expect(size < 3_000_000)
        let image = try #require(try FileManager.default.attributesOfItem(atPath: sampleImage.path)[.size] as? Int)
        #expect(size + image < 3_000_000)
    }

    @Test func everySampleFileHasAProvenanceRow() throws {
        let provenance = try String(contentsOf: samples.appendingPathComponent("PROVENANCE.md"), encoding: .utf8)
        let enumerator = try #require(FileManager.default.enumerator(at: samples, includingPropertiesForKeys: [.isRegularFileKey]))
        var checked = 0
        for case let url as URL in enumerator where (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
            let name = url.lastPathComponent
            if name == "PROVENANCE.md" || name == ".DS_Store" { continue }
            let relative = url.path.replacingOccurrences(of: samples.path + "/", with: "")
            let parent = url.deletingLastPathComponent().lastPathComponent
            let stem = url.deletingPathExtension().lastPathComponent
            let family = stem.replacingOccurrences(of: "[0-9]+$", with: "", options: .regularExpression)
            let covered = provenance.contains("`\(name)`") || provenance.contains("`\(relative)`")
                || provenance.contains("\(parent)/\(family)")
            #expect(covered, "\(relative) has no PROVENANCE.md row")
            checked += 1
        }
        #expect(checked > 0)
    }

    @Test func thePreviewStandsASplatUprightWithItsFrontTowardTheCamera() throws {
        // A splat is Y-down with its front at -Z; the camera sits on +Z looking at the origin in a Y-up scene.
        let scene = TripoSplatPreview.scene(Data(repeating: 0, count: 32))
        let node = try #require(scene.rootNode.childNodes.first { $0.geometry != nil })
        let top = node.convertPosition(SCNVector3(0, -1, 0), to: nil)
        let front = node.convertPosition(SCNVector3(0, 0, -1), to: nil)
        #expect(top.y > 0.99)
        #expect(front.z > 0.99)
    }
}
