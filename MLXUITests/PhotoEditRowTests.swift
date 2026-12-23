import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import MLXUIKit

/// The `Edit Image` and `Instruct Edit` rows through `RealExecutor`, with a stub in place of the model. No weights.
@Suite(.serialized) struct PhotoEditRowTests {
    final class Seen: @unchecked Sendable { var configs: [StageConfig] = []; var prompts: [String] = []; var photos: [CGImage] = [] }

    nonisolated struct Stub: PipelineStage {
        let seen: Seen
        let id = "stub", name = "stub"
        let accepts = MediaKind.text, produces = MediaKind.image
        func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
            guard case let .text(prompt) = input, let photo = Flux2KleinEditPhoto.current else { throw Flux2KleinEditError.missingPhoto }
            seen.prompts.append(prompt); seen.photos.append(photo.cgImage)
            return .image(ImageMedia(cgImage: try KleinEdit.photo(32, 32)))
        }
    }

    private func run(_ task: String, model: String = "FLUX.2 Klein 4B", settings: String? = nil, words: [String] = ["make it blue"],
                     photo: CGImage? = nil, seen: Seen = Seen()) async throws -> (asset: Asset, seen: Seen) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("photo-edit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("in.png")
        try Klein3hReal.writePNG(photo ?? KleinEdit.photo(960, 640), to: url)
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: repo.appendingPathComponent("MLXUI/Resources/browser.json"))).domains.flatMap { $0.allModels }
        let executor = RealExecutor(workspace: FlowWorkspace(root: root), flowID: "f", blobDirectory: root.appendingPathComponent("blobs"),
                                    makeModelStage: { _, config in seen.configs.append(config); return Stub(seen: seen) },
                                    installedModelIDs: Set(catalog.map(\.id)), catalog: catalog)
        var inputs = [Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)])]
        inputs += words.map { Asset(items: [Item(kind: .text, value: $0, path: nil, sourceText: nil)]) }
        let out = try await executor.execute(path: "3", row: Row(task: task, model: model, settings: settings, tags: nil), inputs: inputs,
                                             transcript: nil, context: nil, usedFlowContent: nil)
        return (out, seen)
    }

    private func refusal(_ task: String, model: String = "FLUX.2 Klein 4B", settings: String? = nil, words: [String] = ["make it blue"], photo: CGImage? = nil) async -> String? {
        let seen = Seen()
        do { _ = try await run(task, model: model, settings: settings, words: words, photo: photo, seen: seen); return nil } catch {
            #expect(seen.configs.isEmpty, "nothing is loaded for a refused row")
            return (error as? LocalizedError)?.errorDescription ?? String(describing: error)
        }
    }

    @Test func eachTaskReachesTheModelWithItsPhotoWordsAndMode() async throws {
        let instruct = try await run("Instruct Edit", settings: "seed=7; steps=3").seen
        #expect(instruct.prompts == ["make it blue"] && instruct.photos.map(\.width) == [960])
        let first = try #require(instruct.configs.first)
        #expect(Flux2KleinSDK.editMode(for: first) == .instruct)
        #expect(first.seed == 7 && first.steps == 3 && first.width == 960 && first.height == 640, "the photo's own shape")
        let redraw = try await run("Edit Image", settings: "strength=0.6; width=512; height=512", words: ["a fox", "in snow"]).seen
        #expect(redraw.prompts == ["a fox\nin snow"])
        #expect(redraw.configs.first.flatMap(Flux2KleinSDK.editMode) == .redraw(strength: 0.6))
        #expect(redraw.configs.first?.width == 512 && redraw.configs.first?.height == 512)
        #expect(try await run("Edit Image").seen.configs.first.flatMap(Flux2KleinSDK.editMode) == .redraw(strength: 0.5))
    }

    @Test func theOutputIsAPictureAndTheRowsOwnWordsWorkWithoutASecondInput() async throws {
        let (asset, seen) = try await run("Instruct Edit", settings: "\"make the sky darker\"", words: [])
        #expect(asset.items.map(\.kind) == [.image])
        #expect(seen.prompts == ["make the sky darker"])
    }

    @Test func oneNamedSideKeepsThePhotosShape() async throws {
        let config = try #require(try await run("Instruct Edit", settings: "width=480").seen.configs.first)
        #expect(config.width == 480 && config.height == 320)
        let tall = try #require(try await run("Edit Image", settings: "height=320").seen.configs.first)
        #expect(tall.width == 480 && tall.height == 320)
    }

    @Test func whatCanNotBeHonouredIsRefusedByNameBeforeAnythingLoads() async throws {
        for bad in ["1.5", "-0.1", "abc", "nan"] {
            #expect(await refusal("Edit Image", settings: "strength=\(bad)")?.contains("strength") == true, "\(bad)")
        }
        #expect(await refusal("Instruct Edit", settings: "strength=0.5")?.contains("strength=") == true)
        #expect(await refusal("Instruct Edit", settings: "guidance=7")?.contains("guidance") == true)
        #expect(await refusal("Instruct Edit", words: []) != nil)
        #expect(await refusal("Instruct Edit", photo: try KleinEdit.photo(40, 40))?.contains("64") == true)
        #expect(await refusal("Edit Image", model: "SeedVR2 3B")?.contains("can't edit a photo") == true)
    }

    @Test func aSidewaysPhonePhotoIsTurnedUpright() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("sideways-\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try KleinEdit.photo(200, 100), [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        let image = try Flux2KleinPhoto.read(url)
        #expect(image.width == 100 && image.height == 200)
        #expect(throws: Flux2KleinEditError.unreadablePhoto) { _ = try Flux2KleinPhoto.read(url.appendingPathExtension("missing")) }
    }
}
