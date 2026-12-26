import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// UVDoc without its weights: how the page is taken out of the photo, the Run screen's steps, and who claims it.
@MainActor
struct UVDocTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == UVDocCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, _ pixel: (Int, Int) -> [UInt8]) throws -> CGImage {
        let bytes = (0 ..< height).flatMap { y in (0 ..< width).flatMap { x in pixel(x, y) } }
        return try RealESRGANEngine.picture(Data(bytes), width: width, height: height, clear: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    // MARK: From the net to the page

    private func net(_ rows: Int, _ columns: Int, _ point: (Float, Float) -> (Float, Float)) -> UVDocEngine.Net {
        var points: [Float] = []
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                let (x, y) = point(Float(column) / Float(columns - 1), Float(row) / Float(rows - 1))
                points += [x, y]
            }
        }
        return UVDocEngine.Net(rows: rows, columns: columns, points: points)
    }

    private func pixels(_ image: CGImage) throws -> MLXArray { MLXArray(try bytes(image), [image.width * image.height, 4]) }

    /// A net that lies straight over the photo changes nothing, also where one band of rows meets the next.
    @Test func aStraightNetGivesTheSamePicture() throws {
        let photo = try picture(width: 61, height: 600) { x, y in [UInt8(x * 4), UInt8(y % 251), UInt8((x + y) % 256), 255] }
        let page = try UVDocEngine.flat(try pixels(photo), width: 61, height: 600, net: net(45, 31) { ($0, $1) })
        #expect(page.width == 61 && page.height == 600)
        #expect(zip(try bytes(page), try bytes(photo)).allSatisfy { abs(Int($0) - Int($1)) <= 1 })
    }

    /// A page that fills the left half of a wide photo comes out as a half, and only with what is on it.
    @Test func thePageKeepsItsShape() throws {
        let photo = try picture(width: 400, height: 100) { x, _ in x < 200 ? [200, 0, 0, 255] : [0, 0, 200, 255] }
        let page = try UVDocEngine.flat(try pixels(photo), width: 400, height: 100, net: net(5, 4) { ($0 * 0.49, $1) })
        #expect(abs(page.width - 196) <= 1 && abs(page.height - 100) <= 1, "\(page.width) x \(page.height)")
        let values = try bytes(page)
        #expect(stride(from: 0, to: values.count, by: 4).allSatisfy { values[$0] == 200 && values[$0 + 2] == 0 && values[$0 + 3] == 255 })
    }

    /// Places outside the photo take its edge, and a net without a page is refused.
    @Test func oddNets() throws {
        let photo = try picture(width: 100, height: 100) { _, _ in [10, 20, 30, 255] }
        let page = try UVDocEngine.flat(try pixels(photo), width: 100, height: 100, net: net(3, 3) { ($0 * 1.4 - 0.2, $1 * 1.4 - 0.2) })
        #expect(try bytes(page).prefix(4) == [10, 20, 30, 255])
        #expect(throws: UVDocError.noPage) { try UVDocEngine.size(of: net(3, 3) { _, _ in (0.5, 0.5) }, width: 100, height: 100) }
        let large = try UVDocEngine.size(of: net(3, 3) { ($0, $1) }, width: 8_192, height: 8_192)
        #expect(max(large.width, large.height) <= UVDocEngine.maxSide)
    }

    @Test func pastTheEdgeAsInAMirror() throws {
        let line = UVDocNetwork.mirrored(MLXArray((0 ..< 5).map(Float.init), [1, 1, 5, 1]).reshaped(1, 5, 1, 1) + MLXArray.zeros([1, 5, 5, 1]), by: 2)
        #expect(line.shape == [1, 9, 9, 1] && line[0, 0..., 0, 0].asArray(Float.self) == [2, 1, 0, 1, 2, 3, 4, 3, 2])
    }

    @Test func refusesWithoutItsFile() async throws {
        let photo = try picture(width: 4, height: 4) { _, _ in [9, 9, 9, 255] }
        await #expect(throws: UVDocError.notInstalled) {
            try await UVDocEngine.flatten(photo, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Run screen

    @Test func chooseFlattenAndSave() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("uvdoc-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 20, height: 10) { _, _ in [90, 90, 90, 255] }, nil)
        #expect(CGImageDestinationFinalize(target))
        let done = try picture(width: 20, height: 10) { _, _ in [80, 80, 80, 255] }
        let model = UVDocRunModel(), works = UVDocStage(modelID: "x") { _, progress in progress(0.5); return done }
        #expect(model.start(stage: works) == nil && model.prepareSave() == nil)
        await model.choose(url)?.value
        #expect(model.photo?.width == 20 && model.canRun && model.errorText == nil)

        await model.start(stage: UVDocStage(modelID: "x") { _, _ in throw UVDocError.notInstalled })?.value
        #expect(model.errorText == UVDocError.notInstalled.errorDescription && model.flattened == nil && model.canRun)
        await model.start(stage: works)?.value
        #expect(model.flattened === done && model.errorText == nil)
        await model.prepareSave()?.value
        #expect(model.document != nil && model.savedName.hasSuffix(" flat"))
        model.finishSaving()
        #expect(model.document == nil)

        let stopped = model.start(stage: UVDocStage(modelID: "x") { _, _ in try await Task.sleep(for: .seconds(30)); return done })
        model.stop()
        await stopped?.value
        #expect(model.flattened == nil && model.errorText == nil && !model.isRunning)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == UVDocCheckpoint.family && entry.displayName == UVDocCheckpoint.display)
        #expect(entry.runnerKind == .dewarp && entry.license == "apache-2.0")
        #expect(entry.description?.contains("one whole page") == true)
        #expect(abs(Double(UVDocCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["uvdoc/model.mlx.safetensors"])
        #expect(EngineCache.shared.footprint(of: entry) == UVDocCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(UVDocCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "uvdoc")
        for other in try catalog() where other.hfModelId != UVDocCheckpoint.repository {
            #expect(UVDocSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    // MARK: The `Flatten Page` row

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Flatten Page"))
        #expect(task.accepts == .single(.image) && task.gives == .single(.image) && TaskFamilies.family(of: task.name) == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Flatten Page"), "\(task)")
            if task == "Flatten Page" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Flatten Page", catalog: catalog, claimableModelIDs: ids) == UVDocCheckpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(UVDocCheckpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "uvdoc.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Flatten Page"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Flatten Page   UVDoc\n3. Save Image   flat.png\n")
        #expect(doc.rows.map(\.task) == ["Read Image", "Flatten Page", "Save Image"] && doc.rows[1].model == UVDocCheckpoint.display)
    }

    /// A photo taken with the phone held upright is stored on its side, with a note saying so.
    @Test func theRowTurnsThePhotoUprightAndTakesNoSettings() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("flatten-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let photo = base.appendingPathComponent("photo.tiff")
        let target = try #require(CGImageDestinationCreateWithURL(photo as CFURL, UTType.tiff.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 40, height: 20) { x, _ in x < 20 ? [200, 0, 0, 255] : [0, 0, 200, 255] },
                                   [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(target))
        let entry = try entry()
        let executor = RealExecutor(workspace: FlowWorkspace(root: base), flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                    makeModelStage: { _, _ in UVDocStage(modelID: "x") { photo, _ in photo } },
                                    installedModelIDs: [entry.id], catalog: [entry])
        let input = Asset(items: [Item(kind: .image, value: nil, path: photo, sourceText: nil)])
        let output = try await executor.execute(path: "2", row: Row(task: "Flatten Page", model: UVDocCheckpoint.display, settings: nil), inputs: [input])
        let made = try TripoSplatImage.readImage(#require(output.items.first?.path)), pixels = try bytes(made)
        #expect(made.width == 20 && made.height == 40 && pixels[0] > 150 && pixels[pixels.count - 4] < 50, "\(made.width) x \(made.height)")
        do {
            _ = try await executor.execute(path: "2", row: Row(task: "Flatten Page", model: UVDocCheckpoint.display, settings: "strength=1"), inputs: [input])
            Issue.record("a setting was accepted")
        } catch { #expect("\(error)".contains("Flatten Page doesn't take settings") && "\(error)".contains("`strength=`"), "\(error)") }
    }
}
