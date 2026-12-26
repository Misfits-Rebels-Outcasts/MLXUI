import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// SCUNet without its weights: how a photo's squares are joined, the Run screen's steps, and who claims it.
@MainActor
struct SCUNetTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == SCUNetCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, _ pixel: (Int, Int) -> [UInt8]) throws -> CGImage {
        let bytes = (0 ..< height).flatMap { y in (0 ..< width).flatMap { x in pixel(x, y) } }
        return try RealESRGANEngine.picture(Data(bytes), width: width, height: height, clear: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    // MARK: Squares

    @Test func squaresCoverAPhotoAndFadeIntoEachOther() {
        for length in [1, 16, 511, 512, 513, 600, 928, 929, 3_024, 8_192] {
            let starts = SCUNetEngine.starts(length), count = min(length, SCUNetEngine.side)
            #expect(starts.first == 0 && starts.last == max(0, length - SCUNetEngine.side))
            for index in starts.indices.dropFirst() {
                let shared = starts[index - 1] + SCUNetEngine.side - starts[index]
                #expect(starts[index] > starts[index - 1] && shared >= SCUNetEngine.overlap, "\(length): \(starts)")
                // Nothing of a square's own outer edge is used where another one covers it.
                let shares = SCUNetEngine.shares(index, starts, count)
                #expect(shares[0] == 0 && shares[shared - 1] == 1)
                #expect(zip(shares, shares.dropFirst()).allSatisfy { $0 <= $1 && $1 - $0 < 0.04 })
            }
        }
        #expect(SCUNetEngine.shares(0, [0], 5) == [1, 1, 1, 1, 1])
    }

    @Test func aNetworkThatChangesNothingGivesThePhotoBack() throws {
        for (width, height) in [(1, 1), (37, 530), (930, 515)] {
            let photo = try picture(width: width, height: height) { x, y in [UInt8(x % 256), UInt8(y % 256), UInt8((x + y) % 256), 255] }
            let result = try SCUNetEngine.clean(photo) { square in
                #expect(square.dim(1) % 64 == 0 && square.dim(2) % 64 == 0 && square.dim(1) <= 512 && square.dim(2) <= 512)
                return square
            }
            #expect(try bytes(result) == bytes(photo), "\(width) x \(height)")
        }
    }

    /// Every square comes out a different gray: the worst disagreement there can be.
    @Test func noSeamsBetweenSquares() throws {
        let photo = try picture(width: 1_100, height: 1_000) { _, _ in [100, 100, 100, 255] }
        var grays: [Float] = [0.2, 0.8, 0.3, 0.7, 0.25, 0.9, 0.4, 0.6, 0.1]
        let result = try bytes(try SCUNetEngine.clean(photo) { square in MLXArray.full(square.shape, values: MLXArray(grays.removeFirst())) })
        #expect(grays.isEmpty)
        var worst = 0
        for y in 0 ..< 1_000 {
            for x in 0 ..< 1_100 {
                let at = (y * 1_100 + x) * 4
                if x > 0 { worst = max(worst, abs(Int(result[at]) - Int(result[at - 4]))) }
                if y > 0 { worst = max(worst, abs(Int(result[at]) - Int(result[at - 4_400]))) }
            }
        }
        #expect(worst > 0 && worst <= 8, "\(worst)")
    }

    /// Of the moved windows only the last row and the last column hold points from two sides of the picture.
    @Test func farEdgesDoNotSeeEachOther() throws {
        let wall = SCUNetNetwork.wall(height: 16, width: 24)
        #expect(wall.shape == [6, 1, 64, 64])
        let open = try MLXErrorGuard.read((wall .== 0).asType(.int32).sum(axes: [1, 2, 3]), as: Int32.self)
        #expect(open == [4_096, 4_096, 2_048, 2_048, 2_048, 1_024])
    }

    @Test func seeThroughPartsStay() throws {
        let photo = try picture(width: 20, height: 20) { x, _ in x < 10 ? [0, 0, 0, 0] : [60, 60, 60, 128] }
        let result = try bytes(try SCUNetEngine.clean(photo) { $0 + 1 })
        #expect(Array(result[0 ..< 4]) == [0, 0, 0, 0] && Array(result[76 ..< 80]) == [128, 128, 128, 128])
    }

    @Test func missingFilesAreSaidPlainly() async throws {
        let photo = try picture(width: 4, height: 4) { _, _ in [9, 9, 9, 255] }
        await #expect(throws: SCUNetError.notInstalled) {
            try await SCUNetEngine.denoise(photo, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Run screen

    @Test func chooseCleanAndSave() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("scunet-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 20, height: 10) { _, _ in [90, 90, 90, 255] }, nil)
        #expect(CGImageDestinationFinalize(target))
        let done = try picture(width: 20, height: 10) { _, _ in [80, 80, 80, 255] }
        let model = SCUNetRunModel(), works = SCUNetStage(modelID: "x") { _, progress in progress(0.5); return done }
        #expect(model.start(stage: works) == nil && model.prepareSave() == nil)
        await model.choose(url)?.value
        #expect(model.photo?.width == 20 && model.canRun && model.errorText == nil)

        await model.start(stage: SCUNetStage(modelID: "x") { _, _ in throw SCUNetError.notInstalled })?.value
        #expect(model.errorText == SCUNetError.notInstalled.errorDescription && model.cleaned == nil && model.canRun)
        await model.start(stage: works)?.value
        #expect(model.cleaned === done && model.errorText == nil)
        await model.prepareSave()?.value
        #expect(model.document != nil && model.savedName.hasSuffix(" without noise"))
        model.finishSaving()
        #expect(model.document == nil)

        let stopped = model.start(stage: SCUNetStage(modelID: "x") { _, _ in try await Task.sleep(for: .seconds(30)); return done })
        model.stop()
        await stopped?.value
        #expect(model.cleaned == nil && model.errorText == nil && !model.isRunning)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == SCUNetCheckpoint.family && entry.displayName == SCUNetCheckpoint.display)
        #expect(entry.runnerKind == .denoise && entry.license == "mit")
        #expect(entry.description?.contains("doesn't sharpen") == true)
        #expect(abs(Double(SCUNetCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["model.safetensors"])
        #expect(EngineCache.shared.footprint(of: entry) == SCUNetCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(SCUNetCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "scunet")
        for other in try catalog() where other.hfModelId != SCUNetCheckpoint.repository {
            #expect(SCUNetSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    // MARK: The `Denoise Photo` row

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Denoise Photo"))
        #expect(task.accepts == .single(.image) && task.gives == .single(.image) && TaskFamilies.family(of: task.name) == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Denoise Photo"), "\(task)")
            if task == "Denoise Photo" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Denoise Photo", catalog: catalog, claimableModelIDs: ids) == SCUNetCheckpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(SCUNetCheckpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "scunet.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Denoise Photo"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
        // `Denoise`, the image generators' own step, keeps its name.
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Denoise Photo   SCUNet\n3. Save Image   clean.png\n")
        #expect(doc.rows.map(\.task) == ["Read Image", "Denoise Photo", "Save Image"] && doc.rows[1].model == SCUNetCheckpoint.display)
        #expect(TaskCatalog.get("Denoise")?.refName == "engines.diffusion.denoise")
    }

    /// A photo taken with the phone held upright is stored on its side, with a note saying so.
    @Test func theRowTurnsThePhotoUprightAndTakesNoSettings() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("denoise-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let photo = base.appendingPathComponent("photo.tiff")
        let target = try #require(CGImageDestinationCreateWithURL(photo as CFURL, UTType.tiff.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 40, height: 20) { x, _ in x < 20 ? [200, 0, 0, 255] : [0, 0, 200, 255] },
                                   [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(target))
        let entry = try entry()
        let executor = RealExecutor(workspace: FlowWorkspace(root: base), flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                    makeModelStage: { _, _ in SCUNetStage(modelID: "x") { photo, _ in try SCUNetEngine.clean(photo) { $0 } } },
                                    installedModelIDs: [entry.id], catalog: [entry])
        let input = Asset(items: [Item(kind: .image, value: nil, path: photo, sourceText: nil)])
        let output = try await executor.execute(path: "2", row: Row(task: "Denoise Photo", model: SCUNetCheckpoint.display, settings: nil), inputs: [input])
        let made = try TripoSplatImage.readImage(#require(output.items.first?.path)), pixels = try bytes(made)
        #expect(made.width == 20 && made.height == 40 && pixels[0] > 150 && pixels[pixels.count - 4] < 50, "\(made.width) x \(made.height)")
        do {
            _ = try await executor.execute(path: "2", row: Row(task: "Denoise Photo", model: SCUNetCheckpoint.display, settings: "strength=1"), inputs: [input])
            Issue.record("a setting was accepted")
        } catch { #expect("\(error)".contains("Denoise Photo doesn't take settings") && "\(error)".contains("`strength=`"), "\(error)") }
    }
}
