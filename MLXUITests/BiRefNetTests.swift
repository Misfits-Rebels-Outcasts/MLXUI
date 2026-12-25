import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// BiRefNet without its weights: the file's layout, the Run screen's steps, and who claims it.
@MainActor
struct BiRefNetTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == BiRefNetCheckpoint.repository })
    }

    private func picture(width: Int = 40, height: Int = 20) throws -> CGImage {
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return try #require(context.makeImage())
    }

    private func file(_ image: CGImage) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("birefnet-\(UUID().uuidString).png")
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, image, nil)
        #expect(CGImageDestinationFinalize(target))
        return url
    }

    // MARK: Layout

    @Test func thePublishedFileIsTurnedIntoTheLayoutTheMatteReads() throws {
        let table = "bb.layers.0.blocks.1.attn.relative_position_bias_table"
        let weights = BiRefNetEngine.layout([
            "decoder.conv_out1.weight": MLXArray.zeros([1, 1, 1, 240]),
            "decoder.decoder_block1.conv_in.weight": MLXArray.zeros([64, 3, 5, 480]),
            table: MLXArray.zeros([529, 6]),
        ])
        #expect(weights["decoder.conv_out1.0.weight"]?.shape == [1, 240, 1, 1])
        #expect(weights["decoder.decoder_block1.conv_in.weight"]?.shape == [64, 480, 3, 5])
        #expect(weights[table]?.shape == [529, 6])
        let index = try #require(weights["bb.layers.0.blocks.1.attn.relative_position_index"])
        #expect(index.shape == [144, 144])
        let values = try MLXErrorGuard.read(index.reshaped(-1), as: Int32.self)
        // A cell against itself is the middle of the table; the far corners are its two ends.
        #expect(values[0] == 264 && values[143 * 144 + 143] == 264)
        #expect(values[143] == 0 && values[143 * 144] == 528)
        #expect(values[1] == 263 && values[12] == 241)
    }

    // MARK: Run screen

    @Test func aRunShowsAndSavesTheCutOut() async throws {
        let url = try file(picture())
        defer { try? FileManager.default.removeItem(at: url) }
        let model = BiRefNetRunModel()
        #expect(!model.canRun)
        await model.choose(url)?.value
        #expect(model.photo?.width == 40 && model.canRun)
        let half = try #require(CGContext(data: nil, width: 40, height: 20, bitsPerComponent: 8, bytesPerRow: 0,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage())
        await model.start(stage: BiRefNetStage(modelID: "x") { _ in half })?.value
        #expect(model.cutOut != nil && model.errorText == nil && !model.isRunning)
        #expect(model.savedName == url.deletingPathExtension().lastPathComponent + " cut out")
        model.prepareSave()
        let data = try #require(model.document?.data)
        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        #expect(properties?[kCGImagePropertyHasAlpha] as? Bool == true)
        model.finishSaving()
        #expect(model.document == nil)
    }

    @Test func errorsArePlainAndStoppingIsNotAnError() async throws {
        let url = try file(picture())
        let text = FileManager.default.temporaryDirectory.appendingPathComponent("birefnet-\(UUID().uuidString).txt")
        try Data("not a photo".utf8).write(to: text)
        defer { for file in [url, text] { try? FileManager.default.removeItem(at: file) } }
        let model = BiRefNetRunModel()
        await model.choose(text)?.value
        #expect(model.errorText == BiRefNetError.unreadable.errorDescription && !model.canRun)
        await model.choose(url)?.value
        #expect(model.errorText == nil)
        await model.start(stage: BiRefNetStage(modelID: "x") { _ in throw BiRefNetError.notInstalled })?.value
        #expect(model.errorText == BiRefNetError.notInstalled.errorDescription)
        await model.start(stage: BiRefNetStage(modelID: "x") { _ in throw CancellationError() })?.value
        #expect(model.errorText == nil && model.cutOut == nil)
    }

    @Test func missingFilesAreSaidPlainly() async throws {
        let image = try picture()
        await #expect(throws: BiRefNetError.notInstalled) {
            try await BiRefNetEngine.cutOut(image, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == BiRefNetCheckpoint.family && entry.displayName == BiRefNetCheckpoint.display)
        #expect(entry.runnerKind == .matte && entry.license == "mit")
        #expect(InstalledModelIndex.kind(modelType: "matte", family: entry.family) == .matte)
        #expect(abs(Double(BiRefNetCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.001)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["model.safetensors"])
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "birefnet")
        for other in try catalog() where other.hfModelId != BiRefNetCheckpoint.repository {
            #expect(BiRefNetSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    /// 6.07 GB is the measured peak (`BiRefNetSmokeTests`, 2026-12-25).
    @Test func theBookingCoversTheMeasuredPeak() throws {
        let files = Double(BiRefNetCheckpoint.components[0].bytes) * ModelWeightCharge.loadFactor
        #expect(files + Double(ModelLoadProfile.entry(for: .matte).workingSetBytes) >= 6_070_000_000)
        #expect(try entry().ramGB == 6.1)
    }

    // MARK: The `Remove Background` row

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Remove Background"))
        #expect(task.accepts == .single(.image) && task.gives == .single(.image) && TaskFamilies.family(of: task.name) == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Remove Background"), "\(task)")
            if task == "Remove Background" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Remove Background", catalog: catalog, claimableModelIDs: ids) == BiRefNetCheckpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(BiRefNetCheckpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "birefnet.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Remove Background"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Remove Background   BiRefNet\n3. Save Image   cut-out.png\n")
        #expect(doc.rows.map(\.task) == ["Read Image", "Remove Background", "Save Image"] && doc.rows[1].model == BiRefNetCheckpoint.display)
    }

    /// A photo taken with the phone held upright is stored on its side, with a note saying so.
    @Test func theRowTurnsThePhotoUprightAndKeepsItSeeThrough() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("background-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let photo = base.appendingPathComponent("photo.jpg")
        let target = try #require(CGImageDestinationCreateWithURL(photo as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(), [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(target))
        let entry = try entry()
        let executor = RealExecutor(workspace: FlowWorkspace(root: base), flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                    makeModelStage: { _, _ in
            BiRefNetStage(modelID: "x") { photo in
                guard let context = CGContext(data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
                                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
                else { throw BiRefNetError.unreadable }
                context.draw(photo, in: CGRect(x: 0, y: 0, width: photo.width, height: photo.height / 2))
                guard let half = context.makeImage() else { throw BiRefNetError.unreadable }
                return half
            }
        }, installedModelIDs: [entry.id], catalog: [entry])
        let input = Asset(items: [Item(kind: .image, value: nil, path: photo, sourceText: nil)])
        let row = Row(task: "Remove Background", model: BiRefNetCheckpoint.display, settings: nil)
        let output = try await executor.execute(path: "2", row: row, inputs: [input])
        let made = try #require(output.items.first?.path)
        let source = try #require(CGImageSourceCreateWithURL(made as CFURL, nil)), image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(image.width == 20 && image.height == 40, "\(image.width) x \(image.height)")
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        #expect(properties?[kCGImagePropertyHasAlpha] as? Bool == true)
        do {
            _ = try await executor.execute(path: "2", row: Row(task: "Remove Background", model: BiRefNetCheckpoint.display, settings: "color=white"), inputs: [input])
            Issue.record("a setting was accepted")
        } catch { #expect("\(error)".contains("Remove Background doesn't take settings") && "\(error)".contains("`color=`"), "\(error)") }
    }
}
