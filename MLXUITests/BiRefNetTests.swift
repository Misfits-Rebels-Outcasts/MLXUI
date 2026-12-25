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

    @Test func noWorkflowRowOffersIt() throws {
        let catalog = try catalog()
        for task in ["Segment", "Estimate Depth", "Edit Image"] {
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: Set(catalog.map(\.id)))
            #expect(!derived.contains { $0.modelEntry?.hfModelId == BiRefNetCheckpoint.repository }, "\(task)")
        }
    }
}
