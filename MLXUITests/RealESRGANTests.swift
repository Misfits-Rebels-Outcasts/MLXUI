import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// Real-ESRGAN without its weights: the network's shape rules, tiles, see-through pictures, the Run screen and who claims it.
@MainActor
struct RealESRGANTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == RealESRGANCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, clear: Bool = false) throws -> CGImage {
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                             bitmapInfo: (clear ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast).rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width / 2, height: height))
        if !clear {
            context.setFillColor(CGColor(srgbRed: 0, green: 0, blue: 1, alpha: 1))
            context.fill(CGRect(x: width / 2, y: 0, width: width - width / 2, height: height))
        }
        return try #require(context.makeImage())
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        try bytes.withUnsafeMutableBytes { buffer in
            let context = try #require(CGContext(data: buffer.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                                                 bytesPerRow: image.width * 4, space: space,
                                                 bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        return bytes
    }

    /// A folder whose weights are all zero, so the network adds nothing and the picture comes back enlarged as it is.
    private func zeroWeights() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("realesrgan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var weights: [String: MLXArray] = [:]
        for layer in 0 ... 66 {
            if layer.isMultiple(of: 2) {
                let filters = layer == 66 ? 48 : 64
                weights["body.\(layer).weight"] = MLXArray.zeros([filters, 3, 3, layer == 0 ? 3 : 64])
                weights["body.\(layer).bias"] = MLXArray.zeros([filters])
            } else {
                weights["body.\(layer).weight"] = MLXArray.zeros([64])
            }
        }
        try save(arrays: weights, url: folder.appendingPathComponent(RealESRGANCheckpoint.weights))
        return folder
    }

    // MARK: Engine

    @Test(arguments: [1, 2, 3, 4]) func everyPixelLandsInItsPlaceAcrossTiles(_ scale: Int) async throws {
        let folder = try zeroWeights()
        defer { try? FileManager.default.removeItem(at: folder) }
        let small = try picture(width: 300, height: 270)
        let large = try await RealESRGANEngine.enlarge(small, scale: scale, modelDirectory: folder)
        #expect(large.width == 300 * scale && large.height == 270 * scale)
        let values = try bytes(large)
        for (x, y) in [(3, 3), (140 * scale, 100 * scale), (160 * scale, 100 * scale), (299 * scale, 269 * scale), (100 * scale, 262 * scale)] {
            let at = (y * large.width + x) * 4
            #expect(Array(values[at ..< at + 4]) == (x < 150 * scale ? [255, 0, 0, 255] : [0, 0, 255, 255]), "\(x), \(y)")
        }
    }

    @Test func seeThroughPartsStaySeeThrough() async throws {
        let folder = try zeroWeights()
        defer { try? FileManager.default.removeItem(at: folder) }
        let large = try await RealESRGANEngine.enlarge(picture(width: 40, height: 20, clear: true), scale: 2, modelDirectory: folder)
        let values = try bytes(large)
        #expect(Array(values[(10 * 80 + 5) * 4 ..< (10 * 80 + 5) * 4 + 4]) == [255, 0, 0, 255])
        #expect(Array(values[(10 * 80 + 75) * 4 ..< (10 * 80 + 75) * 4 + 4]) == [0, 0, 0, 0])
    }

    @Test func badPicturesAndMissingFilesAreSaidPlainly() async throws {
        let nowhere = URL(fileURLWithPath: "/nowhere")
        await #expect(throws: RealESRGANError.notInstalled) {
            try await RealESRGANEngine.enlarge(picture(width: 40, height: 20), scale: 4, modelDirectory: nowhere)
        }
        await #expect(throws: RealESRGANError.tooLarge(width: 4_097, height: 3_072)) {
            try await RealESRGANEngine.enlarge(picture(width: 4_097, height: 3_072), scale: 2, modelDirectory: nowhere)
        }
    }

    // MARK: Run screen

    @Test func aRunEnlargesAndSaves() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("realesrgan-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 40, height: 20), nil)
        #expect(CGImageDestinationFinalize(target))
        let large = try picture(width: 80, height: 40)
        var asked: [Int] = []
        let model = RealESRGANRunModel { scale in
            asked.append(scale)
            return RealESRGANStage(modelID: "x", scale: scale) { _, _, _ in
                if scale == 4 { throw RealESRGANError.notInstalled }
                return large
            }
        }
        #expect(!model.canRun)
        await model.choose(url)?.value
        #expect(model.canRun && model.shown?.width == 40)
        await model.start()?.value
        #expect(model.errorText == RealESRGANError.notInstalled.errorDescription && model.enlarged == nil)
        model.scale = 2
        await model.start()?.value
        #expect(asked == [4, 2] && model.errorText == nil && model.shown?.width == 80)
        model.showsOriginal = true
        #expect(model.shown?.width == 40)
        model.scale = 4
        #expect(model.savedName.hasSuffix(" 2x"), "the name says what was made, not what is chosen next")
        await model.prepareSave()?.value
        #expect(model.document != nil && !model.isPreparingSave)
        model.finishSaving()
        #expect(model.document == nil)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == RealESRGANCheckpoint.family && entry.displayName == RealESRGANCheckpoint.display)
        #expect(entry.runnerKind == .upscale && entry.license == "bsd-3-clause")
        #expect(abs(Double(RealESRGANCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.001)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["realesr-general-x4v3.safetensors"])
        #expect(EngineCache.shared.footprint(of: entry) == RealESRGANCheckpoint.peakBytes)
        #expect(entry.ramGB * 1e9 >= Double(RealESRGANCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "realesrgan")
        for other in try catalog() where other.hfModelId != RealESRGANCheckpoint.repository {
            #expect(RealESRGANSDK().claim(other) == .no, "\(other.displayName)")
        }
        #expect(try (RealESRGANSDK().makeStage(for: entry(), config: StageConfig(scale: 3)) as? RealESRGANStage)?.scale == 3)
    }

    // MARK: The Upscale row

    @Test func theUpscaleRowOffersItButKeepsItsDefault() throws {
        let catalog = try catalog(), all = Set(catalog.map(\.id))
        let derived = TaskModels.derivedModels(for: "Upscale", catalog: catalog, claimableModelIDs: all)
        #expect(Set(derived.map(\.displayName)) == ["SeedVR2 3B", RealESRGANCheckpoint.display])
        #expect(TaskModels.defaultModel(forTask: "Upscale", catalog: catalog, claimableModelIDs: all) == "SeedVR2 3B")
        // Chat: SeedVR2 stays the one it offers to download, and is used first when both are installed.
        let spec = try #require(ModelToolSpec.all.first { $0.name == "upscale_image" }), mine = try entry()
        let seed = try #require(catalog.first { $0.hfModelId.contains("SeedVR2") })
        func status(_ installed: Set<String>) -> ModelToolStatus {
            CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: installed, claimableModelIDs: all, totalRAMGB: 32)
        }
        #expect(status([]) == .needsDownload(seed, gb: seed.downloadSizeGB))
        #expect(status([seed.id, mine.id]) == .ready(seed))
        #expect(status([mine.id]) == .ready(mine))
    }

    @Test func aRowNamesItAndFindsItsSettingsFile() throws {
        let row = try #require(try CatParser.parse("mlxflow 0.8\n1. Read Image   a.png\n2. Upscale   Real-ESRGAN General; scale=4\n").rows.last)
        #expect(row.model == RealESRGANCheckpoint.display && row.settings == "scale=4")
        let bridge = try #require(CatalogBridge.entry(for: RealESRGANCheckpoint.display))
        let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
        #expect(manifest.id == RealESRGANCheckpoint.repository && manifest.display == RealESRGANCheckpoint.display)
        #expect(manifest.tasks == ["Upscale"] && Array(manifest.settings.keys) == ["scale"])
        guard case .runnable(let slot, let equivalence, _) = CatalogBridge.resolve(RealESRGANCheckpoint.display, catalog: try catalog()) else {
            return #expect(Bool(false), "the row must resolve")
        }
        #expect(slot.modelEntry?.hfModelId == RealESRGANCheckpoint.repository && equivalence == .same)
    }

    @Test func settingsItCantUseAreRefused() throws {
        let entry = try entry()
        for (name, config) in [("seed", StageConfig(seed: 1)), ("width", StageConfig(width: 64)), ("height", StageConfig(height: 64)), ("steps", StageConfig(steps: 4))] {
            let error = #expect(throws: StageError.self) { try RealESRGANSDK().makeStage(for: entry, config: config) }
            guard case .unsupportedSetting(name)? = error else { Issue.record("\(name): \(String(describing: error))"); continue }
        }
    }

    /// A parsed flow through the app's own executor and the real engine, on all-zero weights.
    @Test(arguments: [("", 2), ("; scale=2.0", 2), ("; scale=4", 4)]) func aWorkflowRowEnlarges(_ settings: String, _ factor: Int) async throws {
        let weights = try zeroWeights(), entry = try entry()
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("realesrgan-flow-\(UUID().uuidString)")
        defer { for url in [weights, base] { try? FileManager.default.removeItem(at: url) } }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "f")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try #require(PNGEncoder.pngData(from: picture(width: 30, height: 20))).write(to: flow.appendingPathComponent("small.png"))
        let executor = RealExecutor(workspace: workspace, flowID: "f", blobDirectory: base.appendingPathComponent("blobs"), makeModelStage: { model, config in
            let made = try #require(try RealESRGANSDK().makeStage(for: model, config: config) as? RealESRGANStage)
            return RealESRGANStage(modelID: model.id, scale: made.scale) {
                try await RealESRGANEngine.enlarge($0, scale: $1, modelDirectory: weights, progress: $2)
            }
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   small.png\n2. Upscale   Real-ESRGAN General\(settings)\n3. Save Image   large.png\n")
        let events = try await FlowInterpreter.run(doc, executor: executor)
        #expect(events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" } == [])
        let large = try TripoSplatImage.readImage(flow.appendingPathComponent("large.png"))
        #expect(large.width == 30 * factor && large.height == 20 * factor)
    }
}
