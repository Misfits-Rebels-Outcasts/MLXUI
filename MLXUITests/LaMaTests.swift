import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// LaMa without its weights: which part it looks at, the paint, undo, saving, and who claims it.
@MainActor
struct LaMaTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == LaMaCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, red: UInt8) throws -> CGImage {
        try RealESRGANEngine.picture(Data([UInt8](repeating: 0, count: width * height).flatMap { _ in [red, 0, 0, 255] as [UInt8] }),
                                     width: width, height: height, clear: false)
    }

    // MARK: Engine

    @Test func itLooksAtThePaintAndWhatIsAroundIt() {
        func area(_ width: Int, _ height: Int, _ painted: CGRect?) -> CGRect? {
            var paint = [UInt8](repeating: 0, count: width * height * 4)
            if let painted {
                for y in Int(painted.minY) ..< Int(painted.maxY) { for x in Int(painted.minX) ..< Int(painted.maxX) { paint[(y * width + x) * 4] = 255 } }
            }
            return LaMaEngine.lookedAt(paint, width: width, height: height)
        }
        #expect(area(100, 80, nil) == nil)
        #expect(area(100, 80, CGRect(x: 10, y: 10, width: 5, height: 5)) == CGRect(x: 0, y: 0, width: 100, height: 80))
        #expect(area(2_000, 1_500, CGRect(x: 1_000, y: 700, width: 10, height: 10)) == CGRect(x: 749, y: 449, width: 512, height: 512))
        #expect(area(2_000, 1_500, CGRect(x: 400, y: 500, width: 601, height: 401)) == CGRect(x: 100, y: 200, width: 1_201, height: 1_001))
    }

    @Test func rowsAreMirroredWithoutRepeatingTheEdge() {
        #expect((-3 ..< 8).map { LaMaEngine.mirror($0, 5) } == [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1])
        #expect(LaMaEngine.mirror(7, 1) == 0)
    }

    @Test func noPaintAndMissingFilesAreSaidPlainly() async throws {
        let photo = try picture(width: 40, height: 20, red: 200), nowhere = URL(fileURLWithPath: "/nowhere")
        await #expect(throws: LaMaError.nothingPainted) {
            try await LaMaEngine.erase(photo, mask: #require(LaMaRunModel.mask([], width: 40, height: 20)), modelDirectory: nowhere)
        }
        await #expect(throws: LaMaError.notInstalled) {
            try await LaMaEngine.erase(photo, mask: photo, modelDirectory: nowhere)
        }
        await #expect(throws: LaMaError.nothingPainted) {
            try await LaMaStage(modelID: "x", mask: nil).run(.image(ImageMedia(cgImage: photo))) { _ in }
        }
    }

    // MARK: Paint

    @Test func strokesLandWhereTheyWerePainted() throws {
        let strokes = [EraserStroke(points: [CGPoint(x: 10, y: 5)], width: 6), EraserStroke(points: [CGPoint(x: 30, y: 30), CGPoint(x: 50, y: 30)], width: 4)]
        let mask = try #require(LaMaRunModel.mask(strokes, width: 60, height: 40))
        let bytes = try RealESRGANEngine.pixels(mask, width: 60, height: 40)
        func white(_ x: Int, _ y: Int) -> Bool { bytes[(y * 60 + x) * 4] == 255 }
        #expect(white(10, 5) && white(40, 30) && white(50, 29))
        #expect(!white(10, 34) && !white(20, 5) && !white(40, 20))
    }

    @Test func paintEraseUndoAndSave() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("lama-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 100, height: 50, red: 200), nil)
        #expect(CGImageDestinationFinalize(target))
        let clean = try picture(width: 100, height: 50, red: 10)
        var fails = true
        let model = LaMaRunModel { mask in
            let fail = fails
            return LaMaStage(modelID: "x", mask: mask) { _, _, _ in
                if fail { throw LaMaError.notInstalled }
                return clean
            }
        }
        model.paint(at: .zero)
        #expect(model.strokes.isEmpty, "nothing to paint on yet")
        await model.choose(url)?.value
        #expect(!model.canRun && !model.canUndo && model.prepareSave() == nil)
        model.paint(at: CGPoint(x: 10, y: 10)); model.paint(at: CGPoint(x: 20, y: 10)); model.liftBrush()
        model.paint(at: CGPoint(x: 50, y: 40)); model.liftBrush()
        #expect(model.strokes.map(\.points.count) == [2, 1] && model.canRun)
        model.undo()
        #expect(model.strokes.count == 1)

        await model.start()?.value
        #expect(model.errorText == LaMaError.notInstalled.errorDescription && model.strokes.count == 1, "the paint stays for another try")
        fails = false
        await model.start()?.value
        #expect(model.errorText == nil && model.photo === clean && model.strokes.isEmpty && model.isChanged)
        model.showsOriginal = true
        #expect(model.shown !== clean && !model.canPaint)
        model.showsOriginal = false
        await model.prepareSave()?.value
        #expect(model.document != nil && model.savedName.hasSuffix(" erased"))
        model.finishSaving()

        model.undo()
        #expect(model.photo !== clean && model.strokes.count == 1 && !model.isChanged && model.document == nil)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == LaMaCheckpoint.family && entry.displayName == LaMaCheckpoint.display)
        #expect(entry.runnerKind == .inpaint && entry.license == "apache-2.0")
        #expect(abs(Double(LaMaCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["model.safetensors"])
        #expect(EngineCache.shared.footprint(of: entry) == LaMaCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(LaMaCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "lama")
        for other in try catalog() where other.hfModelId != LaMaCheckpoint.repository {
            #expect(LaMaSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    @Test func noWorkflowRowOffersItYet() throws {
        let catalog = try catalog(), claimable = Set(catalog.map(\.id))
        let own = try #require(catalog.first { $0.hfModelId == LaMaCheckpoint.repository })
        for task in ["Inpaint", "Edit Image", "Instruct Edit", "Generate Image"] {
            let offered = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
            #expect(!offered.contains(where: { $0.id == own.id }), "\(task)")
        }
    }
}
