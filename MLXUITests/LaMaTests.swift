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

    // MARK: The `Erase Object` row

    /// A black picture with white parts, given from the top left.
    private func mask(width: Int, height: Int, _ white: [CGRect], on grey: CGFloat = 0) throws -> CGImage {
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: grey, green: grey, blue: grey, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
        for part in white { context.fill(CGRect(x: part.minX, y: CGFloat(height) - part.maxY, width: part.width, height: part.height)) }
        return try #require(context.makeImage())
    }

    private func save(_ image: CGImage, to url: URL, orientation: Int = 1) throws {
        let type: UTType = url.pathExtension == "jpg" ? .jpeg : .png
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, image, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        #expect(CGImageDestinationFinalize(target))
    }

    /// The smallest box around the white part.
    private func box(_ image: CGImage) throws -> CGRect? {
        let paint = try RealESRGANEngine.pixels(image, width: image.width, height: image.height)
        let on = (0 ..< image.width * image.height).filter { paint[$0 * 4] > 0 }
        guard let top = on.first, let bottom = on.last else { return nil }
        let across = on.map { $0 % image.width }, left = across.min() ?? 0, right = across.max() ?? 0
        return CGRect(x: left, y: top / image.width, width: right - left + 1, height: bottom / image.width - top / image.width + 1)
    }

    @Test func theWhitePartGrowsALittleAndNearBlackStaysBlack() throws {
        let part = CGRect(x: 40, y: 50, width: 20, height: 10)
        let grown = try EraseObjectRow.whitePart(of: mask(width: 200, height: 100, [part], on: 0.1), width: 200, height: 100)
        #expect(try box(grown) == part.insetBy(dx: -4, dy: -4))
        #expect(try Set(RealESRGANEngine.pixels(grown, width: 200, height: 100)) == [0, 255])
        let bigger = try EraseObjectRow.whitePart(of: mask(width: 100, height: 50, [CGRect(x: 20, y: 25, width: 10, height: 5)]), width: 200, height: 100)
        #expect(try box(bigger) == part.insetBy(dx: -4, dy: -4), "a mask made at half the size")
        let corner = try EraseObjectRow.whitePart(of: mask(width: 200, height: 100, [CGRect(x: 0, y: 0, width: 3, height: 3)]), width: 200, height: 100)
        #expect(try box(corner) == CGRect(x: 0, y: 0, width: 7, height: 7))
        #expect(throws: EraseObjectRow.MaskProblem.nothingWhite) { try EraseObjectRow.whitePart(of: mask(width: 20, height: 10, [], on: 0.2), width: 20, height: 10) }
        #expect(throws: EraseObjectRow.MaskProblem.allWhite) { try EraseObjectRow.whitePart(of: mask(width: 20, height: 10, [], on: 1), width: 20, height: 10) }
    }

    /// The photo is stored on its side. Upright it is 100 wide and 200 high, and the object is near its top left.
    @Test func theMaskIsTurnedWithThePhoto() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("erase-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        func shown(_ stored: CGImage, note: Int, mask: CGImage, byARow: Bool) throws -> CGRect? {
            let photo = base.appendingPathComponent("photo.jpg"), drawn = base.appendingPathComponent("mask.png")
            try save(stored, to: photo, orientation: note)
            try save(mask, to: drawn)
            return try box(EraseObjectRow.upright(drawn, photoURL: photo, photo: TripoSplatImage.readImage(photo), madeByARow: byARow))
        }
        let sideways = try picture(width: 200, height: 100, red: 90), upright = CGRect(x: 10, y: 20, width: 30, height: 40)
        // Orientation 6: the photo's top left is stored at the bottom left.
        let stored = CGRect(x: 20, y: 60, width: 40, height: 30)
        #expect(try shown(sideways, note: 6, mask: mask(width: 200, height: 100, [stored]), byARow: true) == upright)
        #expect(try shown(sideways, note: 6, mask: mask(width: 100, height: 200, [upright]), byARow: false) == upright)
        #expect(try shown(sideways, note: 6, mask: mask(width: 100, height: 200, [upright]), byARow: true) == upright, "a row that turned the photo itself")
        // Upside down, both ways of storing it have the same shape.
        let turned = CGRect(x: 130, y: 60, width: 40, height: 30), right = CGRect(x: 30, y: 10, width: 40, height: 30)
        #expect(try shown(sideways, note: 3, mask: mask(width: 200, height: 100, [turned]), byARow: true) == right)
        #expect(try shown(sideways, note: 3, mask: mask(width: 200, height: 100, [right]), byARow: false) == right)
        #expect(try shown(sideways, note: 1, mask: mask(width: 200, height: 100, [right]), byARow: true) == right)
        #expect(throws: EraseObjectRow.MaskProblem.otherShape) { try shown(sideways, note: 1, mask: mask(width: 100, height: 200, [upright]), byARow: true) }
        #expect(throws: EraseObjectRow.MaskProblem.otherShape) { try shown(sideways, note: 6, mask: mask(width: 100, height: 100, [upright]), byARow: false) }
    }

    private func executor(_ base: URL, _ erase: @escaping LaMaStage.Erase) throws -> RealExecutor {
        let entry = try entry()
        return RealExecutor(workspace: FlowWorkspace(root: base.appendingPathComponent("flows")), flowID: "photo",
                            blobDirectory: base.appendingPathComponent("blobs"),
                            makeModelStage: { _, _ in LaMaStage(modelID: "x", mask: nil, erase: erase) },
                            installedModelIDs: [entry.id], catalog: [entry])
    }

    /// Read Image twice, `Erase Object`, Save Image.
    @Test func theRowHandsOverThePhotoAndItsMask() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("erase-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let flow = FlowWorkspace(root: base.appendingPathComponent("flows")).directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try save(picture(width: 200, height: 100, red: 200), to: flow.appendingPathComponent("photo.png"))
        try save(mask(width: 200, height: 100, [CGRect(x: 40, y: 50, width: 20, height: 10)]), to: flow.appendingPathComponent("mask.png"))
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.png\n2. Read Image   mask.png\n3. Erase Object   (1,2)   LaMa Object Eraser\n4. Save Image   erased.png\n")
        #expect(doc.rows.map(\.task) == ["Read Image", "Read Image", "Erase Object", "Save Image"] && doc.rows[2].model == LaMaCheckpoint.display)
        // The stub gives back the mask it was handed, but only when the photo is the photo.
        let events = try await FlowInterpreter.run(doc, executor: executor(base) { photo, mask, _ in
            guard photo.width == 200, try RealESRGANEngine.pixels(photo, width: 200, height: 100)[0] == 200 else { throw LaMaError.unreadable }
            return mask
        })
        #expect(events.filter { $0.kind == .rowFailed }.map { $0.error ?? "" } == [])
        let saved = try TripoSplatImage.readImage(flow.appendingPathComponent("erased.png"))
        #expect(try box(saved) == CGRect(x: 36, y: 46, width: 28, height: 18))
        #expect(LaMaMask.current == nil)
    }

    @Test func theRowSaysWhatItCannotDo() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("erase-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        func image(_ name: String, _ picture: CGImage) throws -> Asset {
            let url = base.appendingPathComponent(name)
            try save(picture, to: url)
            return Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)])
        }
        let photo = try image("photo.png", picture(width: 200, height: 100, red: 200))
        let good = try image("good.png", mask(width: 200, height: 100, [CGRect(x: 40, y: 50, width: 20, height: 10)]))
        let black = try image("black.png", mask(width: 200, height: 100, [])), square = try image("square.png", mask(width: 90, height: 90, [CGRect(x: 1, y: 1, width: 9, height: 9)]))
        let words = Asset(items: [Item(kind: .text, value: "the bicycle", path: nil, sourceText: nil)])
        func refusal(_ settings: String?, _ inputs: [Asset]) async throws -> String {
            do {
                _ = try await executor(base) { photo, _, _ in photo }
                    .execute(path: "3", row: Row(task: "Erase Object", model: LaMaCheckpoint.display, settings: settings), inputs: inputs)
                return ""
            } catch { return "\(error) \(error.localizedDescription)" }
        }
        #expect(try await refusal(nil, [photo, good]).isEmpty)
        #expect(try await refusal("grow=9", [photo, good]).contains("Erase Object doesn't take settings"))
        #expect(try await refusal("grow=9", [photo, good]).contains("`grow=`"))
        #expect(try await refusal(nil, [photo, black]).contains("no white part"))
        #expect(try await refusal(nil, [photo, square]).contains("doesn't have the photo's shape"))
        #expect(try await !refusal(nil, [photo]).isEmpty)
        #expect(try await !refusal(nil, [photo, words]).isEmpty)
        #expect(try await !refusal(nil, [photo, good, good]).isEmpty)
    }

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Erase Object"))
        #expect(task.accepts == .tupleOf([.image, .image]) && task.gives == .single(.image) && task.refName == EraseObjectRow.refName)
        #expect(TaskFamilies.family(of: "Erase Object") == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Erase Object"), "\(task)")
            if task == "Erase Object" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Erase Object", catalog: catalog, claimableModelIDs: ids) == LaMaCheckpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(LaMaCheckpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "lama-object-eraser.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Erase Object"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
    }
}
