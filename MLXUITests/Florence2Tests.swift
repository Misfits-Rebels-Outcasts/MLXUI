import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// Florence-2 without its weights: how its words become a list, the Run screen's steps, and who claims it.
@MainActor
struct Florence2Tests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == Florence2Checkpoint.repository })
    }

    private func picture(width: Int, height: Int, _ pixel: (Int, Int) -> [UInt8]) throws -> CGImage {
        let bytes = (0 ..< height).flatMap { y in (0 ..< width).flatMap { x in pixel(x, y) } }
        return try RealESRGANEngine.picture(Data(bytes), width: width, height: height, clear: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    private func object(_ label: String, _ left: Int, _ top: Int, _ right: Int, _ bottom: Int) -> DetectedObject {
        DetectedObject(label: label, left: left, top: top, right: right, bottom: bottom)
    }

    // MARK: From the model's words to a list

    /// `cat` twice and a `picnic basket`, as the model writes them; 10 to 13 stand for the words.
    @Test func readsNamesAndPlaces() {
        let place = Int32(Florence2Engine.places.lowerBound)
        func words(_ tokens: [Int32]) -> String { tokens.map { [10: "cat", 11: " picnic", 12: " basket", 13: " "][$0] ?? "?" }.joined() }
        let cats: [Int32] = [0, 10, place + 100, place + 200, place + 500, place + 700, place, place, place + 999, place + 999]
        let basket: [Int32] = [11, 12, place + 10, place + 10, place + 20, place + 20, 2]
        let found = Florence2Engine.objects(cats + basket, width: 1_000, height: 500, words: words)
        #expect(found == [object("cat", 101, 100, 501, 350), object("cat", 1, 0, 1_000, 500), object("picnic basket", 11, 5, 21, 10)])
        // A box cut off by the end, one of no size, the same one again, and one without a name.
        let odd: [Int32] = [0, place, place, place + 9, place + 9, 10, place + 100, place + 200, place + 500, place + 700, place + 100, place + 200, place + 500, place + 700,
                            place + 5, place + 5, place + 5, place + 5, 13, place, place]
        #expect(Florence2Engine.objects(odd, width: 1_000, height: 500, words: words) == [object("cat", 101, 100, 501, 350)])
        #expect(Florence2Engine.objects([], width: 10, height: 10, words: words).isEmpty)
    }

    @Test func neverWritesTheSameThreeWordsTwice() {
        #expect(Florence2Engine.repeats(after: [1, 2]).isEmpty)
        #expect(Florence2Engine.repeats(after: [1, 2, 3, 1, 2]) == [3])
        #expect(Florence2Engine.repeats(after: [7, 7, 7]) == [7])
        #expect(Florence2Engine.repeats(after: [1, 2, 3, 1, 2, 4, 1, 2]) == [3, 4])
    }

    @Test func theWordListGivesText() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("words-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(#"{"model":{"vocab":{"cat":10,"Ġcaf":11,"Ã©":12}}}"#.utf8).write(to: url)
        #expect(try Florence2Words(contentsOf: url).text([10, 11, 12, 99]) == "cat café")
    }

    @Test func theListSurvivesAsText() throws {
        let list = [object("cat", 1, 2, 3, 4), object("table, \"round\"", 5, 6, 7, 8), object("cat", 9, 9, 10, 10)]
        #expect(try DetectedObjects.parse(DetectedObjects.csv(list)) == list)
        #expect(DetectedObjects.csv([]) == "object,left,top,right,bottom\n")
        #expect(try DetectedObjects.parse(DetectedObjects.csv([])).isEmpty)
        #expect(throws: DetectedObjects.BadList.self) { try DetectedObjects.parse("hello") }
        #expect(throws: DetectedObjects.BadList.self) { try DetectedObjects.parse("object,left,top,right,bottom\n\"a\",1,2,x,4") }
    }

    @Test func refusesWithoutItsFiles() async throws {
        let photo = try picture(width: 4, height: 4) { _, _ in [9, 9, 9, 255] }
        await #expect(throws: Florence2Error.notInstalled) {
            try await Florence2Engine.detect(photo, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Run screen

    @Test func chooseAndFind() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("florence-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        try #require(PNGEncoder.pngData(from: try picture(width: 20, height: 10) { _, _ in [90, 90, 90, 255] })).write(to: url)
        let cat = object("cat", 1, 2, 3, 4), model = Florence2RunModel(), works = Florence2Stage(modelID: "x") { _, _ in [cat] }
        #expect(model.start(stage: works) == nil)
        await model.choose(url)?.value
        #expect(model.photo?.width == 20 && model.canRun && model.objects == nil)
        await model.start(stage: Florence2Stage(modelID: "x") { _, _ in throw Florence2Error.notInstalled })?.value
        #expect(model.errorText == Florence2Error.notInstalled.errorDescription && model.objects == nil && model.canRun)
        await model.start(stage: works)?.value
        #expect(model.objects == [cat] && model.errorText == nil)
        await model.start(stage: Florence2Stage(modelID: "x") { _, _ in [] })?.value
        #expect(model.objects == [] && model.errorText == nil, "nothing found is an answer, not an error")
        let stopped = model.start(stage: Florence2Stage(modelID: "x") { _, _ in try await Task.sleep(for: .seconds(30)); return [cat] })
        model.stop()
        await stopped?.value
        #expect(model.objects == nil && model.errorText == nil && !model.isRunning)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == Florence2Checkpoint.family && entry.displayName == Florence2Checkpoint.display)
        #expect(entry.runnerKind == .detection && entry.license == "mit")
        #expect(entry.description?.contains("in English") == true)
        #expect(abs(Double(Florence2Checkpoint.components.reduce(0) { $0 + $1.bytes }) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["model.safetensors", "tokenizer.json"])
        #expect(EngineCache.shared.footprint(of: entry) == Florence2Checkpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(Florence2Checkpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "florence2")
        for other in try catalog() where other.hfModelId != Florence2Checkpoint.repository {
            #expect(Florence2SDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    // MARK: The `Detect Objects` row

    @Test func theRowIsOfferedWithThisModelOnly() throws {
        let catalog = try catalog(), ids = Set(catalog.map(\.id)), entry = try entry()
        let task = try #require(TaskCatalog.get("Detect Objects"))
        #expect(task.accepts == .single(.image) && task.gives == .single(.table) && TaskFamilies.family(of: task.name) == "Audio, image, video")
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: ids).compactMap(\.modelEntry)
            #expect(pool.contains { $0.id == entry.id } == (task == "Detect Objects"), "\(task)")
            if task == "Detect Objects" { #expect(pool.map(\.id) == [entry.id]) }
        }
        #expect(TaskModels.defaultModel(forTask: "Detect Objects", catalog: catalog, claimableModelIDs: ids) == Florence2Checkpoint.display)
        guard case let .runnable(slot, equivalence, note) = CatalogBridge.resolve(Florence2Checkpoint.display, catalog: catalog) else {
            Issue.record("the name doesn't resolve")
            return
        }
        #expect(slot.modelEntry?.id == entry.id && equivalence == .same && note == nil)
        let manifest = try #require(CuratedManifest.load(manifestFile: "florence-2-base.json"))
        #expect(manifest.id == entry.hfModelId && manifest.display == entry.displayName && manifest.tasks == ["Detect Objects"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.ramGB == entry.ramGB && manifest.resources?.diskGB == entry.downloadSizeGB)
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Detect Objects   Florence-2 Base\n3. Table to Text\n4. Save Text   list.csv\n")
        #expect(doc.rows.map(\.task) == ["Read Image", "Detect Objects", "Table to Text", "Save Text"] && doc.rows[1].model == Florence2Checkpoint.display)
    }

    /// A photo taken with the phone held upright is stored on its side, with a note saying so; the boxes are for the upright one.
    @Test func theRowGivesATableAndTakesNoSettings() async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("detect-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let photo = base.appendingPathComponent("photo.tiff")
        let target = try #require(CGImageDestinationCreateWithURL(photo as CFURL, UTType.tiff.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 40, height: 20) { _, _ in [200, 0, 0, 255] }, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(target))
        let entry = try entry()
        func executor(_ found: @escaping @Sendable (CGImage) -> [DetectedObject]) -> RealExecutor {
            RealExecutor(workspace: FlowWorkspace(root: base), flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                         makeModelStage: { _, _ in Florence2Stage(modelID: "x") { photo, _ in found(photo) } },
                         installedModelIDs: [entry.id], catalog: [entry])
        }
        let input = Asset(items: [Item(kind: .image, value: nil, path: photo, sourceText: nil)])
        let row = Row(task: "Detect Objects", model: Florence2Checkpoint.display, settings: nil)
        let output = try await executor { [DetectedObject(label: "cat, asleep", left: 1, top: 2, right: $0.width, bottom: $0.height)] }.execute(path: "2", row: row, inputs: [input])
        let table = try TableTool.readTable(from: #require(output.items.first?.path))
        #expect(output.items.first?.kind == .table && table.columns == ["object", "left", "top", "right", "bottom"] && table.rows.count == 1)
        #expect(table.rows[0][0] as? String == "cat, asleep" && table.rows[0].dropFirst().map { $0 as? Int } == [1, 2, 20, 40])
        let nothing = try await executor { _ in [] }.execute(path: "2", row: row, inputs: [input])
        #expect(try TableTool.readTable(from: #require(nothing.items.first?.path)).rows.isEmpty)
        do {
            _ = try await executor { _ in [] }.execute(path: "2", row: Row(task: "Detect Objects", model: Florence2Checkpoint.display, settings: "limit=1"), inputs: [input])
            Issue.record("a setting was accepted")
        } catch { #expect("\(error)".contains("Detect Objects doesn't take settings") && "\(error)".contains("`limit=`"), "\(error)") }
    }
}
