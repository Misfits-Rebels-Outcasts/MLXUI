import Foundation
import Testing
@testable import MLXUIKit

/// IM-2. Small folders in a temporary directory, with a store of their own.
@Suite("Model importer")
struct ModelImporterTests {
    private final class Place {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("im2-\(UUID().uuidString)").resolvingSymlinksInPath()
        var store: ModelStore { ModelStore(baseDirectory: base.appendingPathComponent("store")) }

        deinit { try? FileManager.default.removeItem(at: base) }

        func write(_ path: String, _ data: Data) throws {
            let url = base.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }

        /// A folder that passes every check.
        func model(_ name: String) throws -> URL {
            try write("\(name)/config.json", Data(#"{"model_type": "qwen3"}"#.utf8))
            try write("\(name)/tokenizer.json", Data("{}".utf8))
            try write("\(name)/tokenizer_config.json", Data(#"{"chat_template": "{{ messages }}"}"#.utf8))
            try write("\(name)/model.safetensors", Self.weights)
            return base.appendingPathComponent(name)
        }

        static let weights: Data = {
            let header = Data(#"{"w":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}"#.utf8)
            var data = Data((0..<8).map { UInt8(truncatingIfNeeded: header.count >> (8 * $0)) })
            data.append(header)
            data.append(Data(repeating: 7, count: 16))
            return data
        }()

        func names(in folder: URL) -> [String] {
            ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).sorted()
        }
    }

    private static let modelFiles = [".installed", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]

    @Test(arguments: [true, false])
    func aGoodFolderIsCopiedMarkedAndLeftAsItWas(sharing: Bool) async throws {
        let place = Place()
        let folder = try place.model("My Model")
        let importer = ModelImporter(store: place.store, allowsSharing: sharing, availableBytes: { _ in .max / 2 })
        let plan = await importer.plan(folder: folder)
        #expect(plan.canImport)
        #expect(plan.totalBytes > Int64(Place.weights.count))
        #expect(place.names(in: place.store.modelsDirectory).isEmpty)

        let model = try await importer.run(plan)
        #expect(model.id == "imported--My-Model")
        #expect(model.hfModelID == "imported/My-Model")
        #expect(model.displayName == "My Model")
        #expect(model.originalPath == folder.path)
        let copy = place.store.directory(forHFModelID: model.hfModelID)
        #expect(place.names(in: copy) == Self.modelFiles)
        #expect(try Data(contentsOf: copy.appendingPathComponent("model.safetensors")) == Place.weights)
        #expect(place.names(in: folder) == Self.modelFiles.filter { $0 != ".installed" })
        #expect(place.names(in: place.store.downloadsDirectory).isEmpty)
    }

    @Test func aHuggingFaceFolderIsCopiedAsRealFilesUnderTheRepositoryName() async throws {
        let place = Place()
        let blobs = try place.model("models--org--Some--Model/blobs")
        let snapshot = blobs.deletingLastPathComponent().appendingPathComponent("snapshots/abc")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        for name in place.names(in: blobs) {
            try FileManager.default.createSymbolicLink(
                atPath: snapshot.appendingPathComponent(name).path, withDestinationPath: "../../blobs/\(name)")
        }
        let importer = ModelImporter(store: place.store)
        for chosen in [blobs.deletingLastPathComponent(), snapshot] {
            #expect(await importer.plan(folder: chosen).name == "Some--Model")
        }
        let model = try await importer.run(await importer.plan(folder: snapshot))
        try FileManager.default.removeItem(at: blobs.deletingLastPathComponent())
        let copy = place.store.directory(forModelID: model.id)
        #expect(await ModelFolderValidator.validate(folder: copy).canImport)
    }

    @Test func onlyTheFilesTheModelNeedsAreCopied() async throws {
        let place = Place()
        let folder = try place.model("Mixed")
        for extra in ["model.gguf", "pytorch_model.bin", "modeling.py", ".hidden.json", "consolidated.safetensors", "onnx/config.json"] {
            try place.write("Mixed/\(extra)", Place.weights)
        }
        try place.write("Mixed/LICENSE", Data("MIT".utf8))
        let importer = ModelImporter(store: place.store)
        let model = try await importer.run(await importer.plan(folder: folder))
        #expect(place.names(in: place.store.directory(forModelID: model.id)) == (Self.modelFiles + ["LICENSE"]).sorted())
    }

    @Test func aSecondImportGetsItsOwnNameAndReplacesNothing() async throws {
        let place = Place()
        let importer = ModelImporter(store: place.store)
        let plan = await importer.plan(folder: try place.model("Twin"))
        let first = try await importer.run(plan)
        let second = try await importer.run(plan)
        #expect(first.id == "imported--Twin")
        #expect(second.id == "imported--Twin-2")
        #expect(second.displayName == "Twin (2)")
        #expect(place.names(in: place.store.modelsDirectory) == [first.id, second.id])
    }

    @Test(arguments: [("Qwen3-8B-4bit", "Qwen3-8B-4bit"), ("Mein Modell (alt)", "Mein-Modell--alt"), ("..", "model"),
                      ("Modèle été", "Mod-le--t"), ("...hidden", "hidden")])
    func namesBecomePlainIDs(name: String, expected: String) {
        #expect(ModelImporter.slug(name) == expected)
    }

    // MARK: Nothing half-done

    @Test func aBadFolderIsNeverCopied() async throws {
        let place = Place()
        let folder = try place.model("Bad")
        try FileManager.default.removeItem(at: folder.appendingPathComponent("tokenizer.json"))
        let importer = ModelImporter(store: place.store)
        let plan = await importer.plan(folder: folder)
        #expect(!plan.canImport)
        await #expect(throws: ModelImportError.notImportable) { try await importer.run(plan) }
        #expect(place.names(in: place.store.modelsDirectory).isEmpty)
    }

    @Test func aFullDiskIsReportedBeforeCopyingAndOnlyWhenACopyIsNeeded() async throws {
        let place = Place()
        let folder = try place.model("Big")
        let copying = await ModelImporter(store: place.store, allowsSharing: false, availableBytes: { _ in 1_000 }).plan(folder: folder)
        #expect(copying.report.canImport)
        #expect(!copying.canImport)
        #expect(copying.diskProblem?.contains("Not enough disk space") == true)
        let sharing = await ModelImporter(store: place.store, availableBytes: { _ in 1_000 }).plan(folder: folder)
        #expect(sharing.sharesDisk == sharing.canImport)
    }

    @Test(arguments: [true, false])
    func filesThatChangeAfterTheCheckLeaveNothingBehind(removed: Bool) async throws {
        let place = Place()
        let folder = try place.model("Moving")
        let importer = ModelImporter(store: place.store)
        let plan = await importer.plan(folder: folder)
        if removed {
            try FileManager.default.removeItem(at: folder.appendingPathComponent("model.safetensors"))
        } else {
            try place.write("Moving/model.safetensors", Place.weights.dropLast())
        }
        await #expect(throws: (any Error).self) { try await importer.run(plan) }
        #expect(place.names(in: place.store.modelsDirectory).isEmpty)
        #expect(place.names(in: place.store.downloadsDirectory).isEmpty)
    }

    @Test func aStoppedImportLeavesNothingBehind() async throws {
        let place = Place()
        let importer = ModelImporter(store: place.store, allowsSharing: false, availableBytes: { _ in .max / 2 })
        let plan = await importer.plan(folder: try place.model("Stopped"))
        let task = Task {
            // Stops itself part-way: the first progress report comes after the first piece is written.
            try await importer.run(plan) { _ in withUnsafeCurrentTask { $0?.cancel() } }
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(place.names(in: place.store.modelsDirectory).isEmpty)
        #expect(place.names(in: place.store.downloadsDirectory).isEmpty)
    }

    // MARK: Registry

    private func record(_ model: ImportedModel) -> InstalledModel {
        InstalledModel(installedAt: "2026-12-24T00:00:00Z", variant: model.hfModelID, path: "models/\(model.id)",
                       sizeBytes: model.sizeBytes, source: InstalledModel.importedSource, displayName: model.displayName,
                       originalPath: model.originalPath)
    }

    @Test @MainActor func theRegistryKeepsAnImportAcrossSavesAndRelaunch() async throws {
        let place = Place()
        let importer = ModelImporter(store: place.store)
        let model = try await importer.run(await importer.plan(folder: try place.model("Kept")))
        let manager = InstallManager(store: place.store)
        for _ in 0..<2 {
            manager.saveRegistry(installedIDs: [model.id], browserData: nil, imported: [model.id: record(model)])
        }
        let saved = try JSONDecoder().decode(InstalledModels.self, from: Data(contentsOf: place.store.installedRegistryURL))
        let entry = try #require(saved.models[model.id])
        #expect(entry.displayName == "Kept")
        #expect(entry.originalPath == model.originalPath)
        #expect(entry.installedAt == "2026-12-24T00:00:00Z")
        #expect(InstallManager(store: place.store).loadInstalled(modelIDs: Set(saved.models.keys), catalog: []) == [model.id])

        manager.uninstallImported(model.id)
        #expect(!FileManager.default.fileExists(atPath: place.store.directory(forModelID: model.id).path))
        #expect(FileManager.default.fileExists(atPath: model.originalPath))
    }

    @Test @MainActor func removingAnImportNeverReachesOtherFolders() throws {
        let place = Place()
        try place.write("store/models/mlx-community--X/config.json", Data())
        let manager = InstallManager(store: place.store)
        for id in ["mlx-community--X", "imported--/../mlx-community--X"] { manager.uninstallImported(id) }
        #expect(place.names(in: place.store.modelsDirectory) == ["mlx-community--X"])
    }

    @Test @MainActor func aRegistryFromBeforeImportsStillReads() throws {
        let old = #"{"version":1,"models":{"a--b":{"installedAt":"x","variant":"a/b","path":"models/a--b","sizeBytes":1}}}"#
        let decoded = try JSONDecoder().decode(InstalledModels.self, from: Data(old.utf8))
        #expect(decoded.models["a--b"]?.source == nil)
        let again = try JSONEncoder().encode(decoded)
        #expect(!String(decoding: again, as: UTF8.self).contains("source"))
    }

    // MARK: The sheet's steps

    @Test @MainActor func aSessionChecksThenImportsThenRegisters() async throws {
        let place = Place()
        var registered: [ImportedModel] = []
        let session = ModelImportSession(folder: try place.model("Shown"), importer: ModelImporter(store: place.store)) {
            registered.append($0)
        }
        session.start()
        #expect(!session.isImporting)
        await session.check()
        guard case .ready(let plan) = session.phase else { Issue.record("not ready"); return }
        #expect(plan.canImport)
        session.start()
        for _ in 0..<500 where session.isImporting { try await Task.sleep(for: .milliseconds(10)) }
        guard case .finished(let model) = session.phase else { Issue.record("not finished: \(session.phase)"); return }
        #expect(registered == [model])
    }
}
