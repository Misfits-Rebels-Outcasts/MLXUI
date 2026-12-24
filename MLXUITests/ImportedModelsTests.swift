import Foundation
import Testing
@testable import MLXUIKit

/// IM-3. How the rest of the app sees an imported model.
@Suite("Imported models")
struct ImportedModelsTests {
    private final class Place {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("im3-\(UUID().uuidString)")
        var store: ModelStore { ModelStore(baseDirectory: base) }

        deinit { try? FileManager.default.removeItem(at: base) }

        func model(_ id: String, config: String, weightBytes: Int) throws {
            let folder = store.directory(forModelID: id)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data(config.utf8).write(to: folder.appendingPathComponent("config.json"))
            try Data(count: weightBytes).write(to: folder.appendingPathComponent("model.safetensors"))
        }
    }

    private static let config = #"{"model_type": "qwen3", "max_position_embeddings": 40960, "quantization": {"group_size": 64, "bits": 4}}"#

    @MainActor private static func record(source: String? = "imported", name: String? = "My Model") -> InstalledModel {
        InstalledModel(installedAt: "2026-12-24T08:00:00Z", variant: "imported/My-Model", path: "models/imported--My-Model",
                       sizeBytes: 2_000, source: source, displayName: name, originalPath: "/somewhere/My Model")
    }

    @Test @MainActor func theEntrySaysWhatTheFilesSayAndNothingElse() throws {
        let place = Place()
        try place.model("imported--My-Model", config: Self.config, weightBytes: 2_000)
        let entry = ImportedModels.entry(id: "imported--My-Model", record: Self.record(), store: place.store)
        #expect(entry.displayName == "My Model")
        #expect(entry.hfModelId == "imported/My-Model")
        #expect(place.store.directory(forHFModelID: entry.hfModelId) == place.store.directory(forModelID: entry.id))
        #expect(entry.runnerKind == .llm)
        #expect(ChatSDK().claim(entry) != .no)
        #expect(entry.contextWindow == 40_960)
        #expect(entry.architecture == "qwen3")
        #expect(entry.paramSize == "4-bit · qwen3")
        #expect(entry.ramGB == ImportedModels.ramGB(weightBytes: 2_000))
        #expect(entry.benchmarks == nil && entry.speedTokensPerSec == nil && entry.communityDownloads == nil && entry.license == nil)
    }

    @Test @MainActor func aFolderNamedLikeANonChatFamilyIsStillAChatModel() throws {
        let place = Place()
        try place.model("imported--fara", config: #"{"model_type": "qwen3"}"#, weightBytes: 8)
        let entry = ImportedModels.entry(id: "imported--fara", record: Self.record(name: "fara"), store: place.store)
        #expect(entry.runnerKind == .llm)
        #expect(entry.contextWindow == nil)
        #expect(entry.paramSize == "qwen3")
    }

    /// An older version of the app drops the marks it doesn't know when it saves the file.
    @Test @MainActor func anImportIsRecognisedByItsIDAlone() {
        let records = ImportedModels.records(in: ["imported--My-Model": Self.record(source: nil, name: nil),
                                                  "mlx-community--Qwen3-4B-4bit": Self.record(source: nil, name: nil)])
        #expect(Array(records.keys) == ["imported--My-Model"])
        #expect(records["imported--My-Model"]?.source == InstalledModel.importedSource)
        #expect(records["imported--My-Model"]?.displayName == "My-Model")
    }

    @Test func theServerListsAServedImportByItsID() throws {
        let place = Place()
        try place.model("imported--My-Model", config: Self.config, weightBytes: 2_000)
        let installed: Set<String> = ["imported--My-Model", "mlx-community--Qwen3-4B-4bit"]
        let entries = ImportedModels.indexEntries(ids: installed, store: place.store)
        #expect(entries == [.init(id: "imported--My-Model", hfModelId: "imported/My-Model", kind: .llm,
                                  ramGB: ImportedModels.ramGB(weightBytes: 2_000), downloadSizeGB: 2_000 / 1e9)])
        let index = InstalledModelIndex.make(catalog: entries, installedIDs: installed)
        #expect(ServedModels.ids(served: ["imported/My-Model"], installed: index, appleFoundation: nil) == ["imported/My-Model"])
        #expect(ServedModels.ids(served: [], installed: index, appleFoundation: nil).isEmpty)
    }

    @Test func theDefaultModelIsAnImportOnlyWhenNothingElseIsInstalled() {
        let own = InstalledModelIndex.Entry(id: "a", hfModelId: "org/a", kind: .llm, ramGB: 6, downloadSizeGB: 4)
        let imported = InstalledModelIndex.Entry(id: "imported--b", hfModelId: "imported/b", kind: .llm, ramGB: 0.5, downloadSizeGB: 0.3)
        #expect(InstalledModelIndex(entries: [own, imported]).best(kind: .llm) == "a")
        #expect(InstalledModelIndex(entries: [imported]).best(kind: .llm) == "imported--b")
    }
}
