import Foundation
import Testing
@testable import MLXUIKit

/// The catalog entry, the pinned files, the claims and the wiring of NuExtract3.
@MainActor
struct NuExtractCatalogTests {
    private func loaded() throws -> (state: AppState, catalog: [ModelEntry], entry: ModelEntry) {
        let state = AppState()
        state.loadBrowserData()
        #expect(state.loadError == nil)
        let catalog = try #require(state.browserData).domains.flatMap { $0.allModels }
        return (state, catalog, try #require(catalog.first { $0.hfModelId == "numind/NuExtract3-mlx-nvfp4" }))
    }

    private func repoFiles() throws -> [String: Int64] {
        let data = try Data(contentsOf: NuExtractTemplateTests.fixtures.appendingPathComponent("repo-files.json"))
        let object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(object["repository"] as? String == NuExtractCheckpoint.repository)
        #expect(object["revision"] as? String == NuExtractCheckpoint.revision)
        let files = try #require(object["files"] as? [[String: Any]])
        return Dictionary(uniqueKeysWithValues: files.compactMap { file in
            guard let path = file["path"] as? String, let size = file["size"] as? NSNumber else { return nil }
            return (path, size.int64Value)
        })
    }

    @Test func entryFacts() throws {
        let (state, _, entry) = try loaded()
        #expect(entry.id == "numind--NuExtract3-mlx-nvfp4")
        #expect(entry.displayName == "NuExtract3")
        #expect(entry.family == "nuextract")
        #expect(entry.modelType == .vision)
        #expect(entry.source == .mlx)
        #expect(entry.license == "apache-2.0")
        #expect(entry.licenseUrl == "https://huggingface.co/numind/NuExtract3/blob/main/LICENSE")
        #expect(entry.variants?.count == 1, "one build ships")
        #expect(entry.variants?.first?.ramGB == entry.ramGB)
        #expect(entry.ramGB == 6.6, "the highest measured peak, 6.519 GB, rounded up")
        #expect(entry.contextWindow == NuExtractEngine.maxPromptTokens)
        let bytes = NuExtractCheckpoint.components.reduce(0) { $0 + $1.bytes }
        #expect(abs(entry.downloadSizeGB - Double(bytes) / 1e9) < 0.01)
        let vision = try #require(state.browserData?.domains.first { $0.id == "vision" })
        #expect(vision.allModels.last?.id == entry.id, "appended last in its leaf")
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    /// The pinned list is the repo's real listing: everything but the readme and git's own file, at the listed sizes.
    @Test func pinnedFilesMatchTheRepository() throws {
        let files = try repoFiles()
        let pinned = try #require(ModelFileSelector.pinnedComponents(for: NuExtractCheckpoint.repository))
        #expect(Set(pinned.map(\.path)) == Set(files.keys).subtracting(["README.md", ".gitattributes"]))
        for component in pinned {
            #expect(component.bytes == files[component.path], "\(component.path)")
            #expect(component.sha256.count == 64)
            #expect(component.revision == NuExtractCheckpoint.revision)
        }
        #expect(files["preprocessor_config.json"] == nil, "the repo has no flat image config, so the app writes one")
    }

    /// `.extract` by family; the same architecture under another family stays a vision model.
    @Test func dispatchAndClaims() throws {
        let (_, catalog, entry) = try loaded()
        #expect(entry.runnerKind == .extract)
        #expect(InstalledModelIndex.kind(modelType: entry.modelType.rawValue, family: entry.family) == .extract)
        #expect(catalog.filter { $0.runnerKind == .extract }.map(\.id) == [entry.id])
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: entry)?.sdk.id == "nuextract")
        #expect(catalog.filter { NuExtractSDK().claim($0) != .no }.map(\.id) == [entry.id])
        #expect(VLMSDK().claim(entry) == .no)
        #expect(NuExtractSDK().claim(makeEntry(family: "Qwen3.5", modelType: .vision)) == .no)
        #expect(NuExtractSDK() is any StageBooksOwnWeights)
    }

    /// Offered for Extract Structured only, last, and no default moves.
    @Test func offeredForExtractStructuredOnly() throws {
        let (_, catalog, entry) = try loaded()
        let claimable = Set(catalog.map(\.id))
        for task in TaskCatalog.catalog.keys.sorted() {
            let offered = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
                .contains { $0.modelEntry?.id == entry.id }
            #expect(offered == (task == "Extract Structured"), "\(task)")
        }
        #expect(TaskModels.models(forTask: "Extract Structured") == TaskModels.models(forTask: "Text to Table") + ["NuExtract3"])
        for task in TaskCatalog.catalog.keys.sorted() {
            #expect(TaskModels.defaultModel(forTask: task, catalog: catalog, claimableModelIDs: claimable)
                    == TaskModels.defaultModel(forTask: task, catalog: catalog.filter { $0.id != entry.id }, claimableModelIDs: claimable), "\(task)")
        }
        let manifest = try #require(CuratedManifest.load(manifestFile: "nuextract3.json"))
        #expect(manifest.id == NuExtractCheckpoint.repository)
        #expect(manifest.display == "NuExtract3")
        #expect(manifest.tasks == ["Extract Structured"])
        #expect(manifest.settings.isEmpty)
        guard case .runnable(let slot, let equivalence, let note) = CatalogBridge.resolve("NuExtract3", catalog: catalog) else {
            Issue.record("NuExtract3 doesn't resolve"); return
        }
        #expect(slot.modelEntry?.id == entry.id)
        #expect(equivalence == .same)
        #expect(note == nil)
    }

    /// Owner ruling (Boo, 2026-12-22): a new row starts with Ministral 3B. Checked through the editor's own add.
    @Test func aNewRowStartsWithMinistral() throws {
        let (state, catalog, _) = try loaded()
        #expect(TaskModels.defaultModel(forTask: "Extract Structured", catalog: catalog,
                                        claimableModelIDs: state.claimableModelIDs) == "Ministral 3B")
        let editor = FlowEditorModel(name: "nx")
        editor.modelCatalog = catalog
        editor.claimableModelIDs = state.claimableModelIDs
        editor.add(task: "Extract Structured")
        #expect(editor.document.rows.last?.task == "Extract Structured")
        #expect(editor.document.rows.last?.model == "Ministral 3B")
    }

    // MARK: - The written image config

    private func folder(template: String, processor: Bool = true) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nuextract-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try template.write(to: url.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        if processor {
            try FileManager.default.copyItem(at: NuExtractTemplateTests.fixtures.appendingPathComponent("processor_config.json"),
                                             to: url.appendingPathComponent("processor_config.json"))
        }
        return url
    }

    @Test func writesTheFlatImageConfigOnce() throws {
        let template = try String(contentsOf: NuExtractTemplateTests.fixtures.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let dir = try folder(template: template)
        defer { try? FileManager.default.removeItem(at: dir) }
        let target = dir.appendingPathComponent("preprocessor_config.json")
        VLMConfigNormalizer.writeNuExtractPreprocessorConfigIfNeeded(at: dir)
        let written = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: target)) as? [String: Any])
        #expect((written["image_mean"] as? [Double])?.count == 3)
        #expect((written["image_std"] as? [Double])?.count == 3)
        #expect(written["patch_size"] as? Int == 16)
        #expect(written["merge_size"] as? Int == 2)

        try "{}".write(to: target, atomically: true, encoding: .utf8)
        VLMConfigNormalizer.writeNuExtractPreprocessorConfigIfNeeded(at: dir)
        #expect(try String(contentsOf: target, encoding: .utf8) == "{}", "a file that is already there is kept")
    }

    @Test func leavesOtherModelsAlone() throws {
        for dir in [try folder(template: "{{ messages }}"), try folder(template: "【template_start】", processor: false)] {
            defer { try? FileManager.default.removeItem(at: dir) }
            VLMConfigNormalizer.writeNuExtractPreprocessorConfigIfNeeded(at: dir)
            #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("preprocessor_config.json").path))
        }
    }
}
