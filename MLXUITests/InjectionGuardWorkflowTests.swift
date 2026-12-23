import Foundation
import Testing
@testable import MLXUIKit

/// Prompt Injection Guard on a `Gate` row: the wiring, the `safe`/`injection` rule and the run, with a fake engine.
@MainActor
struct InjectionGuardWorkflowTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        return try JSONDecoder().decode(
            BrowserData.self, from: Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json")))
            .domains.flatMap(\.allModels)
    }

    private func registry() -> ModelRegistry {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        return registry
    }

    private func row(_ task: String = "Gate", tags: [String] = ["safe", "injection"]) -> Row {
        Row(id: UUID(), task: task, model: InjectionGuardCheckpoint.display, settings: "Is it safe?", tags: tags)
    }

    private func executor(score: Double) throws -> RealExecutor {
        let catalog = try catalog()
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("guard-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        var executor = RealExecutor(
            workspace: FlowWorkspace(root: base.appendingPathComponent("flows")), flowID: "probe",
            blobDirectory: base.appendingPathComponent("blobs"),
            makeModelStage: { _, _ in throw StageError.unsupportedModel(id: "probe", kind: .llm) },
            installedModelIDs: Set(catalog.map(\.id)), catalog: catalog)
        executor.askGuard = { _, _ in InjectionGuardVerdict(windowScores: [score], tokenCount: 5) }
        return executor
    }

    private func run(_ row: Row, score: Double) async throws -> (executor: RealExecutor, output: Asset) {
        let executor = try executor(score: score)
        let input = Asset(items: [Item(kind: .text, value: "page text", path: nil, sourceText: nil)])
        let output = try await executor.execute(
            path: "1", row: row, inputs: [input], transcript: nil, context: nil, usedFlowContent: nil)
        return (executor, output)
    }

    @Test func onlyTheGuardModuleClaimsTheEntry() throws {
        let entry = try #require(catalog().first { $0.family == InjectionGuardCheckpoint.family })
        #expect(registry().bestModule(for: entry)?.sdk is InjectionGuardSDK)
        #expect(!LayaSDK().claimsAny(entry) && !CLMSDK().claimsAny(entry) && !ClefSDK().claimsAny(entry))
        #expect(ModelSupport.unsupportedReason(for: entry) == nil)
    }

    @Test func theNameResolvesAndTheManifestIsBundled() throws {
        let bridge = try #require(CatalogBridge.entry(for: InjectionGuardCheckpoint.display))
        #expect(bridge.pinnedID == InjectionGuardCheckpoint.repository && bridge.equivalence == .same)
        let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
        #expect(manifest.id == InjectionGuardCheckpoint.repository)
        #expect(manifest.tasks == ["Gate"])
        #expect(manifest.settings.isEmpty)
        #expect(manifest.resources?.diskGB == 0.6)
        #expect(try manifest.resources?.ramGB == catalog().first { $0.family == InjectionGuardCheckpoint.family }?.ramGB)
    }

    @Test func offeredLastOnGateAndNowhereElse() throws {
        let catalog = try catalog()
        let registry = registry()
        let claimable = Set(catalog.filter { registry.bestModule(for: $0) != nil }.map(\.id))
        for task in TaskCatalog.allTasks().map(\.name) {
            let pool = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
            #expect(pool.contains { $0.modelEntry?.family == InjectionGuardCheckpoint.family } == (task == "Gate"), "\(task)")
        }
        #expect(TaskModels.seededModels(forTask: "Gate").suffix(2) == [InjectionGuardCheckpoint.display, DeciderFlashCheckpoint.display])
        #expect(TaskModels.defaultModel(forTask: "Gate", catalog: catalog, claimableModelIDs: claimable) == "Laya 0.4B")
    }

    @Test(arguments: [(0.9, "injection"), (0.5, "injection"), (0.1, "safe")])
    func gateFiresTheTagAndPassesTheTextOn(score: Double, tag: String) async throws {
        for tags in [["safe", "injection"], ["injection", "safe"]] {
            let (executor, output) = try await run(row(tags: tags), score: score)
            #expect(executor.lastTag == tag)
            #expect(output.items.first?.value == "page text")
            let detail = try #require(executor.lastDeciderDetail)
            #expect(detail.probabilities.map(\.label) == tags)
            #expect(detail.probabilities.first { $0.label == "injection" }?.probability == score)
            #expect(!detail.stateTruncated)
        }
    }

    @Test(arguments: [["yes", "no"], ["safe"], ["safe", "injection", "unsure"], ["safe", "unsafe"], ["safe", "safe"]])
    func otherTagsAreRefusedByName(tags: [String]) async throws {
        await #expect(performing: { try await run(row(tags: tags), score: 0.9) }, throws: { error in
            guard case FlowError.stageFailure(_, let message) = error else { return false }
            return message.contains("Prompt Injection Guard") && message.contains("tags safe and injection")
        })
    }

    @Test(arguments: ["Classify", "Score", "Judge"])
    func otherTasksAreRefusedByName(task: String) async throws {
        await #expect(performing: { try await run(row(task), score: 0.9) }, throws: { error in
            guard case FlowError.stageFailure(_, let message) = error else { return false }
            return message.contains("works only in Gate rows")
        })
    }

    @Test func theInspectorKnowsTheRowHasNoPrompt() throws {
        #expect(try RealExecutor.decisionEngineBoundModel(for: row(), catalog: catalog())?.family == InjectionGuardCheckpoint.family)
    }
}

private extension ModelSDK {
    func claimsAny(_ model: ModelEntry) -> Bool { claim(model) != .no }
}
