import Testing
import Foundation
@testable import MLXUIKit

/// FX-4 (SH-F24, SH-F25; SPEC-Q267): a negative `top_k` on Keyword Search and Rerank is refused by name, before the row
/// ranks anything, instead of trapping in `prefix`. `0`, a positive number and an absent `top_k` behave as before; a
/// Rerank `top_k` that isn't a whole number stays ignored. Rerank runs through `stageConfig` only (no weights load);
/// Keyword Search runs on a small index written into a temporary folder.
@Suite(.serialized)
struct CatFlowNegativeTopKTests {

    nonisolated static let flow = "f"
    private static let detail = "can't be negative: use 0 or more"

    // MARK: - Keyword Search

    private func search(_ settings: String) async throws -> [String] {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let directory = workspace.directory(for: Self.flow)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let chunks = ["Katze eins", "Katze zwei", "Katze drei", "Chat noir", "Maus"]
        let items = try chunks.indices.map { offset in
            let url = directory.appendingPathComponent("v\(offset).npy")
            try NpyCodec.save([Float(offset), 1], to: url)
            return Item(kind: .vector, value: nil, path: url, sourceText: nil)
        }
        let texts = Asset(items: chunks.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
        let index = try await StoreIndexTool(workspace: workspace, flowID: Self.flow, settings: "wissen.index")
            .run(inputs: [texts, Asset(items: items)])
        let query = Asset(items: [Item(kind: .text, value: "Katze", path: nil, sourceText: nil)])
        let out = try await KeywordSearchTool(workspace: workspace, flowID: Self.flow, settings: settings)
            .run(inputs: [index, query])
        return out.items.map { $0.value ?? "" }
    }

    @Test(arguments: ["-1", "-100"])
    func keywordSearchRefusesANegativeTopKByName(value: String) async throws {
        do {
            _ = try await search("top_k=\(value)")
            Issue.record("expected a refusal for top_k=\(value)")
        } catch let error as FlowError {
            #expect(error == .invalidSettings(row: "Keyword Search", setting: "top_k", detail: Self.detail),
                    "\(error)")
            #expect(String(describing: error)
                    == "Keyword Search's top_k setting is malformed — \(Self.detail), then run again.")
        }
    }

    @Test func keywordSearchKeepsZeroPositiveAndAbsentTopK() async throws {
        #expect(try await search("top_k=0") == [])
        #expect(try await search("top_k=2") == ["Katze eins", "Katze zwei"])
        #expect(try await search("top_k=99").count == 3)
        #expect(try await search("").count == 3)
    }

    // MARK: - Rerank (stageConfig only)

    private func makeExecutor() -> RealExecutor {
        RealExecutor(
            workspace: FlowWorkspace(root: FileManager.default.temporaryDirectory),
            flowID: "fx4",
            blobDirectory: FileManager.default.temporaryDirectory,
            makeModelStage: { _, _ in throw FlowError.stageFailure(row: "fx4", message: "no model is loaded here") },
            installedModelIDs: [],
            catalog: [])
    }

    private func config(_ settings: String) throws -> StageConfig {
        let desc = try #require(TaskCatalog.get("Rerank"))
        return try makeExecutor().stageConfig(
            for: desc, row: Row(task: "Rerank", model: "Qwen3 Reranker 0.6B", settings: settings), path: "3")
    }

    @Test(arguments: ["-1", "-100"])
    func rerankRefusesANegativeTopKByName(value: String) throws {
        #expect(throws: FlowError.invalidSettings(row: "3", setting: "top_k", detail: Self.detail)) {
            _ = try config("query=Rückerstattung; top_k=\(value)")
        }
    }

    @Test func rerankKeepsZeroPositiveAbsentAndNonIntegerTopK() throws {
        #expect(try config("query=Rückerstattung; top_k=0").topK == 0)
        #expect(try config("query=Rückerstattung; top_k=3").topK == 3)
        #expect(try config("query=Rückerstattung").topK == nil)
        for ignored in ["abc", "2.5", "-1.5", ""] {
            #expect(try config("query=Rückerstattung; top_k=\(ignored)").topK == nil, "\(ignored)")
        }
    }

    // MARK: - the validator doesn't look at it

    private func codes(_ rows: [String]) throws -> [String] {
        let source = (["mlxflow 0.8"] + rows.enumerated().map { "\($0.offset + 1). \($0.element)" })
            .joined(separator: "\n") + "\n"
        return FlowValidator.checkFlow(try CatParser.parseForValidation(source),
                                       registry: CuratedManifest.installedFlowRegistry()).map(\.code)
    }

    /// The refusal is run-time only: a flow with `top_k=-1` checks exactly as it does with `top_k=1`.
    @Test func theValidatorGivesTheSameCodesForANegativeTopK() throws {
        for (negative, positive) in [
            (["Template \"Katze\"", "Read Index wissen.index", "Keyword Search (2,1) top_k=-1"],
             ["Template \"Katze\"", "Read Index wissen.index", "Keyword Search (2,1) top_k=1"]),
            (["Template \"Rückerstattung\"", "Rerank Qwen3 Reranker 0.6B   query=Frist; top_k=-1"],
             ["Template \"Rückerstattung\"", "Rerank Qwen3 Reranker 0.6B   query=Frist; top_k=1"]),
        ] {
            #expect(try codes(negative) == codes(positive), "\(negative)")
        }
    }

    /// BV-2 (owner go, Boo, 2026-12-23): Find the Right Passage is the one bundled flow with such a row, and its `top_k` is 2,
    /// so the refusal still reaches no bundled flow.
    @Test func theOneBundledFlowWithARerankRowAsksForTwo() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["BasicGallery", "Gallery", "Workspaces"] {
            let directory = repository.appendingPathComponent("MLXUI/Resources/\(folder)")
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                if text.contains("Keyword Search") || text.contains("Rerank") { users.append(file) }
            }
        }
        #expect(users == ["23-FindThePassage.cat"], "\(users)")
        let rerank = try GalleryLoader.loadDocument(flowID: "23-FindThePassage").rows.first { $0.task == "Rerank" }
        #expect(FlowSettings(rerank?.settings).value(for: "top_k") == "2")
    }
}
