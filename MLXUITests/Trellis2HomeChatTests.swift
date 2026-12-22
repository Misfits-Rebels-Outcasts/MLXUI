import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

/// AM-HC (TRELLIS.2 backlog, owner "3. yes", 2026-12-19): Home chat's `make_3d_model` tool. The spec, the prompt cue that
/// offers it (and keeps the depth map and the image generator out of a 3D-model request), the candidate it resolves to, and
/// the `Save File` row "Save as workflow" writes for its GLB.
@MainActor @Suite struct Trellis2HomeChatTests {

    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func tools(_ prompt: String, attached: Set<Kind> = [.image],
                       router: ToolExposurePolicy.Router = .mlx(hasVision: false)) -> [String] {
        let entry = makeEntry(id: "m", displayName: "M", modelType: .llm, ramGB: 2)
        var statuses: [String: ModelToolStatus] = [:]
        for spec in ModelToolSpec.modelTools { statuses[spec.name] = .ready(entry) }
        return ToolExposurePolicy.select(ToolExposurePolicy.Input(
            router: router, modelToolsEnabled: true, conversationAssetKinds: attached, turnAssetKinds: attached, prompt: prompt,
            statuses: statuses, enabledTools: [], gateAmbiguousTools: router == .appleIntelligence)).tools
    }

    @Test func theSpecRunsReconstructMeshOnAnImageAndGivesAFile() throws {
        let spec = try #require(ModelToolSpec.spec(named: "make_3d_model"))
        #expect(spec.task == "Reconstruct Mesh")
        #expect(spec.input == .image)
        #expect(spec.output == .file)
        #expect(spec.paramNames == ["seed"])
        #expect(spec.param(named: "seed")?.placement == .setting(rowKey: "seed"))
        #expect(spec.param(named: "seed")?.required == false)
        #expect(spec.description.contains("minutes"))
        #expect(ModelToolSpec.specs(forTask: "Reconstruct Mesh").map(\.name) == ["make_3d_model"])
    }

    @Test func theSeedReachesTheStageConfig() throws {
        let desc = try #require(TaskCatalog.get("Reconstruct Mesh"))
        let exec = RealExecutor(workspace: FlowWorkspace(root: FileManager.default.temporaryDirectory), flowID: "am-hc",
                                blobDirectory: FileManager.default.temporaryDirectory,
                                makeModelStage: { _, _ in throw StageError.modelNotInstalled(id: "x") },
                                installedModelIDs: [], catalog: [])
        let config = try exec.stageConfig(for: desc, row: Row(task: desc.name, model: "TRELLIS.2", settings: "seed=7"))
        #expect(config.seed == 7)
    }

    @Test func theCandidateIsTrellis2() throws {
        let entries = try catalog()
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        let claim = Set(entries.filter { registry.bestModule(for: $0) != nil }.map(\.id))
        let candidates = CapabilityResolver.orderedCandidates(task: "Reconstruct Mesh", kinds: nil, catalog: entries,
                                                              claimableModelIDs: claim)
        #expect(candidates.map(\.hfModelId) == ["appautomaton/trellis2-mlx-8bit"])
    }

    @Test(arguments: ["make a 3D model of this photo", "Turn this into a 3d mesh", "can I get a GLB of the mug?",
                      "I want to 3D print this", "make it three-dimensional"])
    func aThreeDModelRequestOffersTheMeshToolOnly(prompt: String) {
        for router in [ToolExposurePolicy.Router.appleIntelligence, .mlx(hasVision: false)] {
            let offered = tools(prompt, router: router)
            #expect(offered.contains("make_3d_model"), "\(prompt)")
            #expect(!offered.contains("estimate_depth"), "\(prompt)")
            #expect(!offered.contains("generate_image"), "\(prompt)")
        }
    }

    @Test func depthAndDrawingKeepTheirOwnCues() {
        #expect(tools("make a depth map").contains("estimate_depth"))
        #expect(tools("is this photo 3d?").contains("estimate_depth"))
        #expect(!tools("is this photo 3d?").contains("make_3d_model"))
        #expect(tools("draw a picture of a cat", attached: []).contains("generate_image"))
        #expect(tools("draw a cat, then make a 3D model of it").contains("generate_image"))
    }

    @Test func anImageWithoutTheCueAndACueWithoutAnImageOfferNothing() {
        #expect(!tools("what does this say?").contains("make_3d_model"))
        #expect(!tools("make a 3D model of a teapot", attached: []).contains("make_3d_model"))
    }

    @Test func saveAsWorkflowWritesASaveFileRowForTheGLB() throws {
        let trace = ModelToolTrace(
            events: [
                .init(kind: .user, text: "make a 3D model of this photo", attachments: ["a1"]),
                .init(kind: .tool, tool: "make_3d_model", assetArgument: "a1", output: "a2"),
                .init(kind: .assistant, text: "Here is the model.", modelID: "apple-intelligence"),
            ],
            assets: [
                .init(handle: "a1", kind: "image", name: "mug.png", fileName: "a1.png"),
                .init(handle: "a2", kind: "file", name: "make_3d_model result", fileName: "a2.glb",
                      rowText: "1. Reconstruct Mesh   TRELLIS.2", model: "TRELLIS.2"),
            ])
        let flow = ModelToolFlowBuilder.build(trace)
        let tasks = flow.document.rows.map(\.task)
        #expect(tasks.contains("Read Image"))
        #expect(tasks.contains("Reconstruct Mesh"))
        let save = try #require(flow.document.rows.first { $0.task == "Save File" }, "\(flow.text)")
        #expect(save.settings == "to=\"model.glb\"")
        #expect(!flow.text.contains("make_3d_model result"), "the GLB is saved, not listed as unsaved")
        #expect(try SaveFileSettings.parseTo(save.settings) == "model.glb")
    }
}
