import AppKit
import CryptoKit
import Foundation
import Jinja
import MLXLMCommon
import MLXVLM
import SwiftUI
import Testing
@testable import MLXUIKit

/// Fara1.5 without its weights: the prompt, reading its steps, the screen, and who claims it.
@MainActor
struct FaraTests {
    private static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    private static func fixture(_ name: String) throws -> String {
        try String(contentsOf: root.appendingPathComponent("Fixtures/Fara/\(name)"), encoding: .utf8)
    }

    private func catalog() throws -> [ModelEntry] {
        let data = try Data(contentsOf: Self.root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry { try #require(try catalog().first { $0.hfModelId == FaraCheckpoint.repository }) }

    private func call(_ arguments: String, thinking: String = "") -> String {
        "\(thinking)<tool_call>\n{\"name\": \"computer_use\", \"arguments\": \(arguments)}\n</tool_call>"
    }

    // MARK: The prompt

    @Test func theSystemPromptIsMicrosofts() throws {
        #expect(FaraPrompt.system == (try Self.fixture("system_prompt.txt")))
    }

    @Test func theRequestRendersAsPythonRendersIt() throws {
        let source = try Self.fixture("chat_template.jinja")
        let sha = SHA256.hash(data: Data(source.utf8)).map { String(format: "%02x", $0) }.joined()
        #expect(FaraCheckpoint.components.first { $0.path == "chat_template.jinja" }?.sha256 == sha)
        let page = try #require(FaraPage.shop())
        let input = FaraEngine.userInput(goal: "Buy the café-blue mug", image: page.image)
        #expect(input.images.count == 1)
        let template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        let rendered = try template.render(["messages": try Value(any: Qwen3VLMessageGenerator().generate(from: input)),
                                            "add_generation_prompt": true])
        #expect(rendered == (try Self.fixture("prompt_golden.txt")))
    }

    // MARK: Reading a step

    @Test func readsThinkingAndAClick() throws {
        let step = try FaraStep(reply: call(#"{"action": "left_click", "coordinate": [250, 900]}"#, thinking: "The mug is blue.\n</think>\n\n"))
        #expect(step.thoughts == "The mug is blue.")
        #expect(step.action == .click(.init(x: 0.25, y: 0.9)))
        #expect(step.plainText == "Click here\n25 % from the left, 90 % from the top")
    }

    @Test(arguments: [
        (#"{"action": "type", "text": "Müller \"GmbH\""}"#, FaraStep.Action.type("Müller \"GmbH\"")),
        (#"{"action": "key", "keys": ["Control", "a"]}"#, .press(["Control", "a"])),
        (#"{"action": "scroll", "pixels": -500}"#, .scroll(-0.5)),
        (#"{"action": "hscroll", "pixels": 100}"#, .scrollSideways(0.1)),
        (#"{"action": "visit_url", "url": "https://example.com"}"#, .open("https://example.com")),
        (#"{"action": "history_back"}"#, .goBack),
        (#"{"action": "web_search", "query": "mugs"}"#, .search("mugs")),
        (#"{"action": "read_page_answer_question", "question": "Price?"}"#, .readPage(question: "Price?")),
        (#"{"action": "pause_and_memorize_fact", "fact": "EUR 14.50"}"#, .remember("EUR 14.50")),
        (#"{"action": "ask_user_question", "question": "Your name?"}"#, .ask("Your name?")),
        (#"{"action": "wait"}"#, .wait(seconds: 3)),
        (#"{"action": "terminate", "answer": "Done"}"#, .finish(answer: "Done")),
        (#"{"action": "left_click_drag", "coordinate": [1000, 0]}"#, .drag(to: .init(x: 1, y: 0))),
    ])
    func readsEveryKindOfStep(arguments: String, expected: FaraStep.Action) throws {
        #expect(try FaraStep(reply: call(arguments)).action == expected)
    }

    @Test func everyActionThePromptOffersIsKnown() throws {
        let names = try #require(FaraPrompt.system.firstMatch(of: #/"enum": \[([^\]]+)\]/#)?.1)
            .split(separator: ",").map { $0.trimmingCharacters(in: CharacterSet(charactersIn: " \"")) }
        #expect(names.count == 18)
        for name in names {
            let all = "{\"action\": \"\(name)\", \"coordinate\": [1, 2], \"text\": \"a\", \"keys\": [\"a\"], \"pixels\": 1, \"url\": \"a\", "
                + "\"query\": \"a\", \"question\": \"a\", \"fact\": \"a\", \"time\": 1, \"answer\": \"a\"}"
            #expect(throws: Never.self, "\(name)") { try FaraStep(reply: call(all)) }
        }
    }

    @Test func refusesWhatItCannotRead() {
        #expect(throws: FaraError.noAction) { try FaraStep(reply: "I would click the button.") }
        #expect(throws: FaraError.noAction) { try FaraStep(reply: "<tool_call>\nnot json\n</tool_call>") }
        #expect(throws: FaraError.unknownAction("fly")) { try FaraStep(reply: call(#"{"action": "fly"}"#)) }
        #expect(throws: FaraError.incompleteAction("left_click")) { try FaraStep(reply: call(#"{"action": "left_click"}"#)) }
        #expect(throws: FaraError.incompleteAction("left_click")) { try FaraStep(reply: call(#"{"action": "left_click", "coordinate": [1200, 5]}"#)) }
        #expect(throws: FaraError.incompleteAction("type")) { try FaraStep(reply: call(#"{"action": "type"}"#)) }
    }

    // MARK: The screen

    private func finished(_ reply: @escaping FaraStage.Reply, goal: String = "Buy the blue mug") async throws -> FaraRunModel {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("page-\(UUID().uuidString).png")
        let page = try #require(FaraPage.shop())
        try #require(PNGEncoder.pngData(from: page.image)).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let model = FaraRunModel()
        model.choose(url)
        await model.settle()
        model.goal = goal
        model.start { FaraStage(modelID: "x", goal: $0.prompt, reply: reply) }
        await model.settle()
        return model
    }

    @Test func theScreenShowsTheStepOrAPlainError() async throws {
        let reply = call(#"{"action": "left_click", "coordinate": [139, 331]}"#, thinking: "The blue mug is first, so I add it to the cart.\n</think>\n\n")
        let good = try await finished { goal, image in
            #expect(goal == "Buy the blue mug" && image.width == 1440)
            return reply
        }
        #expect(good.step?.point == .init(x: 0.139, y: 0.331))
        try render(good, "step")
        try render(good, "step-dark", scheme: .dark)
        good.goal = "Something else"
        #expect(good.step == nil, "a step never outlives the goal it answers")

        let bad = try await finished { _, _ in "no call" }
        #expect(bad.errorText == FaraError.noAction.errorDescription && bad.step == nil)
        try render(bad, "error")
        let stopped = try await finished { _, _ in throw CancellationError() }
        #expect(stopped.errorText == nil && stopped.step == nil && !stopped.isRunning)
        let blank = try await finished({ _, _ in reply }, goal: "  ")
        #expect(!blank.canRun && blank.step == nil)
        try render(FaraRunModel(), "empty")
    }

    private func render(_ model: FaraRunModel, _ name: String, scheme: ColorScheme = .light) throws {
        let entry = try entry()
        let stage = try FaraSDK().makeStage(for: entry, config: .default)
        let size = NSRect(x: 0, y: 0, width: 900, height: 760)
        let host = NSHostingView(rootView: FaraRunView(entry: entry, handedStage: stage, model: model)
            .background(Color(nsColor: .windowBackgroundColor)).environment(\.colorScheme, scheme))
        host.frame = size
        host.layoutSubtreeIfNeeded()
        let rep = try #require(host.bitmapImageRepForCachingDisplay(in: size))
        host.cacheDisplay(in: size, to: rep)
        let png = try #require(rep.representation(using: .png, properties: [:]))
        Attachment.record(png, named: "fara-\(name).png")   // kept in the test result bundle, for a look
        #expect(png.count > 20_000, "\(name) is blank")
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == FaraCheckpoint.family && entry.displayName == FaraCheckpoint.display)
        #expect(entry.runnerKind == .webagent)
        #expect(InstalledModelIndex.kind(modelType: "vision", family: entry.family) == .webagent)
        #expect(entry.license == "mit")
        let bytes = FaraCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.01)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == FaraCheckpoint.components.map(\.path))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = MLXUIKit.ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "fara")
        for other in try catalog() where other.hfModelId != FaraCheckpoint.repository {
            #expect(FaraSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    @Test func noWorkflowRowOffersIt() throws {
        let catalog = try catalog()
        for task in ["Describe Image", "Ask Image", "OCR", "Extract Structured", "Summarize"] {
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: Set(catalog.map(\.id)))
            #expect(!derived.contains { $0.modelEntry?.hfModelId == FaraCheckpoint.repository }, "\(task)")
        }
    }

    @Test func theBookingFitsTheCatalogFigure() throws {
        let files = try #require(FaraCheckpoint.components.first { $0.path == "model.safetensors" }).bytes
        let booked = Double(files) * ModelWeightCharge.loadFactor + Double(ModelLoadProfile.entry(for: .webagent).workingSetBytes)
        #expect(abs(booked / 1e9 - (try entry().ramGB)) < 0.1)
    }
}
