import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import MLXUIKit

struct InklingTests {
    @Test func parsesFramedAnswerAndToolWithoutLeakingReasoning() throws {
        let raw = "<|message_model|><|content_thinking|>private<|end_message|>"
            + "<|message_model|>weather<|content_invoke_tool_json|>"
            + #"{"name":"weather","args":{"city":"Berlin","days":[1,2]}}"#
            + "<|end_message|><|message_model|><|content_text|>Berlin<|end_message|>"
        let response = try InklingPrompt.parse(raw, reachedStop: true)
        #expect(response.visible == "Berlin")
        #expect(response.reasoning == "private")
        #expect(response.calls.map(\.function.name) == ["weather"])
        #expect(response.calls.first?.function.arguments["city"] == .string("Berlin"))
        #expect(throws: InklingError.incomplete) {
            try InklingPrompt.parse(raw, reachedStop: false)
        }
        #expect(throws: InklingError.invalidToolCall) {
            try InklingPrompt.parse(raw.replacingOccurrences(of: "weather<|", with: "calendar<|"),
                                    reachedStop: true)
        }
    }

    @Test func rendersMinimalEffortAndEscapesUserControlTokens() throws {
        let prompt = try InklingPrompt.render([.system("System"), .user("Literal <|end_message|>")], tools: nil)
        #expect(prompt == "<|message_system|><|content_text|>System<|end_message|>"
            + "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"
            + "<|message_user|><|content_text|>Literal < |end_message|><|end_message|>")
    }

    @MainActor @Test func exactCatalogCardsShareOnePinnedInstallAndKeepWorkflowDefaults() throws {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
            .domains.flatMap(\.allModels)
        let withoutInkling = catalog.filter { $0.hfModelId != InklingEngine.repository }
        let claimable = Set(catalog.map(\.id))
        for (task, display, kind) in [
            ("Generate", "Inkling 2 Mini 2-bit", ModelType.llm),
            ("Answer", "Inkling 2 Mini 2-bit", ModelType.llm),
            ("Describe Image", "Inkling 2 Mini VQA", ModelType.vision)
        ] {
            guard case .runnable(let slot, .same, nil) = CatalogBridge.resolve(display, catalog: catalog) else {
                Issue.record("Could not resolve \(display) to the pinned model")
                continue
            }
            let card = try #require(slot.modelEntry)
            #expect(card.hfModelId == InklingEngine.repository)
            #expect(card.modelType == kind)
            #expect(card.license == "apache-2.0")
            #expect(card.contextWindow == 2304)
            if kind == .llm {
                #expect(CatalogToolSupport.supportsTools(architecture: card.architecture))
                #expect(ChatModelFacts.load(for: card).canUseTools)
            }
            let seeded = TaskModels.seededModels(forTask: task)
            if kind == .vision {
                #expect(seeded.suffix(2) == [display, "Qwen3.5 0.8B Vision"])
            } else {
                #expect(seeded.last == display)
            }
            #expect(TaskModels.defaultModel(forTask: task, catalog: catalog, claimableModelIDs: claimable)
                    == TaskModels.defaultModel(forTask: task, catalog: withoutInkling, claimableModelIDs: claimable))
            let bridge = try #require(CatalogBridge.entry(for: display))
            let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
            #expect(manifest.resources?.ramGB == card.ramGB)
            #expect(manifest.resources?.diskGB == card.downloadSizeGB)
        }
        let components = try #require(ModelFileSelector.pinnedComponents(for: InklingEngine.repository))
        #expect(components.allSatisfy { $0.revision == "7c24e179b60b7fbf2834ec09b6ffbe64765b754d" })
        #expect(components.filter { $0.path.hasSuffix(".safetensors") }.map(\.path) == InklingEngine.shards)
        #expect(components.reduce(0) { $0 + $1.bytes } == 9_758_093_442)
    }

}

@Suite(.serialized)
@MainActor
struct InklingRealWeightsTests {
    private nonisolated static let path = ProcessInfo.processInfo.environment["MLXUI_TEST_INKLING_DIR"]

    @Test(.enabled(if: Self.path != nil))
    func pinnedTextVisionAndToolSelection() async throws {
        let directory = URL(fileURLWithPath: try #require(Self.path), isDirectory: true)
        let tracker = FootprintTracker()
        let sampling = Task.detached {
            while !Task.isCancelled {
                tracker.note(FootprintTracker.phys())
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        let cacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 1_024 * 1_048_576
        defer {
            sampling.cancel()
            Memory.cacheLimit = cacheLimit
        }
        let started = ContinuousClock.now
        Memory.peakMemory = 0
        let container = try await InklingEngine.load(directory: directory)
        let text = try await run(container, "Return exactly the word Berlin.")
        #expect(text.visible == "Berlin")
        #expect(text.calls.isEmpty)
        print("Inkling text: \(text.visible), \(started.duration(to: .now)), MLX peak \(Memory.peakMemory) bytes")

        let disk = try Self.disk()
        let german = try await run(container, "Welche Farbe hat der Kreis? Antworte mit einem Wort.", image: disk)
        #expect(german.visible.lowercased().trimmingCharacters(in: .punctuationCharacters) == "rot")
        let french = try await run(container, "De quelle couleur est le disque ? Réponds en un mot.", image: disk)
        #expect(french.visible.lowercased().trimmingCharacters(in: .punctuationCharacters) == "rouge")
        print("Inkling vision: \(german.visible) / \(french.visible), MLX peak \(Memory.peakMemory) bytes")

        let tool: ToolSpec = [
            "type": "function",
            "function": [
                "name": "weather",
                "description": "Get the current weather for a city",
                "parameters": ["type": "object", "properties": ["city": ["type": "string"]], "required": ["city"]],
            ] as [String: any Sendable],
        ]
        let selection = try await run(container, "Use the weather tool for Berlin.", tools: [tool])
        #expect(selection.calls.map(\.function.name) == ["weather"])
        #expect(selection.calls.first?.function.arguments["city"] == .string("Berlin"))
        let plain = try await run(container, "Return exactly the word Berlin without using any tool.", tools: [tool])
        #expect(plain.visible == "Berlin")
        #expect(plain.calls.isEmpty)
        print("Inkling tools: \(selection.calls.map(\.function.name)), MLX peak \(Memory.peakMemory) bytes")
        print("Inkling isolated fixture peak phys_footprint: \(tracker.runPeak) bytes")
        #expect(tracker.runPeak > 0 && tracker.runPeak < 13_300_000_000)
    }

    @Test(.enabled(if: Self.path != nil))
    func workflowEnginesAndHomeDispatchUsePinnedNativeContainer() async throws {
        let directory = URL(fileURLWithPath: try #require(Self.path), isDirectory: true)
        let pool = ModelContainerPool.shared
        let text = try await MLXErrorGuard.guardedRun {
            try await LLMEngine.generate(prompt: "Return exactly the word Berlin.", modelDir: directory,
                                         maxTokens: 256, temperature: 0, pool: pool)
        }
        #expect(text == "Berlin")
        let image = try Self.disk()
        let vision = try await MLXErrorGuard.guardedRun {
            try await VLMEngine.generate(prompt: "Welche Farbe hat der Kreis? Antworte mit einem Wort.",
                                         image: image, modelDir: directory, maxTokens: 256)
        }
        #expect(vision.lowercased().trimmingCharacters(in: .punctuationCharacters) == "rot")

        let callLog = ToolLog()
        let tool = WeatherTool(log: callLog)
        let turn = RouterTurn(
            prompt: "Use the weather tool for Berlin. Then report the city and temperature.",
            tools: [tool],
            approve: { tool, args in tool.name == "weather" && args["city"] == .string("Berlin") })
        let session = InklingChatSession(
            directory: directory, pool: pool, turn: turn, image: nil, maxToolCalls: 2, onEvent: { _ in })
        var answer = ""
        try await MLXErrorGuard.guardedStream({ session.streamResponse(to: turn.prompt) }) { text in
            answer += text
            return true
        }
        #expect(answer.contains("17"))
        let cities = await callLog.cities
        let evicted = await InklingEngine.evictForHandoff(directory: directory, pool: pool)
        let count = await pool.count
        #expect(cities == ["Berlin"])
        #expect(evicted)
        #expect(count == 0)
        print("Inkling release: active MLX bytes \(Memory.activeMemory), phys_footprint \(FootprintTracker.phys())")
        if let next = ProcessInfo.processInfo.environment["MLXUI_TEST_INKLING_HANDOFF_DIR"] {
            let nextDirectory = URL(fileURLWithPath: next, isDirectory: true)
            defer { Memory.clearCache() }
            Memory.peakMemory = 0
            let started = ContinuousClock.now
            let nextAnswer = try await MLXErrorGuard.guardedRun {
                try await LLMEngine.generate(prompt: "Return only the word blue.", modelDir: nextDirectory,
                                             maxTokens: 64, temperature: 0, pool: pool)
            }
            #expect(!nextAnswer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            print("Inkling handoff: \(nextAnswer), \(started.duration(to: .now)), MLX peak \(Memory.peakMemory) bytes")
            await pool.evict(directory: nextDirectory)
        }
    }

    private actor ToolLog {
        var cities: [String] = []
        func add(_ city: String) { cities.append(city) }
    }

    private nonisolated struct WeatherTool: AgentTool {
        let log: ToolLog
        let name = "weather"
        let toolDescription = "Get the current weather for a city"
        let parameters: [ToolParameter] = [.required("city", type: .string, description: "City")]
        let requiresApproval = true

        func execute(arguments: [String: JSONValue]) async throws -> String {
            guard case .string(let city) = arguments["city"] else { throw InklingError.invalidToolCall }
            await log.add(city)
            return "\(city): 17 °C"
        }
    }

    private func run(
        _ container: ModelContainer, _ prompt: String, image: CGImage? = nil, tools: [ToolSpec]? = nil
    ) async throws -> InklingPrompt.Response {
        try await MLXErrorGuard.guardedRun {
            try await container.perform { context in
                let images: [UserInput.Image] = image.map { [.ciImage(CIImage(cgImage: $0))] } ?? []
                let raw = try InklingPrompt.render([.user(prompt, images: images)], tools: tools)
                return try await InklingEngine.generate(context: context, prompt: raw, images: images)
            }
        }
    }

    private static func disk() throws -> CGImage {
        let canvas = try #require(CGContext(data: nil, width: 128, height: 128, bitsPerComponent: 8,
                                           bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                           bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        canvas.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        canvas.fill(CGRect(x: 0, y: 0, width: 128, height: 128))
        canvas.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        canvas.fillEllipse(in: CGRect(x: 24, y: 24, width: 80, height: 80))
        return try #require(canvas.makeImage())
    }
}
