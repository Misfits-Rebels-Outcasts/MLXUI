import Testing
import Foundation
import MLXLMCommon
@testable import MLXUIKit

/// IK-4: Inkling's tool declarations are budgeted by tokens so a default-tools chat fits its 2,048-token input.
struct InklingToolBudgetTests {
    private struct StubTool: AgentTool {
        let name: String
        var toolDescription: String { "stub \(name)" }
        var parameters: [ToolParameter] { [] }
        func execute(arguments: [String: JSONValue]) async throws -> String { "" }
    }

    private func request(budget: ChatToolSet.ToolTokenBudget?) -> ChatToolSet.Request {
        ChatToolSet.Request(
            router: .mlx(hasVision: true), modelToolsEnabled: false, gateAmbiguousTools: false, prompt: "hi",
            runtime: nil, assets: nil, inlineBudgetTokens: 1000, toolTokenBudget: budget)
    }

    private let stubs: [any AgentTool] = (1...6).map { StubTool(name: "tool_\($0)") }
    /// Every tool costs 100 tokens.
    private func budget(_ limit: Int) -> ChatToolSet.ToolTokenBudget {
        .init(limit: limit, declarationTokens: { $0.count * 100 })
    }

    @Test func nilBudgetKeepsTheSelectionUnchanged() {
        let plain = ChatToolSet.select(enabled: stubs, request(budget: nil))
        #expect(plain.droppedForBudget.isEmpty)
        let huge = ChatToolSet.select(enabled: stubs, request(budget: budget(1_000_000)))
        #expect(huge.tools.map(\.name) == plain.tools.map(\.name))
        #expect(huge.droppedForBudget.isEmpty)
    }

    @Test func dropsFromTheTailUntilItFitsAndKeepsOrder() {
        let plain = ChatToolSet.select(enabled: stubs, request(budget: nil)).tools.map(\.name)
        let fitted = ChatToolSet.select(enabled: stubs, request(budget: budget(250)))
        #expect(fitted.tools.map(\.name) == Array(plain.prefix(2)))
        #expect(fitted.droppedForBudget == plain.dropFirst(2).reversed())
    }

    @Test func nothingFitsMeansZeroTools() {
        let none = ChatToolSet.select(enabled: stubs, request(budget: budget(0)))
        #expect(none.tools.isEmpty)
        #expect(none.droppedForBudget.count == stubs.count)
    }

    @Test func limitSubtractsReserveConversationAndImage() {
        let count: InklingToolBudget.Counter = { _ in 100 }
        let messages: [Chat.Message] = [.user("hello")]
        #expect(InklingToolBudget.declarationLimit(messages: messages, hasImage: false, count: count)
                == InklingPrompt.maxInputTokens - InklingToolBudget.reserveTokens - 100)
        #expect(InklingToolBudget.declarationLimit(messages: messages, hasImage: true, count: count)
                == InklingPrompt.maxInputTokens - InklingToolBudget.reserveTokens - 100 - 256)
        #expect(InklingToolBudget.declarationLimit(messages: messages, hasImage: false, count: { _ in 5000 }) == 0)
        #expect(InklingToolBudget.imageTokens == 256)
    }

    @Test func declarationBlockIsWhatRenderEmits() throws {
        let specs = [StubTool(name: "a").toolSpec]
        let block = try InklingPrompt.declarationBlock(specs)
        #expect(try InklingPrompt.render([.user("x")], tools: specs).hasPrefix(block))
        #expect(try InklingPrompt.declarationBlock([]) == "")
    }
}

/// Opt-in: needs Inkling's tokenizer files (tokenizer.json, tokenizer_config.json, config.json) in a folder named by
/// `TEST_RUNNER_MLXUI_TEST_INKLING_TOKENIZER_DIR`. No weights are read.
private let inklingTokenizerDirectory: URL? = {
    guard let path = ProcessInfo.processInfo.environment["MLXUI_TEST_INKLING_TOKENIZER_DIR"], !path.isEmpty else { return nil }
    return URL(fileURLWithPath: path, isDirectory: true)
}()

@Suite(.serialized, .enabled(if: inklingTokenizerDirectory != nil))
struct InklingToolBudgetRealTokenizerTests {
    @Test func defaultToolsAreTrimmedToFitTheWindow() async throws {
        let directory = try #require(inklingTokenizerDirectory)
        let count = await InklingToolBudget.counter(directory: directory)
        let names = ModelRunner.defaultEnabledToolNames()
        let enabled = ModelRunner.defaultTools().filter { names.contains($0.name) }
        let messages: [Chat.Message] = [.user("Name three German cities in one line.")]
        let budget = InklingToolBudget.budget(messages: messages, hasImage: false, count: count)
        let request = { (budget: ChatToolSet.ToolTokenBudget?) in
            ChatToolSet.Request(
                router: .mlx(hasVision: true), modelToolsEnabled: false, gateAmbiguousTools: false,
                prompt: messages[0].content, runtime: nil, assets: nil, inlineBudgetTokens: 1000, toolTokenBudget: budget)
        }
        let full = ChatToolSet.select(enabled: enabled, request(nil))
        let trimmed = ChatToolSet.select(enabled: enabled, request(budget))

        let fullTokens = budget.declarationTokens(full.tools)
        let keptTokens = budget.declarationTokens(trimmed.tools)
        let conversation = count(try InklingPrompt.render(messages, tools: nil))
        let rendered = try InklingPrompt.render(messages, tools: trimmed.tools.map(\.toolSpec))
        let total = count(rendered)
        print("IK4-MEASURE enabled=\(enabled.count) offered=\(full.tools.count) offeredDeclTokens=\(fullTokens) "
              + "conversation=\(conversation) limit=\(budget.limit) kept=\(trimmed.tools.count) "
              + "keptDeclTokens=\(keptTokens) dropped=\(trimmed.droppedForBudget) totalRendered=\(total)")

        #expect(fullTokens > budget.limit, "the premise: the untrimmed default set overflows")
        #expect(keptTokens <= budget.limit)
        #expect(total <= InklingPrompt.maxInputTokens - InklingToolBudget.reserveTokens)
    }
}
