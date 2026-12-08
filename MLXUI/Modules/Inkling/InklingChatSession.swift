import Foundation
import MLXLMCommon

/// Use the existing Home dispatch and approval gates with Inkling's native message framing.
nonisolated struct InklingChatSession: ChatStreamingSession {
    let directory: URL
    let pool: ModelContainerPool
    let turn: RouterTurn
    let image: URL?
    let maxToolCalls: Int
    var generation: ChatGenerationSettings = .none
    let onEvent: @Sendable (AgentToolEvent) -> Void

    func streamResponse(to prompt: String) -> AsyncThrowingStream<String, Error> {
        let (stream, continuation) = AsyncThrowingStream<String, Error>.makeStream()
        let task = Task {
            do {
                let registry = ToolRegistry(turn.tools)
                let budget = ToolBudget(limit: maxToolCalls)
                let images = image.map { [UserInput.Image.url($0)] } ?? []
                var messages = turn.history.foldedMessages.map(MLXChatRouter.chatMessage)
                if let instructions = turn.instructions { messages.insert(.system(instructions), at: 0) }
                messages.append(.user(prompt, images: images))
                var framed = try InklingPrompt.render(messages, tools: registry.toolSpecs)
                var dispatched = 0
                let sampling = InklingGeneration.parameters(from: generation)
                while true {
                    try Task.checkCancellation()
                    let response = try await InklingEngine.run(
                        raw: framed, image: image, directory: directory, pool: pool, holder: .chat,
                        maxTokens: sampling.maxTokens, temperature: sampling.temperature)
                    if !response.visible.isEmpty { continuation.yield(response.visible) }
                    if response.calls.isEmpty { break }
                    framed += response.history
                    for call in response.calls {
                        try Task.checkCancellation()
                        guard dispatched < maxToolCalls else {
                            onEvent(.budgetExceeded(name: call.function.name))
                            throw InklingError.toolLimit
                        }
                        dispatched += 1
                        if let tool = registry.tool(named: call.function.name), runsModel(tool) {
                            await InklingEngine.evictForHandoff(directory: directory, pool: pool)
                        }
                        let result = await dispatch(call, registry: registry, budget: budget)
                        framed += InklingPrompt.message(
                            "tool", content: InklingPrompt.safeText(result.modelResult),
                            recipient: call.function.name)
                    }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    private func runsModel(_ tool: any AgentTool) -> Bool {
        if let modelTool = tool as? ModelTool { return modelTool.spec.task != nil }
        return tool is SummarizeTool || tool is EmbedTextTool || tool is SemanticSearchTool
            || tool is TranscribeAudioTool || tool is OCRImageTool
    }

    private func dispatch(
        _ call: ToolCall, registry: ToolRegistry, budget: ToolBudget
    ) async -> ToolDispatchResult {
        let context = turn.toolContext ?? RouterToolContext()
        return await context.run {
            await AgentSession.dispatch(
                call, registry: registry, budget: budget,
                approve: { call, tool in await turn.approve(tool, call.function.arguments) },
                onEvent: onEvent)
        }
    }
}
