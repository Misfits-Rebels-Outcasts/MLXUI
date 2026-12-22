import Foundation
import MLXLMCommon

nonisolated struct HostToolAdapter: AgentTool {
    let tool: HostTool

    var name: String { tool.name }
    var toolDescription: String { tool.description }
    var requiresApproval: Bool { tool.requiresApproval }
    var parameters: [ToolParameter] {
        tool.parameters.sorted { $0.key < $1.key }.map {
            .required($0.key, type: .string, description: $0.value)
        }
    }

    func execute(arguments: [String: JSONValue]) async throws -> String {
        try await tool.action(JSONEncoder().encode(arguments))
    }
}
