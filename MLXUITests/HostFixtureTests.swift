import Foundation
import Testing
@testable import MLXUIKit

struct HostFixtureTests {
    private struct ToolFixture: Decodable {
        let name: String
        let description: String
        let parameters: [String: String]
        let requiresApproval: Bool

        var tool: HostTool {
            HostTool(name: name, description: description, parameters: parameters,
                     requiresApproval: requiresApproval) { _ in "Fixture tool result" }
        }
    }

    @MainActor
    @Test func hostFixturesRegisterAndRunThroughPublicRuntime() async throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Hosts", isDirectory: true)
        let manager = FileManager.default
        let entries = try manager.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey],
                                                      options: .skipsHiddenFiles)
        let hosts = try entries.filter { try $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true }
        try #require(hosts.contains { $0.lastPathComponent == "HostSample" })

        let runtime = MLXUIRuntime()
        let runner = runtime.appState.chat.runner
        let previousTools = runner.hostTools
        defer { runner.hostTools = previousTools }

        for host in hosts.sorted(by: { $0.path < $1.path }) {
            let toolData = try Data(contentsOf: host.appendingPathComponent("tools.json"))
            let tools = try JSONDecoder().decode([ToolFixture].self, from: toolData)
            try runtime.register(tools: tools.map(\.tool))

            let enumerator = try #require(manager.enumerator(at: host, includingPropertiesForKeys: [.isRegularFileKey],
                                                             options: .skipsHiddenFiles))
            let flows = try enumerator.allObjects.compactMap { item -> URL? in
                guard let file = item as? URL, file.pathExtension == "cat",
                      try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { return nil }
                return file
            }
            try #require(!flows.isEmpty, "\(host.lastPathComponent) needs at least one .cat fixture.")

            for flow in flows.sorted(by: { $0.path < $1.path }) {
                let receipt = try await runtime.runFlow(at: flow) { _ in .text("Approved in fixture tests.") }
                #expect(receipt.completedRows > 0, "\(host.lastPathComponent)/\(flow.lastPathComponent) completed no rows.")
            }
        }
    }
}
