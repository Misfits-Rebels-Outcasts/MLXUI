import Foundation
import os

/// The optional implementation supplied by the Pro product at process startup.
package nonisolated struct DirectCapabilities: Sendable {
    package let tools: @MainActor @Sendable () -> [any AgentTool]
    package let disabledByDefault: Set<String>
    package let runTransform: @Sendable (TransformDef, Row, [Asset], FlowWorkspace, String, URL) throws -> Asset
    package let runImprovise: @Sendable (String?, FlowWorkspace, String) throws -> String
    package let undoImprovise: @Sendable (URL) throws -> Void

    package init(
        tools: @escaping @MainActor @Sendable () -> [any AgentTool],
        disabledByDefault: Set<String>,
        runTransform: @escaping @Sendable (TransformDef, Row, [Asset], FlowWorkspace, String, URL) throws -> Asset,
        runImprovise: @escaping @Sendable (String?, FlowWorkspace, String) throws -> String,
        undoImprovise: @escaping @Sendable (URL) throws -> Void
    ) {
        self.tools = tools
        self.disabledByDefault = disabledByDefault
        self.runTransform = runTransform
        self.runImprovise = runImprovise
        self.undoImprovise = undoImprovise
    }

    private static let installed = OSAllocatedUnfairLock<DirectCapabilities?>(initialState: nil)

    static var current: DirectCapabilities? {
        installed.withLock { $0 }
    }

    package static func install(_ capabilities: DirectCapabilities) {
        installed.withLock { value in
            if value == nil { value = capabilities }
        }
    }
}
