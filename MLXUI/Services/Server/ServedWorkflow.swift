import Foundation

// S4 — served workflows, as the `/mcp` address sees them. Nothing here logs what goes in or comes out (rule 13).

/// One workflow another app may call.
nonisolated struct ServedWorkflow: Sendable, Equatable, Identifiable {
    let id: String
    let title: String
    let summary: String
    let input: FlowCallable.Input
}

/// Where a run has got to: the row that is running, out of the workflow's rows.
nonisolated struct WorkflowStep: Sendable, Equatable {
    let number: Int
    let total: Int
    let name: String
    var sentence: String { "Step \(number) of \(total): \(name)" }
}

/// Injected into `ServeEnvironment`, so tests never touch the disk or a model.
nonisolated struct WorkflowTools: Sendable {
    var list: @Sendable () async -> [ServedWorkflow]
    var run: @Sendable (_ id: String, _ text: String?, _ progress: @escaping @Sendable (WorkflowStep) -> Void) async throws -> String

    static let none = WorkflowTools(list: { [] }, run: { _, _, _ in throw WorkflowRunError("No workflow is served.") })
}

/// `WorkflowTools`, set once the app is up (`LocalServer` exists before `AppState` does).
nonisolated final class WorkflowToolsBox: @unchecked Sendable {
    private let lock = NSLock()
    private var tools: WorkflowTools

    init(_ tools: WorkflowTools = .none) { self.tools = tools }

    var value: WorkflowTools {
        get { lock.withLock { tools } }
        set { lock.withLock { tools = newValue } }
    }
}

/// A plain sentence for the calling app.
nonisolated struct WorkflowRunError: Error, LocalizedError, Equatable {
    let sentence: String
    init(_ sentence: String) { self.sentence = sentence }
    var errorDescription: String? { sentence }
}

/// Tool names: letters, digits and `_`, from the workflow's title. Two workflows with the same name both get a suffix
/// from their id, so a name never quietly moves from one workflow to the other while both are served.
nonisolated enum WorkflowToolName {
    /// Clients prefix the server's name (`mcp__mlxui__…`) and cap the whole at 64.
    static let maxLength = 40

    static func slug(_ title: String) -> String {
        let folded = title.folding(options: [.diacriticInsensitive, .caseInsensitive, .widthInsensitive], locale: Locale(identifier: "en_US_POSIX"))
        let words = folded.lowercased().split { !($0.isASCII && ($0.isLetter || $0.isNumber)) }
        let slug = String(words.joined(separator: "_").prefix(maxLength))
        return slug.isEmpty ? "workflow" : slug
    }

    /// Workflow id → tool name.
    static func names(for workflows: [ServedWorkflow]) -> [String: String] {
        var names: [String: String] = [:]
        for (slug, group) in Dictionary(grouping: workflows, by: { slug($0.title) }) {
            for flow in group { names[flow.id] = group.count == 1 ? slug : "\(slug)_\(suffix(flow.id))" }
        }
        return names
    }

    /// FNV-1a over the id: `Hasher` is seeded per launch, and a name has to survive one.
    private static func suffix(_ id: String) -> String {
        let hash = id.utf8.reduce(UInt32(2_166_136_261)) { ($0 ^ UInt32($1)) &* 16_777_619 }
        return String(format: "%08x", hash)
    }
}
