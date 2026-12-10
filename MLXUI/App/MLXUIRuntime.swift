import Foundation

@MainActor
public final class MLXUIRuntime {
    private static let processAppState = AppState()
    let appState: AppState

    public init() {
        _ = Self.processSetup
        appState = Self.processAppState
    }

    /// Register actions on this runtime's chat. Existing built-in names are reserved.
    public func register(tools: [HostTool]) throws {
        let runner = appState.chat.runner
        let names = tools.map(\.name)
        let reserved = Set(ModelRunner.defaultTools().map(\.name))
            .union(ModelToolSpec.modelTools.map(\.name))
        guard Set(names).count == names.count,
              names.allSatisfy({ name in
                  !reserved.contains(name) && name.range(of: "^[A-Za-z_][A-Za-z0-9_]{0,63}$",
                                                         options: .regularExpression) != nil
              }) else { throw HostRuntimeError.invalidToolName }
        runner.hostTools = tools.map(HostToolAdapter.init)
    }

    public func chat(instructions: String = "") -> ChatPanel {
        ChatPanel(runtime: self, instructions: instructions)
    }

    func loadCatalogIfNeeded() {
        if appState.browserData == nil, appState.loadError == nil {
            appState.loadBrowserData()
        }
    }

    private static let processSetup: Void = {
        if !TestEnvironment.isRunningTests {
            AppleFoundationAvailability.useRealSystem = true
        }
        // MLX-ERR-1: an MLX error with no handler installed is a `fatalError` inside mlx-swift,
        // and `MLXArray`'s own init installs that trampoline — so without this, every unguarded
        // MLX path in the app can kill the process with no explanation (journal 2026-466).
        // Installed under tests too, deliberately: the fallback is what a test asserts on.
        MLXErrorGuard.installFallback()
    }()
}

/// An action supplied by the embedding app. Arguments are a JSON object.
public nonisolated struct HostTool: Sendable {
    public let name: String
    public let description: String
    public let requiresApproval: Bool
    let parameters: [String: String]
    let action: @Sendable (Data) async throws -> String

    /// Each named parameter is a required string with the supplied description.
    public init(
        name: String, description: String, parameters: [String: String] = [:],
        requiresApproval: Bool = true,
        action: @escaping @Sendable (Data) async throws -> String
    ) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.requiresApproval = requiresApproval
        self.action = action
    }
}
