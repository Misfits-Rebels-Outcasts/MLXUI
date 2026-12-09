import SwiftUI

/// An embeddable chat with the same model picker, transcript and tool approvals as MLXUI.
public struct ChatPanel: View {
    private let runtime: MLXUIRuntime
    private let instructions: String

    public init(runtime: MLXUIRuntime, instructions: String = "") {
        self.runtime = runtime
        self.instructions = instructions
    }

    public var body: some View {
        Group {
            if let error = runtime.appState.loadError {
                ErrorView(message: error, retry: { runtime.appState.loadBrowserData() })
            } else if runtime.appState.browserData == nil {
                ProgressView("Loading catalog…")
            } else {
                ChatPageView(hostInstructions: instructions)
            }
        }
        .environment(runtime.appState)
        .task { runtime.loadCatalogIfNeeded() }
    }
}
