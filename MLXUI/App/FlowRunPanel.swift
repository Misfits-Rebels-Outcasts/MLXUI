import SwiftUI

public struct FlowRunPanel: View {
    private let runtime: MLXUIRuntime
    private let url: URL
    private let approvals: FlowApprovals
    @State private var running = false
    @State private var receipt: FlowReceipt?
    @State private var error: String?

    public init(runtime: MLXUIRuntime, url: URL, approvals: @escaping FlowApprovals) {
        self.runtime = runtime
        self.url = url
        self.approvals = approvals
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(url.deletingPathExtension().lastPathComponent).font(.headline)
            HStack {
                Button("Run Workflow") { running = true }
                    .disabled(running)
                if running {
                    ProgressView().controlSize(.small)
                    Button("Stop") { running = false }
                }
            }
            if let receipt {
                if receipt.completedRows == 1 {
                    Text("1 row completed.")
                } else {
                    Text("\(receipt.completedRows) rows completed.")
                }
                ForEach(Array(receipt.textOutputs.enumerated()), id: \.offset) { _, text in
                    Text(text).textSelection(.enabled)
                }
            }
            if let error { Text(error).foregroundStyle(.red) }
        }
        .task(id: running) {
            guard running else { return }
            error = nil
            receipt = nil
            do {
                receipt = try await runtime.runFlow(at: url, approvals: approvals)
            } catch is CancellationError {
                // The host or user stopped the run.
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
            if !Task.isCancelled { running = false }
        }
    }
}
