import AppKit
import ImageIO
import MLXUIKit
import SwiftUI

@main
struct HostSampleApp: App {
    @State private var runtime = MLXUIRuntime()

    var body: some Scene {
        WindowGroup {
            HostSampleView(runtime: runtime)
                .frame(minWidth: 900, minHeight: 620)
        }
        .defaultSize(width: 1200, height: 800)
    }
}

private struct HostSampleView: View {
    let runtime: MLXUIRuntime
    @State private var toolError: String?

    var body: some View {
        TabView {
            MLXUIRootView(runtime: runtime).tabItem { Text("MLXUI") }
            Group {
                if let toolError { Text(toolError) }
                else {
                    runtime.chat(instructions: "Use sample_status for host status or sample_receipt for a demonstration receipt.")
                }
            }
            .tabItem { Text("Ask") }
            Group {
                if let url = Bundle.main.url(forResource: "Approval", withExtension: "cat") {
                    FlowRunPanel(runtime: runtime, url: url, approvals: approval)
                } else {
                    Text("The sample workflow is missing.")
                }
            }
            .padding()
            .tabItem { Text("Workflow") }
            SampleOCRView(runtime: runtime)
                .tabItem { Text("OCR") }
        }
        .onAppear {
            do {
                try runtime.register(tools: [
                    HostTool(name: "sample_status", description: "Read the sample host's local status.",
                             requiresApproval: false) { _ in "The sample host is ready." },
                    HostTool(name: "sample_receipt", description: "Create a demonstration receipt after approval.",
                             parameters: ["label": "The label to print on the receipt"]) { arguments in
                        let fields = try JSONDecoder().decode([String: String].self, from: arguments)
                        return "Sample receipt: \(fields["label"] ?? "untitled")"
                    },
                ])
            } catch {
                toolError = error.localizedDescription
            }
        }
    }

    private func approval(_ request: FlowApprovalRequest) async -> FlowApprovalAnswer {
        guard !Task.isCancelled else { return .cancel }
        let alert = NSAlert()
        alert.messageText = request.prompt
        alert.addButton(withTitle: "Approve")
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn ? .text("Approved in HostSample.") : .cancel
    }
}

private struct SampleOCRView: View {
    let runtime: MLXUIRuntime
    @State private var running = false
    @State private var output: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button("Read Sample Image") { running = true }
                .disabled(running)
            runtime.installCards
            if let output {
                ScrollView { Text(output).textSelection(.enabled) }
            }
        }
        .padding()
        .task(id: running) {
            guard running else { return }
            defer { if !Task.isCancelled { running = false } }
            do {
                let choices = runtime.models().filter { $0.capability == "ocr" }
                guard let model = choices.first(where: \.isInstalled)
                    ?? choices.first(where: { $0.name.localizedCaseInsensitiveContains("GLM-OCR") })
                else {
                    output = "No OCR model is available."
                    return
                }
                guard let url = Bundle.main.url(forResource: "OCRSample", withExtension: "png"),
                      let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                      let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
                else {
                    output = "The sample image is missing."
                    return
                }
                output = nil
                guard try await runtime.requestInstallation(of: model.id) else { return }
                if case .text(let text) = try await runtime.run(model.id, input: .image(image)) {
                    output = text
                }
            } catch is CancellationError {
            } catch {
                output = error.localizedDescription
            }
        }
    }
}
