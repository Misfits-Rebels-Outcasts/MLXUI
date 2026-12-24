import SwiftUI

/// S4 — the Serve switch on a workflow: off until the person turns it on, greyed with the reason when the workflow can't
/// be served. Hosts show it only while `LocalServerController.surfacesVisible`.
struct ServeWorkflowToggle: View {
    /// A menu shows a check mark and the reason as a line of its own; a header shows a switch.
    enum Style { case header, menu }

    @Environment(AppState.self) private var appState
    let flowID: String
    var style: Style = .header
    /// Changes when the workflow was saved, so its verdict is asked again.
    var revision: AnyHashable = 0

    @State private var verdict: FlowCallable.Verdict?
    @State private var showsReason = false

    private var controller: LocalServerController { appState.localServer }
    private var isOn: Binding<Bool> {
        Binding(get: { controller.isServingWorkflow(flowID) },
                set: { on in Task { await controller.setWorkflowServed(flowID, on) } })
    }
    /// A workflow that is on can always be turned off.
    private var isDisabled: Bool { verdict?.input == nil && !controller.isServingWorkflow(flowID) }

    var body: some View {
        content
            .task(id: Inputs(app: WorkflowInputs(appState), revision: revision)) {
                verdict = controller.workflowVerdict(for: flowID)
            }
    }

    private struct Inputs: Equatable { let app: WorkflowInputs; let revision: AnyHashable }

    @ViewBuilder private var content: some View {
        switch style {
        case .menu:
            Toggle("Serve to Other Apps", isOn: isOn).disabled(isDisabled)
            if let reasons = verdict?.reasons, !reasons.isEmpty { Text(reasons.joined(separator: " ")) }
        case .header:
            HStack(spacing: 4) {
                Toggle("Serve", isOn: isOn)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .disabled(isDisabled)
                    .help("Let AI apps on this Mac run this workflow")
                if let reasons = verdict?.reasons, !reasons.isEmpty {
                    Button { showsReason = true } label: { Image(systemName: "info.circle") }
                        .buttonStyle(.borderless)
                        .help(reasons.joined(separator: " "))
                        .accessibilityLabel("Why this workflow can't be served")
                        .popover(isPresented: $showsReason) {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("This workflow can't be served").font(.headline)
                                ForEach(reasons, id: \.self) { Text($0).fixedSize(horizontal: false, vertical: true) }
                            }
                            .frame(width: 280, alignment: .leading)
                            .padding(14)
                        }
                }
            }
        }
    }
}
