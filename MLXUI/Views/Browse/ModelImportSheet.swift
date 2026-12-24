import SwiftUI

/// IM-2 — one "Import model folder" run: check, ask, copy, register.
@Observable
final class ModelImportSession: Identifiable {
    enum Phase {
        case checking
        case ready(ModelImportPlan)
        case importing(Double)
        case finished(ImportedModel)
        case failed(String)
    }

    let folder: URL
    private(set) var phase: Phase = .checking
    @ObservationIgnored private let importer: ModelImporter
    @ObservationIgnored private let register: (ImportedModel) -> Void
    @ObservationIgnored private var task: Task<Void, Never>?

    init(folder: URL, importer: ModelImporter = ModelImporter(), register: @escaping (ImportedModel) -> Void) {
        self.folder = folder
        self.importer = importer
        self.register = register
    }

    var isImporting: Bool {
        if case .importing = phase { true } else { false }
    }

    func check() async {
        guard case .checking = phase else { return }
        let plan = await withAccess { await importer.plan(folder: folder) }
        phase = .ready(plan)
    }

    func start() {
        guard case .ready(let plan) = phase, plan.canImport else { return }
        phase = .importing(0)
        task = Task {
            do {
                let model = try await withAccess {
                    try await importer.run(plan) { fraction in
                        Task { @MainActor [weak self] in self?.show(fraction) }
                    }
                }
                register(model)
                phase = .finished(model)
            } catch is CancellationError {
                phase = .failed("The import was stopped. Nothing was added.")
            } catch {
                phase = .failed(error.localizedDescription)
            }
        }
    }

    func cancel() { task?.cancel() }

    /// Updates can arrive late or out of order.
    private func show(_ fraction: Double) {
        if case .importing(let shown) = phase, fraction > shown { phase = .importing(fraction) }
    }

    /// The sandboxed edition can only read the chosen folder between these two calls.
    private func withAccess<T>(_ body: () async throws -> T) async rethrows -> T {
        let granted = folder.startAccessingSecurityScopedResource()
        defer { if granted { folder.stopAccessingSecurityScopedResource() } }
        return try await body()
    }
}

struct ModelImportSheet: View {
    let session: ModelImportSession
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Import Model Folder")
                .font(.headline)
            content
            HStack {
                Spacer()
                buttons
            }
        }
        .padding(20)
        .frame(width: 480)
        .interactiveDismissDisabled(session.isImporting)
        .task { await session.check() }
    }

    @ViewBuilder private var content: some View {
        switch session.phase {
        case .checking:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Checking \(session.folder.lastPathComponent)…")
            }
        case .ready(let plan):
            Text(plan.name)
                .font(.title3)
                .fontWeight(.semibold)
                .textSelection(.enabled)
            checks(plan.report.checks.filter { $0.outcome != .notChecked })
            if plan.report.canImport {
                note(plan)
            } else {
                Text("This folder can't be imported. Nothing was changed.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        case .importing(let fraction):
            ProgressView(value: fraction) { Text("Copying the model…") }
        case .finished(let model):
            Label("\(model.displayName) was imported. Choose it in Chat, or open it from the sidebar, under Installed.", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
        }
    }

    private func checks(_ checks: [ModelFolderCheck]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(checks, id: \.kind) { check in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Image(systemName: check.outcome == .passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                        .foregroundStyle(check.outcome == .passed ? .green : .red)
                        .accessibilityLabel(check.outcome == .passed ? "Passed" : "Problem")
                    Text(check.message)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .font(.callout)
    }

    @ViewBuilder private func note(_ plan: ModelImportPlan) -> some View {
        if let problem = plan.diskProblem {
            Label(problem, systemImage: "exclamationmark.triangle.fill")
                .font(.callout)
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text(plan.sharesDisk
                ? "MLXUI makes its own copy (\(ModelImporter.size(plan.totalBytes))). It's on the same disk, so it takes almost no extra space. Your folder isn't changed."
                : "MLXUI makes its own copy, which takes \(ModelImporter.size(plan.totalBytes)) of disk space. Your folder isn't changed.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder private var buttons: some View {
        switch session.phase {
        case .checking:
            Button("Cancel", role: .cancel) { dismiss() }
                .keyboardShortcut(.cancelAction)
        case .ready(let plan):
            if plan.canImport {
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Import") { session.start() }
                    .keyboardShortcut(.defaultAction)
            } else {
                Button("Close") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        case .importing:
            Button("Stop") { session.cancel() }
                .keyboardShortcut(.cancelAction)
        case .finished, .failed:
            Button("Done") { dismiss() }
                .keyboardShortcut(.defaultAction)
        }
    }
}
