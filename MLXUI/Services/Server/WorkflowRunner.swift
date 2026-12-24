import Foundation

/// A flow as found on disk or in the app bundle, ready to be copied for a run.
nonisolated struct WorkflowSource: Sendable {
    let id: String
    let title: String
    let summary: String
    let text: String
    /// The person's own folder, copied for the run; nil for a flow the app ships.
    let folder: URL?
    let fileName: String
}

/// S4 — runs a served workflow on a caller's text. The person's `.cat` and its folder are never written to: the run
/// happens in a copy that is deleted afterwards, with a results cache of its own that goes with it.
nonisolated enum WorkflowRunner {
    /// Every run's copy lives here; anything left by a crash is removed by `sweep`.
    static var defaultRoot: URL {
        ModelStore.shared.baseDirectory.appendingPathComponent("ServedRuns", isDirectory: true)
    }

    static func sweep(root: URL = defaultRoot) { try? FileManager.default.removeItem(at: root) }

    static func run(_ source: WorkflowSource, input: FlowCallable.Input, text: String?, root: URL = defaultRoot,
                    makeContext: @MainActor (FlowDocument, FlowScope, URL) -> FlowRunner.RunContext,
                    progress: @escaping @Sendable (WorkflowStep) -> Void) async throws -> String {
        let doc = try CatParser.parse(source.text)
        let home = root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: home) }
        let workspace = FlowWorkspace(root: home.appendingPathComponent("flows", isDirectory: true))
        let folder = workspace.directory(for: source.id)
        try copy(source, to: folder)
        if case .file(_, let path) = input {
            guard let text, !text.isEmpty else { throw WorkflowRunError("This workflow needs some text to work on.") }
            let file = try workspace.resolve(path, flowID: source.id)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: file)
        }

        let scope = FlowScope(identity: source.id, workspace: workspace, locationID: source.id, flowText: source.text,
                              selfFile: folder.appendingPathComponent(source.fileName))
        let context = await makeContext(doc, scope, home)
        let rows = FlowCallable.allRows(doc.rows)
        let saves = FlowCallable.saveTextRows(in: doc)
        // A results file copied along from the person's folder must not be mistaken for this run's.
        for row in saves {
            if let old = FlowSavedFile.resolved(row: row, flowID: source.id, workspace: workspace) {
                try? FileManager.default.removeItem(at: old)
            }
        }

        var lastText: String?
        for await event in FlowRunner().run(doc, context: context) {
            switch event {
            case .started(let id):
                if let index = rows.firstIndex(where: { $0.id == id }) {
                    progress(WorkflowStep(number: index + 1, total: rows.count, name: rows[index].task ?? "Repeat"))
                }
            case .finished(_, let asset):
                let texts = asset.items.filter { $0.kind == .text }.compactMap(\.value)
                if !texts.isEmpty { lastText = texts.joined(separator: "\n\n") }
            case .failed(_, let error):
                try Task.checkCancellation()
                throw WorkflowRunError("The workflow stopped. \(FlowErrorDisplay.sentence(for: error))")
            case .parked(_, let prompt, _, _, _):
                // Either a question for a person (refused up front) or one about pushing out a served model.
                throw WorkflowRunError("The workflow stopped to ask a question on the Mac it runs on: \(prompt)")
            default: break
            }
        }
        try Task.checkCancellation()
        return try result(saves: saves, lastText: lastText, flowID: source.id, workspace: workspace)
    }

    /// What the run saved. With several `Save Text` rows the file name says which path the flow took
    /// ("reply-today.txt" or "reply-later.txt"), so it is part of the answer.
    private static func result(saves: [Row], lastText: String?, flowID: String, workspace: FlowWorkspace) throws -> String {
        var written: [(name: String, text: String)] = []
        for row in saves {
            guard let url = FlowSavedFile.resolved(row: row, flowID: flowID, workspace: workspace),
                  !written.contains(where: { $0.name == url.lastPathComponent }),
                  let text = try? String(contentsOf: url, encoding: .utf8) else { continue }
            written.append((url.lastPathComponent, text))
        }
        if saves.count == 1, let only = written.first { return only.text }
        if !written.isEmpty { return written.map { "\($0.name):\n\($0.text)" }.joined(separator: "\n\n") }
        if saves.isEmpty, let lastText { return lastText }
        throw WorkflowRunError("The workflow finished without writing any text.")
    }

    private static func copy(_ source: WorkflowSource, to folder: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        guard let from = source.folder else { return }
        // Hidden items (`.blobs`, run state) belong to the person's own runs. On APFS each copy is a free clone.
        for item in try fm.contentsOfDirectory(at: from, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            try fm.copyItem(at: item, to: folder.appendingPathComponent(item.lastPathComponent))
        }
    }
}
