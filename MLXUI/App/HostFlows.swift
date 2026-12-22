import Foundation

public nonisolated struct FlowApprovalRequest: Sendable {
    public let rowPath: String
    public let prompt: String
    public let policy: String
    public let defaultText: String?
}

public nonisolated enum FlowApprovalAnswer: Sendable {
    case tag(String)
    case text(String)
    case cancel
}

public typealias FlowApprovals = @MainActor (FlowApprovalRequest) async -> FlowApprovalAnswer

public nonisolated struct FlowReceipt: Sendable {
    public let title: String
    public let completedRows: Int
    public let textOutputs: [String]
}

extension MLXUIRuntime {
    /// The selected file's directory supplies the flow's relative inputs and sibling flows.
    public func runFlow(at url: URL, approvals: FlowApprovals) async throws -> FlowReceipt {
        if let refusal = RunAdmission.canLoadModel(surface: .flowRow) { throw refusal }
        loadCatalogIfNeeded()
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        let text = try String(contentsOf: url, encoding: .utf8)
        let parsed = try CatParser.parseForValidation(text)
        let folder = url.deletingLastPathComponent()
        let title = url.deletingPathExtension().lastPathComponent
        let scope = FlowScope(identity: title, workspace: FlowWorkspace(root: folder.deletingLastPathComponent()),
                              locationID: folder.lastPathComponent, flowText: text, selfFile: url)
        let issues = FlowValidator.checkFlow(parsed, registry: CuratedManifest.installedFlowRegistry(), rootFile: url)
        guard issues.isEmpty else {
            throw HostRuntimeError.invalidFlow(issues.map(\.description).joined(separator: "\n"))
        }
        let doc = try CatParser.parse(text)
        if case .notRunnable(let reason) = FlowRunner.canRun(doc, scope: scope) {
            throw HostRuntimeError.invalidFlow(reason)
        }

        let blobDirectory = ModelStore.shared.baseDirectory.appendingPathComponent("EmbeddedRuns", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: blobDirectory) }
        let executor = AppFlowExecutorFactory.make(scope: scope, appState: appState, transforms: doc.transforms,
                                                   blobDirectory: blobDirectory, servedLoadGate: false)
        let caching = CachingExecutor(inner: executor, store: FlowCacheStore.shared, cacheTier: "real",
                                      catalog: executor.catalog, runSeed: scope.runSeed,
                                      workspace: scope.workspace, flowID: scope.locationID)
        let context = FlowRunner.RunContext(scope: scope, blobDirectory: blobDirectory, executor: caching)
        var answers: [String: FlowInterpreter.HumanAnswer] = [:]

        while true {
            var completed = 0
            var output: [String] = []
            var pending: FlowApprovalRequest?
            for await event in FlowRunner().run(doc, context: context, answers: answers) {
                switch event {
                case .finished(_, let asset):
                    completed += 1
                    output.append(contentsOf: asset.items.filter { $0.kind == .text }.compactMap(\.value))
                case .failed(_, let error): throw error
                case .parked(_, let prompt, let policy, let path, let defaultText):
                    pending = FlowApprovalRequest(rowPath: path, prompt: prompt, policy: policy, defaultText: defaultText)
                default: break
                }
            }
            try Task.checkCancellation()
            guard let pending else {
                return FlowReceipt(title: title, completedRows: completed, textOutputs: output)
            }
            guard answers[pending.rowPath] == nil else {
                throw HostRuntimeError.invalidFlow("The answer did not resolve row \(pending.rowPath).")
            }
            switch await approvals(pending) {
            case .tag(let tag): answers[pending.rowPath] = .init(tag: tag, text: nil)
            case .text(let text): answers[pending.rowPath] = .init(tag: nil, text: text)
            case .cancel: throw CancellationError()
            }
            try Task.checkCancellation()
        }
    }
}
