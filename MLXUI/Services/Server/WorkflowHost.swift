import Foundation

/// S4 — finds the workflows a person can serve, says which of them can be, and runs one. The bridge between the Local
/// Server (which knows ids) and the app (which knows the catalog, the flows and how to build an executor).
@MainActor
protocol WorkflowHosting: AnyObject {
    func verdict(for id: String) -> FlowCallable.Verdict
    func workflow(for id: String) -> ServedWorkflow?
    func run(_ id: String, text: String?, progress: @escaping @Sendable (WorkflowStep) -> Void) async throws -> String
}

@MainActor
final class AppWorkflowHost: WorkflowHosting {
    private weak var appState: AppState?

    init(appState: AppState) { self.appState = appState }

    /// A flow the app ships, or one of the person's own; nil once it is gone.
    func source(for id: String) -> WorkflowSource? {
        guard let appState else { return nil }
        if let flow = appState.galleryEntries.first(where: { $0.flowID == id }) {
            guard let text = try? GalleryLoader.rawCatText(flowID: id) else { return nil }
            return WorkflowSource(id: id, title: flow.title, summary: flow.description, text: text, folder: nil,
                                  fileName: flow.filename)
        }
        guard let entry = appState.userFlowEntries.first(where: { $0.flowID == id }),
              let text = try? String(contentsOf: entry.url, encoding: .utf8) else { return nil }
        return WorkflowSource(id: id, title: entry.title, summary: "", text: text,
                              folder: entry.url.deletingLastPathComponent(), fileName: entry.url.lastPathComponent)
    }

    func verdict(for id: String) -> FlowCallable.Verdict {
        guard let source = source(for: id) else { return .refused(["This workflow isn't there anymore."]) }
        return verdict(for: source)
    }

    private func verdict(for source: WorkflowSource) -> FlowCallable.Verdict {
        guard let appState, let catalog = appState.browserData?.domains.flatMap({ $0.allModels }) else {
            return .refused(["The model list hasn't loaded yet."])
        }
        guard let parsed = try? CatParser.parseForValidation(source.text), let doc = try? CatParser.parse(source.text) else {
            return .refused(["The workflow has a problem to fix first."])
        }
        let issues = FlowValidator.checkFlow(parsed, registry: CuratedManifest.installedFlowRegistry(),
                                             rootFile: source.folder?.appendingPathComponent(source.fileName))
        var refusal: String?
        if case .notRunnable(let reason) = FlowRunner.canRun(doc) { refusal = reason }
        let preflight = FlowPreflight.run(doc, catalog: catalog, installedModelIDs: appState.flowReadyModelIDs,
                                          totalRAMGB: appState.systemInfo.totalRAMGB,
                                          claimableModelIDs: appState.claimableModelIDs)
        refusal = refusal ?? FlowPreflight.blockedReason(preflight, totalRAMGB: appState.systemInfo.totalRAMGB)
        return FlowCallable.verdict(for: doc, issues: issues.map(\.message), refusal: refusal,
                                    missingModels: preflight.downloadSet.map(\.displayName))
    }

    func workflow(for id: String) -> ServedWorkflow? {
        guard let source = source(for: id), let input = verdict(for: source).input else { return nil }
        return ServedWorkflow(id: id, title: source.title, summary: Self.summary(source), input: input)
    }

    /// What a client's model reads to decide whether to call it: the description, then the steps. Settings and prompts
    /// stay out of it.
    static func summary(_ source: WorkflowSource) -> String {
        let steps = ((try? CatParser.parse(source.text))?.rows ?? []).compactMap(\.task)
        let lead = source.summary.isEmpty ? "Runs the workflow \"\(source.title)\"." : source.summary
        return lead + " Runs on this Mac and returns text. Steps: \(steps.joined(separator: ", "))."
    }

    func run(_ id: String, text: String?, progress: @escaping @Sendable (WorkflowStep) -> Void) async throws -> String {
        guard let appState, let source = source(for: id) else { throw WorkflowRunError("This workflow isn't there anymore.") }
        let input: FlowCallable.Input
        switch verdict(for: source) {
        case .callable(let shape): input = shape
        case .refused(let reasons): throw WorkflowRunError("This workflow can't run now. \(reasons.joined(separator: " "))")
        }
        if let refusal = RunAdmission.canLoadModel(surface: .flowRow) { throw WorkflowRunError(refusal.sentence) }
        return try await WorkflowRunner.run(source, input: input, text: text, makeContext: { doc, scope, home in
            let blobs = home.appendingPathComponent("blobs", isDirectory: true)
            let executor = AppFlowExecutorFactory.make(scope: scope, appState: appState, transforms: doc.transforms,
                                                       blobDirectory: blobs)
            let store = FlowCacheStore(root: home.appendingPathComponent("cache", isDirectory: true))
            let caching = CachingExecutor(inner: executor, store: store, cacheTier: "real", catalog: executor.catalog,
                                          runSeed: scope.runSeed, workspace: scope.workspace, flowID: scope.locationID)
            return FlowRunner.RunContext(scope: scope, blobDirectory: blobs, executor: caching)
        }, progress: progress)
    }
}

/// What decides which workflows can be served, for `onChange`.
struct WorkflowInputs: Equatable {
    let catalogLoaded: Bool
    let installed: Set<String>
    let flows: [UserFlowStore.Entry]

    @MainActor init(_ appState: AppState) {
        catalogLoaded = appState.browserData != nil
        installed = appState.installedModelIDs
        flows = appState.userFlowEntries
    }
}
