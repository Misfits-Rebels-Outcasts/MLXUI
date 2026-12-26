import Foundation

/// The real executor — dispatches a row to its instant tool or its model stage (through
/// the app's registry, injected as a closure so FlowKit stays free of model modules).
/// Mirrors `engines/real.py::_dispatch`: instant tool → frame-backed model → plain model.
///
/// **Frame-backed model rows** (Summarize, Rewrite, …) render the task's frame (settings +
/// asset substituted) and feed that rendered prompt to the LLM stage — `run_framed`'s
/// contract: the runtime-owned frame is the prompt, handed to the model verbatim.
///
/// **Sequential load/release** is correct by construction: each row builds a **fresh** stage
/// from the resolver and holds no reference past its row, so one engine is released before
/// the next loads (there is no engine cache in R2).
nonisolated struct RealExecutor: FlowExecutor {
    let workspace: FlowWorkspace
    let flowID: String
    let blobDirectory: URL
    /// Builds a `PipelineStage` for an installed model. Captures the app's `ModelRegistry`
    /// (constructed on the main actor); the closure hops to the main actor itself.
    let makeModelStage: @Sendable (ModelEntry, StageConfig) async throws -> any PipelineStage
    /// OCP-2-3: how the row's named model's stage varies with `StageConfig.prompt` — resolved
    /// through the app registry (`AppFlowExecutorFactory`), injected as a closure so FlowKit
    /// stays module-free. `.none` default keeps mock executors / `stageConfig` tests working.
    var promptSupport: @Sendable (ModelEntry) async -> PromptSupport = { _ in .none }
    /// Installed catalog ids, so a not-installed model refuses with the right sentence.
    let installedModelIDs: Set<String>
    /// The flat `browser.json` entries, for `CatalogBridge.resolve`.
    let catalog: [ModelEntry]
    /// CFM-R10-Direct: the flow's declared `transforms:` — a row naming one runs its script
    /// fenced (never in the App Store build; `canRun` refuses there).
    var transforms: [String: TransformDef] = [:]
    /// SC-5b (gate D): called before a model row loads; throws `ServedLoadQuestion` to park the run when the load would stop
    /// keeping a served model ready (and the row's failure sentence when the user declined). `nil` = no question
    /// (tests, mock runs).
    var servedLoadGate: (@Sendable (_ path: String, _ model: ModelEntry) async throws -> Void)?
    /// LY-7/CL-6 — `LayaDecisionEngine`'s only call into the actual engine, injected like
    /// `makeModelStage` so a test can fake `LayaEngine` without loading a real checkpoint. The
    /// default calls the real `LayaEngineCache`/`LayaEngine.predict`.
    var askLaya: @Sendable (URL, String, [LayaQuestion]) async throws -> [LayaAnswer] = { directory, state, questions in
        let lease = try await LayaEngineCache.shared.lease(for: directory, holder: .flow)   // SC-2b
        defer { lease.release() }
        return try await lease.value.predict(state: state, questions: questions)
    }
    /// CL-6 — `CLMDecisionEngine`'s only call into the actual engine, same injection shape as
    /// `askLaya`. The default calls the real `CLMEngineCache`/`CLMEngine.answer` for a single
    /// question.
    var askCLM: @Sendable (URL, CLMJSON, LayaQuestionType, CLMJSON, CLMJSON) async throws -> LayaAnswer = {
        directory, state, type, instructions, criteria in
        let lease = try await CLMEngineCache.shared.lease(for: directory, holder: .flow)   // SC-2b
        defer { lease.release() }
        let results = try await lease.value.answer(
            state: state, questions: [(id: "q", type: type, instructions: instructions, criteria: criteria)])
        guard let first = results.first else {
            throw LayaPromptError.invalidCriteria("CLM produced no answer")
        }
        return first.answer
    }
    /// CF-7 — `ClefDecisionEngine`'s only call into the actual engine, same injection shape as
    /// `askCLM`. The default calls the real `ClefEngineCache`/`ClefEngine.answer` for a single question.
    var askClef: @Sendable (URL, ClefJSON, ClefQuestionType, ClefJSON, ClefJSON) async throws -> LayaAnswer = {
        directory, state, type, instructions, criteria in
        let lease = try await ClefEngineCache.shared.lease(for: directory, holder: .flow)
        defer { lease.release() }
        let results = try await lease.value.answer(
            state: state, questions: [(id: "q", type: type, instructions: instructions, criteria: criteria)])
        guard let first = results.first else {
            throw ClefError.invalidQuestion("Clef produced no answer")
        }
        return first.answer
    }
    /// `InjectionGuardDecisionEngine`'s only call into the actual engine, injected like `askLaya`.
    var askGuard: @Sendable (URL, String) async throws -> InjectionGuardVerdict = { directory, text in
        try await InjectionGuardEngineCache.shared.check(text, directory: directory, holder: .flow)
    }
    /// `DeciderFlashDecisionEngine`'s only call into the actual engine, injected like `askLaya`.
    var askDeciderFlash: @Sendable (URL, String, DeciderFlashQuestion) async throws -> LayaAnswer = { directory, state, question in
        try await DeciderFlashEngineCache.shared.answer(state: state, question: question, directory: directory, holder: .flow)
    }
    /// MC2-6: source-language detection for a `.translate` row (`TranslateGemma`), injected like `askLaya` so the wiring
    /// tests are deterministic and need no real recogniser. The default is the on-device `NLLanguageRecognizer`; a
    /// `nil` is a refusal, never a guess (owner decision 5).
    var detectLanguage: @Sendable (String) -> String? = { TranslateGemmaLanguageDetector.detectedCode(in: $0) }
    /// SPEC-Q279: the `Forecast` row's only call into the Chronos-2 engine, injected like `askLaya` so tests need no weights.
    var forecast: @Sendable (String, ForecastRequest) async throws -> Chronos2Forecast = { modelID, request in
        try await Chronos2Stage(modelID: modelID).forecast(request)
    }
    /// CFM-R9-5: the decider's fired tag, readable after `execute` (reference box so a value
    /// type can report it through the `FlowExecutor` existential, like `MockExecutor`).
    private let tagBox = TagBox()
    /// CFM-R10-Human: the F002 timeout disclosure from a human row's default, same box.
    private let flagBox = FlagBox()
    /// CFM-R12-8: a staged row's effect, read by the interpreter for `effect_staged`.
    private let stagedBox = StagedBox()
    /// LY-7: a decision-encoder decider's tag/confidence/probabilities, same box shape.
    private let deciderDetailBox = DeciderDetailBox()

    /// CACHE-SIGNALS-1: `RealExecutor` never serves a cache hit itself — always `false`.
    var lastCacheHit: Bool { false }
    var lastTag: String? { tagBox.tag }
    var lastTimeoutFlag: (code: String, message: String)? { flagBox.timeout }
    /// RM-2 — the F010 disclosure from a provider decider's strict-parse tag, same box
    /// shape as `lastTimeoutFlag`. `nil` for every non-provider row.
    var lastProviderDeciderFlag: (code: String, message: String)? { flagBox.providerDecider }
    var lastStaged: (id: String, kind: String, summary: String)? { stagedBox.staged }
    var lastDeciderDetail: (
        tag: String, confidence: Double, probabilities: [(label: String, probability: Double)],
        expectedLevel: Double?, stateTruncated: Bool
    )? { deciderDetailBox.detail }

    /// A reference box for the decider's fired tag.
    private nonisolated final class TagBox: @unchecked Sendable {
        var tag: String?
    }

    /// A reference box for the F002 timeout disclosure and RM-2's F010 disclosure.
    private nonisolated final class FlagBox: @unchecked Sendable {
        var timeout: (code: String, message: String)?
        var providerDecider: (code: String, message: String)?
    }

    /// CFM-R12-8: a staged row's effect, read by the interpreter for `effect_staged`.
    private nonisolated final class StagedBox: @unchecked Sendable {
        var staged: (id: String, kind: String, summary: String)?
    }

    /// LY-7: a decision-encoder decider's tag/confidence/probabilities from its last `execute`.
    private nonisolated final class DeciderDetailBox: @unchecked Sendable {
        var detail: (
            tag: String, confidence: Double, probabilities: [(label: String, probability: Double)],
            expectedLevel: Double?, stateTruncated: Bool
        )?
    }

    func execute(path: String, row: Row, inputs: [Asset],
                 transcript: [FlowInterpreter.TranscriptEntry]?,
                 context: [(label: String, content: String)]?,
                 usedFlowContent: String?) async throws -> Asset {
        // MLX-ERR-1 (journal `2026-466`): every flow row's engine work happens below this line,
        // so this one boundary covers all of them. Without it an MLX error inside a stage is a
        // `fatalError` in mlx-swift — the process dies and the row never reports anything. With
        // it the row fails like any other row, with MLX's own message in the sentence.
        //
        // The body is `executeInner` rather than an indented block so this stays a one-line
        // wrap of the whole dispatch (the same split `MLXChatBackend.run`/`runInner` uses).
        //
        // BCC-1 (R18, backlog R15a): MLX's buffer pool is capped at the Local Server's 1 GiB for the length of the row. Before this a
        // flow row ran with `EngineCache`'s limit (the memory budget, ~17 GiB): Kokoro on flow 9 left 12.9 GiB of freed buffers behind
        // against a 1.9 GiB live peak (BCC-0).
        do {
            return try await ServeMLXMemory.shared.scoped {
                try await MLXErrorGuard.guarded {
                    try await executeInner(path: path, row: row, inputs: inputs, transcript: transcript,
                                           context: context, usedFlowContent: usedFlowContent)
                }
            }
        } catch {
            guard MLXErrorGuard.isMLXError(error) else { throw error }
            throw FlowError.stageFailure(row: path, message: MLXErrorGuard.sentence(for: error))
        }
    }

    /// The real dispatch — see `execute`, which guards it.
    private func executeInner(path: String, row: Row, inputs: [Asset],
                              transcript: [FlowInterpreter.TranscriptEntry]?,
                              context: [(label: String, content: String)]?,
                              usedFlowContent: String?) async throws -> Asset {
        let task = row.task ?? ""
        guard let desc = TaskCatalog.get(task) else {
            throw FlowError.unknownTask(row: task)
        }
        if let gate = servedLoadGate, row.model != nil,
           let entry = try? resolveModel(display: row.model, path: path) {
            try await gate(path, entry)
        }
        tagBox.tag = nil
        flagBox.timeout = nil
        flagBox.providerDecider = nil
        deciderDetailBox.detail = nil

        // CFM-R10-Direct (FIX-2): a row naming a `transforms:` entry runs that script fenced —
        // through the optional Direct implementation. Repeat the earlier canRun refusal here.
        if let transform = transforms[row.task ?? ""] {
            guard let direct = DirectCapabilities.current else {
                throw FlowError.stageFailure(row: path,
                                             message: "the App Store build refuses \(row.task ?? "a transform") — distribute it directly instead.")
            }
            return try direct.runTransform(transform, row, inputs, workspace, flowID, blobDirectory)
        }
        // CFM-R10-Direct: `Improvise` runs its instruction as a fenced shell command in the
        // flow's improvise workdir, snapshotted for undo — Direct build only.
        if row.task == "Improvise" {
            guard let direct = DirectCapabilities.current else {
                throw FlowError.stageFailure(row: path,
                                             message: "the App Store build refuses Improvise — distribute it directly instead.")
            }
            let output = try direct.runImprovise(row.settings, workspace, flowID)
            return Asset(items: [Item(kind: .text, value: output, path: nil, sourceText: nil)])
        }
        if row.task == "Ask Human" || row.task == "Human Input" {
            let s = FlowSettings(row.settings)
            let timeout = s.value(for: "timeout") ?? ""
            let dflt = s.value(for: "default") ?? ""
            let output = inputs.first ?? Asset(items: [])
            if row.task == "Ask Human" {
                tagBox.tag = dflt.isEmpty ? nil : dflt
                if !timeout.isEmpty && !dflt.isEmpty {
                    flagBox.timeout = ("F002", "Nobody answered by \(timeout) — proceeded as `\(dflt)`, unreviewed.")
                }
            } else if !timeout.isEmpty {
                flagBox.timeout = ("F002", "Nobody answered by \(timeout) — proceeded as `unchanged`, unreviewed.")
            }
            return output
        }

        switch desc.taskClass {
        case .instant:
            return try await runInstant(desc, row: row, inputs: inputs, path: path)
        case .model:
            // AFM-2: a row naming the system slot dispatches to Apple Foundation Models
            // entirely, bypassing `resolveModel`/`makeModelStage` (there is no `ModelEntry`
            // to resolve) — checked before the MLX dispatch below, which is otherwise
            // completely untouched.
            if case .runnable(.system(let systemRef), _, _) = CatalogBridge.resolve(row.model ?? "", catalog: catalog) {
                if TaskCatalog.deciderTasks[task] != nil {
                    return try await runAppleFoundationDecider(desc, row: row, inputs: inputs, path: path,
                                                               transcript: transcript, context: context, ref: systemRef)
                }
                return try await runAppleFoundationFrame(desc, row: row, inputs: inputs, path: path, ref: systemRef)
            }
            // RM-2: a row naming a provider slot dispatches to `ProviderStage` (HTTP)
            // entirely, the same bypass-`resolveModel` shape as `.system` above — there is
            // no `ModelEntry`/local file for a remote row either.
            if case .runnable(.provider(let providerRef), _, _) = CatalogBridge.resolve(row.model ?? "", catalog: catalog) {
                if TaskCatalog.deciderTasks[task] != nil {
                    return try await runProviderDecider(desc, row: row, inputs: inputs, path: path,
                                                        transcript: transcript, context: context, ref: providerRef)
                }
                return try await runProviderFrame(desc, row: row, inputs: inputs, path: path, ref: providerRef)
            }
            // CFM-R9-5: deciders render their own frame and fire a declared tag (F004
            // strict-parse), instead of returning the raw reply as content.
            if TaskCatalog.deciderTasks[task] != nil {
                return try await runDecider(desc, row: row, inputs: inputs, path: path,
                                            transcript: transcript, context: context)
            }
            return try await runModel(desc, row: row, inputs: inputs, path: path)
        case .human, .trigger, .agent:
            // Human rows return their default earlier; trigger fires carry their occurrence
            // via the arming session; agent is channel-refused by `canRun`. Keep a truthful
            // sentence as defense in depth.
            throw FlowError.unsupportedTask(row: path, task: row.task ?? "?")
        case .staged:
            // CFM-R12-8: Stage Send / Stage Post queue a visible outbox entry — never send.
            return try await runStaged(row: row, inputs: inputs, path: path)
        case .net:
            // CFM-R12-9 (approved scope) + WS-2: five real tools now — Web Search joined
            // the four GET-only ones once §0 ruling 2 named its providers.
            return try await runNet(row: row, inputs: inputs, path: path)
        }
    }

    /// CFM-R12-9 + WS-2: dispatch the ported networked tools.
    private func runNet(row: Row, inputs: [Asset], path: String) async throws -> Asset {
        switch row.task {
        case "Web Fetch":
            return try await WebFetchTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "HTTP Get":
            return try await HTTPGetTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Fetch Feed":
            return try await FetchFeedTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Download File":
            return try await DownloadFileTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Web Search":
            return try await WebSearchTool(settings: row.settings ?? "").run(inputs: inputs)
        default:
            throw FlowError.unsupportedTask(row: path, task: row.task ?? "?")
        }
    }

    /// CFM-R12-8: stage a Send/Post row into the flow's outbox (the only staged tasks). The
    /// interpreter reads `lastStaged` for the `effect_staged` event.
    private func runStaged(row: Row, inputs: [Asset], path: String) async throws -> Asset {
        // SPEC-Q258 (ER-11): a print entry carries its own stored copy of one PDF or image; nothing prints here (approval is the
        // outbox's print panel). The id is the content's, so the same file staged twice is one pending entry.
        if row.task == "Stage Print" {
            let result = try StagePrintTool.stage(settings: row.settings, inputs: inputs, path: path,
                                                  workspace: workspace, flowID: flowID)
            stagedBox.staged = (result.id, "print", result.summary)
            return Asset(items: [Item(kind: .status, value: result.status, path: nil, sourceText: nil)])
        }
        let kind: String
        switch row.task {
        case "Stage Send": kind = "send"
        case "Stage Post": kind = "post"
        default:
            throw FlowError.unsupportedTask(row: path, task: row.task ?? "?")
        }
        let result = try OutboxStore.stage(row: row, inputs: inputs, kind: kind,
                                           workspace: workspace, flowID: flowID)
        stagedBox.staged = (result.id, kind, result.summary)
        return Asset(items: [Item(kind: .status, value: result.status, path: nil, sourceText: nil)])
    }

    // MARK: - Instant tools

    private func runInstant(_ desc: TaskDescriptor, row: Row, inputs: [Asset], path: String) async throws -> Asset {
        switch desc.name {
        case "Read Audio":
            return try await ReadAudioTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Text":
            return try await ReadTextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Image":
            return try await ReadImageTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Images":
            return try await ReadImagesTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Files":
            return try await ReadFilesTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read PDF":
            return try await ReadPDFTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Index":
            return try await ReadIndexTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Store Index":
            return try await StoreIndexTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Retrieve":
            return try await RetrieveTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Keyword Search":
            return try await KeywordSearchTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Save Audio":
            return try await SaveAudioTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Save Image":
            return try await SaveImageTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Save File":  // SPEC-Q253
            return try await SaveFileTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read Barcode":  // SPEC-Q256
            return try ReadBarcodeTool.run(inputs: inputs, settings: row.settings)
        case "Make Barcode":  // SPEC-Q257
            return try MakeBarcodeTool.make(inputs: inputs, settings: row.settings,
                                            outDirectory: workspace.directory(for: flowID).appendingPathComponent(".blobs"))
        case "Make PDF":  // SPEC-Q255
            return try MakePDFTool.make(inputs: inputs, settings: row.settings,
                                        outDirectory: workspace.directory(for: flowID).appendingPathComponent(".blobs"))
        case "Save Images":
            return try await SaveImagesTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Save Video":
            return try await SaveVideoTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Save Text":
            return try await SaveTextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Split":
            return try await SplitTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Filter":
            return try await FilterTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Dedupe":
            return try await DedupeTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Sort":
            return try await SortTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Extract":
            return try await ExtractTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Replace":  // SPEC-Q254
            return try await ReplaceTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Count":
            return try await CountTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Join Text":
            return try await JoinTextTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Template":
            return try await TemplateTool(settings: row.settings ?? "")
                .run(bundle(inputs)) { _ in }
        case "Read CSV":
            return try TableTool.readCSV(settings: row.settings, from: try resolveFile(row: row, path: path, inputs: inputs))
        case "Read Video":
            return try await ReadVideoTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Extract Frame":
            return try await ExtractFrameTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Extract Audio":
            return try await ExtractAudioTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Trim":
            return try await TrimTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Mux":
            return try await MuxTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        case "Join Video":
            return try await JoinVideoTool(workspace: workspace, flowID: flowID)
                .run(inputs: inputs)
        case "Detect Edges":
            return try await DetectEdgesTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Detect Pose":
            return try await DetectPoseTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Read JSON":
            return try TableTool.readJSON(settings: row.settings, from: try resolveFile(row: row, path: path, inputs: inputs))
        case "Read Context":
            return try await ReadContextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "", path: path)
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Save Context":
            return try await SaveContextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Count Context":
            return try await CountContextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Query Table":
            return try TableTool.queryTable(settings: row.settings, from: try tableInput(row: row, path: path, inputs: inputs))
        case "Set Field":
            return try TableTool.setField(settings: row.settings, from: try tableInput(row: row, path: path, inputs: inputs))
        case "Append Row":
            return try TableTool.appendRow(settings: row.settings, from: try tableInput(row: row, path: path, inputs: inputs))
        case "Merge Record":
            return try TableTool.mergeRecord(settings: row.settings, inputs: inputs)
        case "Table to Text":
            return try TableTool.tableToText(settings: row.settings, from: try tableInput(row: row, path: path, inputs: inputs))
        case "Store Query":
            return try StoreTool.storeQuery(inputs: inputs, settings: row.settings, workspace: workspace, flowID: flowID)
        case "Store Read":
            return try StoreTool.storeRead(inputs: inputs, settings: row.settings, workspace: workspace, flowID: flowID)
        case "Store Write":
            return try StoreTool.storeWrite(inputs: inputs, settings: row.settings, workspace: workspace, flowID: flowID)
        case "Diff":
            // Diff reads inputs[0].items[0] / inputs[1].items[0] — NOT the flattened bundle —
            // so a list-shaped ref is read by its first item only, as in the Python (CFM-FIX-1).
            return try await DiffTool(settings: row.settings ?? "").run(inputs: inputs)
        case "Calculate":
            return try await CalculateTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Range":
            return try await RangeTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Chart":
            return try await ChartTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Compare":
            // CFM-R12-7 group a: a deterministic branch — the fired tag drives the row's
            // `-> { tag: N }` edge, exactly like a decider (the interpreter reads lastTag).
            let result = try CompareTool.run(row: row, inputs: inputs, path: path)
            tagBox.tag = result.firedTag
            return result.output
        case "Resize":
            return try await ResizeTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Crop":
            return try await CropTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Convert":
            return try await ConvertTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Watermark":
            return try await WatermarkTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Overlay Text":
            return try await OverlayTextTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs.first ?? Asset(items: [])) { _ in }
        case "Contact Sheet":
            return try await ContactSheetTool(workspace: workspace, flowID: flowID, settings: row.settings ?? "")
                .run(inputs: inputs)
        default:
            // A catalog task with no Swift tool implementation yet. Name the task, not a
            // misleading kind — the flow declines rather than approximating (rule 5).
            throw FlowError.unsupportedTask(row: path, task: desc.name)
        }
    }

    /// The §2 text tools consume the **bundled flat list** across all refs (the Python's
    /// `_flat_texts(inputs)`) — `Template`'s `{1}`/`{2}` and `Diff`'s `(1,2)` read
    /// positions across refs, not just the first input.
    private func bundle(_ inputs: [Asset]) -> Asset {
        Asset(items: inputs.flatMap { $0.items })
    }

    // MARK: - Model rows

    private func runModel(_ desc: TaskDescriptor, row: Row, inputs: [Asset], path: String) async throws -> Asset {
        // Text to Table (DA-6, SPEC-Q112) — must run **before** `resolveModel`: a model-less
        // row is legitimate (its deterministic fast path inverts CSV a sibling
        // `Table to Text format=csv` row produced), where `resolveModel(display: nil)` throws.
        if desc.refName == "engines.llm.text_to_table" {
            return try await runTextToTable(row: row, inputs: inputs, path: path)
        }

        let modelEntry = try resolveModel(display: row.model, path: path)

        // Extract Structured (DA-3a) — its own branch, ahead of the generic tail. A plain
        // LLM stage would return whatever prose the model emits, never a `.table` (backlog
        // §0b). `ExtractStructuredStage` owns the table's structure; the model is only ever
        // asked "another record?" (a yes/no tag via `fireTag`) and one bounded field value
        // at a time.
        if desc.refName == "engines.llm.extract_structured" {
            // NuExtract3 fills the whole table in one call, from text or a page image.
            if modelEntry.runnerKind == .extract {
                return try await ExtractRow.extract(inputs: inputs, settings: row.settings, in: blobDirectory) { config in
                    try await makeModelStage(modelEntry, config)
                }
            }
            // SPEC-Q280: every other model reads text only; refused here, before any weights load.
            if inputs.contains(where: { $0.items.contains { $0.kind == .image } }) {
                throw FlowError.stageFailure(row: "\(path)", message: ExtractRow.imageRefusal(model: row.model))
            }
            let stage = try await makeExtractionStage(modelEntry)
            let (gate, field) = Self.llmExtractionCalls(stage: stage, path: path)
            return try await ExtractStructuredStage.extract(
                inputs: inputs, settings: row.settings, gate: gate, field: field,
                in: blobDirectory)
        }

        // Identify Speakers (SPEC-Q238, ER-10): the Sortformer stage is audio -> CSV text (`speaker,start,end`); this row's output is
        // a `table`, so the CSV is read back and written in the on-disk table format. Settings are refused by name first.
        if desc.refName == "engines.diarize.identify_speakers" || desc.refName == DetectObjectsRow.refName {   // SPEC-Q290: a photo in
            guard let input = inputs.first else {
                throw FlowError.badInputCardinality(row: "\(path)", expected: desc.refName == DetectObjectsRow.refName ? "an image input" : "an audio input", got: 0)
            }
            let config = try stageConfig(for: desc, row: row, path: "\(path)", model: modelEntry)
            let stage = try await makeModelStage(modelEntry, config)
            let adapter = SingleMediaStage(id: modelEntry.id, name: display(row), inner: stage,
                                           rowLabel: "\(path)", blobDirectory: blobDirectory, upright: true)
            let result = try await adapter.run(input) { _ in }
            guard let csv = result.items.first?.value else {
                throw FlowError.stageFailure(row: "\(path)", message: "\(desc.name) got no \(DetectObjectsRow.list(desc.refName)) back")
            }
            let table: (columns: [String], rows: [TableTool.Row])
            do { table = try DetectObjectsRow.table(desc.refName, csv: csv) } catch {
                throw FlowError.stageFailure(row: "\(path)", message: "\(desc.name) got a \(DetectObjectsRow.list(desc.refName)) it couldn't read")
            }
            return Asset(items: [try TableTool.tableItem(columns: table.columns, rows: table.rows, in: blobDirectory)])
        }

        // FA-6 (GitHub issue #13 decision 8, SPEC-Q261; owner ruling 2026-11-19): the `Align` row — audio plus the known
        // transcript in, a `text,start,end` time-coded table out. Its own branch, ahead of the generic tail: two inputs in
        // the order the row lists them (`Align (1,2)` = audio, then text), `lang=` the only setting, and the `.table`
        // output built here (a `.table` cannot travel through `Media`; the `Text to Table` / `Extract Structured` shape).
        if desc.refName == "engines.asr.align" {  // SPEC-Q261
            return try await runAlign(modelEntry, row: row, inputs: inputs, path: "\(path)")
        }

        // SPEC-Q246: whether a translation specialist may replace the `Translate` frame with its own template, whether `to=` may
        // take a code, and whether `from=` should exist are open in catflow-mlx; the conservative reading is what follows.
        // MC2-6: TranslateGemma on a `Translate` row. The row is `.frame`-backed, but this model is not a chat model: its
        // template takes one structured request, so the rendered frame would be rejected. Branch off **before** the frame
        // path (Trap 6b, the `runDecider` shape): target from `to=`, source detected from the row's own input, raw input
        // text passed to the stage. `TranslateRowRequest` also renders the Properties-tab preview, so the two can't drift.
        if modelEntry.runnerKind == .translate {
            guard !inputs.isEmpty else {
                throw FlowError.badInputCardinality(row: "\(path)", expected: "a text input", got: 0)
            }
            let text = DeciderFrame.flatTexts(inputs).joined(separator: "\n")
            let resolved = try TranslateRowRequest.resolve(settings: row.settings, inputText: text,
                                                           detect: detectLanguage)
            // `to=` is the row's language, not an engine setting: strip it before the curated manifest validates the
            // remaining settings, so the manifest's own max_tokens/temperature defaults apply and unknown keys refuse.
            var config = try llmRunConfig(.default, model: row.model,
                                          rowSettings: TranslateRowRequest.engineSettings(row.settings), path: "\(path)")
            config.sourceLanguage = resolved.sourceCode
            config.targetLanguage = resolved.targetCode
            let stage = try await makeModelStage(modelEntry, config)
            let result = try await stage.run(.text(text), progress: { _ in })
            return try persist(result, rowLabel: "\(path)")
        }

        // SPEC-Q252 / PF-9 (owner ruling 2026-11-18): the `Redact` row. One text in, the redacted text out; the one
        // setting is `only=`, a comma-separated subset of person, email, phone, url, address, date, account and secret
        // (default all eight). Any other key, and any unknown category, is refused by name — never ignored. Branches
        // before the frame path for the same reason `.translate` does: the Privacy Filter stage is a plain text→text
        // stage, and the curated manifest is the settings authority.
        if modelEntry.runnerKind == .redact {
            let texts = DeciderFrame.flatTexts(inputs)
            guard inputs.count == 1, texts.count == 1, let text = texts.first else {
                throw FlowError.badInputCardinality(row: "\(path)", expected: "one text input",
                                                   got: max(inputs.count, texts.count))
            }
            var config = StageConfig.default
            config.redactOnly = try redactCategories(for: row, path: "\(path)")
            let stage = try await makeModelStage(modelEntry, config)
            let result = try await stage.run(.text(text), progress: { _ in })
            return try persist(result, rowLabel: "\(path)")
        }

        // The `Forecast` row is table → table, which no frame or `SingleMediaStage` can carry (`ForecastRow.swift`).
        if desc.refName == "engines.forecast.forecast" || modelEntry.runnerKind == .forecast {  // SPEC-Q279
            return try await runForecast(modelEntry, row: row, inputs: inputs, path: path)
        }

        // Frame-backed: render the frame into a prompt, then run the LLM stage on it. The
        // full reference bundle feeds the renderer (B1) — `Rewrite (1,2)` sees both refs.
        // FV-2: goes through `FramePreview.render`, the same function the Properties-tab
        // preview calls, so a run and its preview cannot render different prompts.
        if desc.refKind == .frame {
            guard !inputs.isEmpty else {
                throw FlowError.badInputCardinality(row: "\(path)", expected: "a text input", got: 0)
            }
            let prompt = try FramePreview.render(task: desc.name, refName: desc.refName,
                                                 settings: row.settings, assets: inputs, tags: [])
            // SET-1 / RA-04: a framed generation row (Summarize, Rewrite, Revise, …) receives
            // its manifest's sampler defaults — before this it always ran at StageConfig's
            // hardcoded 512 tokens whatever the manifest or a `max_tokens=` row setting said.
            let config = try llmRunConfig(.default, model: row.model, rowSettings: row.settings, path: "\(path)")
            let stage = try await makeModelStage(modelEntry, config)
            let result = try await stage.run(.text(prompt), progress: { _ in })
            return try persist(result, rowLabel: "\(path)")
        }

        // Rerank: list-shaped ([text] + query → [text], reordered), never a
        // `SingleMediaStage` — that adapter requires exactly one item and must not be
        // widened (MoC-3-3, RSI/DelegateMoCBacklog.md). `stageConfig` already refused a
        // missing query with a named error; `config.query` is guaranteed here.
        if desc.refName.hasPrefix("engines.rerank.") {
            guard let input = inputs.first else {
                throw FlowError.badInputCardinality(row: "\(path)", expected: "a list of text items", got: 0)
            }
            let config = try stageConfig(for: desc, row: row, path: "\(path)")
            guard let query = config.query else {
                throw FlowError.missingRerankQuery(row: "\(path)")
            }
            let stage = try await makeModelStage(modelEntry, config)
            // The seam MoC-4's RerankSDK conforms to: its `PipelineStage` is `.text → .text`,
            // called once per candidate (never batched — right-padding a batch corrupts the
            // last-token read for every candidate shorter than the longest), with the query
            // and candidate joined by a newline; the returned text parses as the score.
            let scorer: @Sendable (String, String) async throws -> Double = { query, candidate in
                let result = try await stage.run(.text("\(query)\n\(candidate)")) { _ in }
                guard case .text(let scoreText) = result,
                      let score = Double(scoreText.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                    throw FlowError.stageFailure(row: "\(path)", message: "the rerank model returned a non-numeric score")
                }
                return score
            }
            let rerank = RerankStage(id: modelEntry.id, name: display(row), rowLabel: "\(path)",
                                     query: query, topK: config.topK, scorer: scorer)
            return try await rerank.run(input) { _ in }
        }

        // `Edit Image` and `Instruct Edit` take a photo and words (`PhotoEditRow`), so they can't go through `SingleMediaStage`.
        if desc.refName == PhotoEditRow.refName {
            guard Flux2KleinBooking.isKlein(modelEntry) else {
                throw FlowError.stageFailure(row: "\(path)", message: "\(display(row)) can't edit a photo; use FLUX.2 Klein 4B.")
            }
            let (photo, prompt) = try PhotoEditRow.inputs(inputs, settings: row.settings, task: desc.name, path: "\(path)")
            let config = try PhotoEditRow.sized(stageConfig(for: desc, row: row, path: "\(path)", model: modelEntry), photo: photo)
            let stage = try await makeModelStage(modelEntry, config)
            let result = try await Flux2KleinEditPhoto.$current.withValue(ImageMedia(cgImage: photo)) {
                try await stage.run(.text(prompt)) { _ in }
            }
            return try persist(result, rowLabel: "\(path)")
        }

        // These take or give what `Media` can't carry: sound with more than one channel (`Media.audio` has one), an SVG drawing, a photo with its mask.
        if let run = FileRows.run[desc.refName] {
            let config = try stageConfig(for: desc, row: row, path: "\(path)", model: modelEntry)
            return try await run(inputs, modelEntry, "\(path)", blobDirectory) {
                try await makeModelStage(modelEntry, config)
            }
        }

        // Plain model: wrap the registry stage in SingleMediaStage (unwraps one Item,
        // runs, persists heavy outputs file-backed). A row with no upstream input falls
        // back to the settings' first bare token as the text prompt for the prompt-driven
        // diffusion engines — the Python `_prompt` rule (row 1 of `8-VoiceoverBed`'s
        // `Generate Sound` carries its prompt in the settings).
        let media: Asset
        if let input = inputs.first {
            media = input
        } else if desc.refName.hasPrefix("engines.diffusion.generate_") {
            guard let prompt = FlowSettings(row.settings).firstBare() else {
                throw FlowError.missingInlineValue(row: "\(path)", kind: .text)
            }
            media = Asset(items: [Item(kind: .text, value: prompt, path: nil, sourceText: nil)])
        } else {
            // SPEC-Q228: the reference's `engines/embed.py` falls back to the settings string
            // here too (`engines.embed.embed`), the same way the diffusion branch above does —
            // this `else` throws instead. A no-input `Embed` row fails on this runtime where
            // the reference succeeds; confirmed live in 3 bundled flows (17-AskYourDocs,
            // 19-CorrectiveRag, 44-FrontierEscalate). Not fixed here — its own cycle.
            throw FlowError.badInputCardinality(row: "\(path)", expected: "an input", got: 0)
        }
        let config = try await sanitizedPrompt(
            stageConfig(for: desc, row: row, path: "\(path)", model: modelEntry), for: modelEntry)
        let stage = try await makeModelStage(modelEntry, config)
        let adapter = SingleMediaStage(id: modelEntry.id, name: display(row),
                                       inner: stage, rowLabel: "\(path)",
                                       blobDirectory: blobDirectory, upright: ["engines.matte.remove_background", "engines.colorize.colorize_image", "engines.denoise.denoise_photo", "engines.dewarp.flatten_page"].contains(desc.refName))
        return try await adapter.run(media) { _ in }
    }

    /// Text to Table (DA-6, SPEC-Q112). The asymmetry, verbatim from
    /// `engines/llm.py::text_to_table`: a row with **no** model tries `parseDelimitedTable`
    /// and raises only if it genuinely fails; a row that **names** one skips the fast path
    /// entirely and runs the extraction loop (`ExtractStructuredStage.extractRows`, shared per
    /// SPEC-Q112). Explicit beats implicit.
    private func runTextToTable(row: Row, inputs: [Asset], path: String) async throws -> Asset {
        guard row.model != nil else {
            return try await TextToTableStage.toTable(
                inputs: inputs, settings: row.settings, model: nil, in: blobDirectory)
        }
        let modelEntry = try resolveModel(display: row.model, path: path)
        let stage = try await makeExtractionStage(modelEntry)
        let (gate, field) = Self.llmExtractionCalls(stage: stage, path: path)
        return try await TextToTableStage.toTable(
            inputs: inputs, settings: row.settings, model: (gate, field), in: blobDirectory)
    }

    // MARK: - Align (FA-6)

    /// The `Align` row (issue #13 decision 8, SPEC-Q261): two inputs in the order the row lists them — an audio item
    /// first, the transcript text second — one `lang=` setting, then the aligner's `text,start,end` table.
    ///
    /// The result is a file-backed `.table` item in `TableTools.tableItem`'s shape (so `Query Table`, `Table to Text`
    /// and `Save Text`'s siblings read it like any table), and it also carries its CSV in `value`: `Save Text` only
    /// writes inline text, so the row chain the issue names (`Read Audio` → `Read Text` → `Align (1,2)` → `Save Text`)
    /// writes the CSV without an extra `Table to Text` row.
    ///
    /// Owner ruling 4 (Boo, 2026-11-27): "Accept it if it goes through `TableTool.tableItem(columns:rows:in:)` with
    /// columns exactly `text`, `start`, `end`. If it doesn't, change it so it does." The condition holds (`tableItem` with
    /// exactly `text,start,end`), and the CSV in `value` is the PR's described addition the ruling accepted.
    ///
    /// The table's `start` and `end` cells are numbers (the Identify Speakers precedent), so `Table to Text format=csv`
    /// renders them with `TableTool.formatDouble` (e.g. `0.24`, `2`), while the row's `value` CSV, the Run screen and
    /// Export CSV keep three decimals.
    private func runAlign(_ modelEntry: ModelEntry, row: Row, inputs: [Asset], path: String) async throws -> Asset {
        let expected = "two inputs: the audio first and the transcript second"
        guard inputs.count == 2 else {
            throw FlowError.badInputCardinality(row: path, expected: expected, got: inputs.count)
        }
        guard let audioItem = inputs[0].items.first, audioItem.kind == .audio, let audioPath = audioItem.path else {
            throw FlowError.badInputCardinality(row: path, expected: "an audio input first", got: inputs[0].items.count)
        }
        guard let textItem = inputs[1].items.first, textItem.kind == .text else {
            throw FlowError.badInputCardinality(row: path, expected: "a text input second (the transcript)",
                                                got: inputs[1].items.count)
        }
        let transcript: String
        if let value = textItem.value {
            transcript = value
        } else if let textPath = textItem.path, let data = try? Data(contentsOf: textPath) {
            transcript = String(decoding: data, as: UTF8.self)
        } else {
            throw FlowError.badInputCardinality(row: path, expected: "a text input second (the transcript)", got: 1)
        }
        let language = try AlignRowRequest.languageCode(settings: row.settings, rowLabel: path)
        let buffer = try AudioFileReader.read(audioPath)
        // The transcript is run input, not a load setting (ruling 17, `AlignTranscript`): one engine per language.
        let stage = try await makeModelStage(modelEntry, StageConfig(language: language))
        let output = try await AlignTranscript.$current.withValue(transcript) {
            try await stage.run(.audio(buffer)) { _ in }
        }
        guard case let .text(csv) = output else {
            throw StageError.kindMismatch(expected: .text, got: output.kind)
        }
        let units = try AlignmentExport.parseCSV(csv)
        do {
            let item = try TableTool.tableItem(columns: AlignmentExport.columns,
                                               rows: AlignmentExport.tableRows(units),
                                               in: blobDirectory)
            return Asset(items: [Item(kind: .table, value: AlignmentExport.csv(units),
                                      path: item.path, sourceText: nil)])
        } catch {
            throw FlowError.writeFailed(row: path, path: "the alignment table")
        }
    }

    /// The one LLM stage both `Extract Structured` and a model-named `Text to Table` build:
    /// `maxTokens` = `DEFAULT_MAX_FIELD_TOKENS` (the yes/no gate needs only a word — a shared
    /// cap, a noted divergence from the Python whose `decide` path isn't token-bounded), and
    /// **`temperature: 0`** (DA-5 — the Python pins `temp=0.0` on both calls; a sampled gate
    /// makes the loop's *termination* non-deterministic).
    private func makeExtractionStage(_ model: ModelEntry) async throws -> any PipelineStage {
        try await makeModelStage(
            model, StageConfig(maxTokens: ExtractStructuredStage.maxFieldTokens, temperature: 0))
    }

    /// `_extract_rows`'s two model calls, bridged onto a built stage: the yes/no gate
    /// (`decide(…, tags=("yes","no"))` → `fireTag`) and one bounded line
    /// (`_mlx_complete_line` → the stage's first output line).
    private static func llmExtractionCalls(stage: any PipelineStage, path: String)
        -> (gate: @Sendable (String) async throws -> String,
            field: @Sendable (String) async throws -> String) {
        let gate: @Sendable (String) async throws -> String = { prompt in
            let (tag, _) = try await Self.fireTag(
                stage: stage, prompt: prompt,
                tags: ExtractStructuredStage.continueTags, rowLabel: path)
            return tag
        }
        let field: @Sendable (String) async throws -> String = { prompt in
            let result = try await stage.run(.text(prompt), progress: { _ in })
            guard case .text(let text) = result else { return "" }
            return text.split(separator: "\n", maxSplits: 1,
                              omittingEmptySubsequences: false).first.map(String.init) ?? text
        }
        return (gate, field)
    }

    private func display(_ row: Row) -> String { row.model ?? "" }

    /// A `.table` item from the first input (the table tools' input contract).
    private func tableInput(row: Row, path: String, inputs: [Asset]) throws -> Item {
        guard let item = inputs.first?.items.first, item.kind == .table else {
            throw FlowError.badInputCardinality(row: "\(path)", expected: "a table input", got: 0)
        }
        return item
    }

    /// Resolve a Read tool's source file: an upstream `.file` item, else the settings path.
    /// FIP-3: routed through the shared `ReadPath.resolve`, so `Read CSV`/`Read JSON` report a
    /// missing file the same house-voice way as the other nine `Read *` tasks, instead of
    /// letting `TableTool.readCSV`/`readJSON`'s raw `Data(contentsOf:)` failure escape uncaught.
    private func resolveFile(row: Row, path: String, inputs: [Asset]) throws -> URL {
        do {
            return try ReadPath.resolve(workspace: workspace, flowID: flowID, path: path,
                                        settings: row.settings ?? "", inputs: inputs,
                                        kind: .file, row: row.task ?? "?")
        } catch FlowError.missingInlineValue {
            throw FlowError.badInputCardinality(row: row.task ?? "?", expected: "a file path", got: 0)
        }
    }

    private func resolveModel(display: String?, path: String) throws -> ModelEntry {
        guard let display else {
            throw FlowError.missingInlineValue(row: "\(path)", kind: .text)
        }
        let modelEntry: ModelEntry
        switch CatalogBridge.resolve(display, catalog: catalog) {
        case .runnable(let slot, _, _):
            guard let entry = slot.modelEntry else {
                // MS: a non-cataloged slot (system/provider) has no MLX `ModelEntry` to load.
                // AFM/RM each add their own stage before this path is reachable for real —
                // `resolve` never produces one of these yet (their registries are empty).
                throw FlowError.modelNotRunnable(row: "\(path)", display: slot.displayName,
                                                 reason: "\(slot.displayName) doesn't run through the MLX executor.")
            }
            modelEntry = entry
        case .notRunnable(let name, let reason, _):
            throw FlowError.modelNotRunnable(row: "\(path)", display: name, reason: reason)
        }
        guard installedModelIDs.contains(modelEntry.id) else {
            throw StageError.modelNotInstalled(id: modelEntry.id)
        }
        return modelEntry
    }

    // MARK: - CFM-R9-5: deciders

    /// CFM-R9-5: render the decider's own frame (Judge's candidate labeling, Think's
    /// tool/transcript loop, the rest the shared frame), run the model, and fire a declared
    /// tag via F004 strict-parse + one retry (the `mlx-swift-lm`-portable stand-in for the
    /// Python's token-trie logits mask — see `DeciderFrame`'s SPEC-Q note). Never guesses.
    private func runDecider(_ desc: TaskDescriptor, row: Row, inputs: [Asset], path: String,
                            transcript: [FlowInterpreter.TranscriptEntry]?,
                            context: [(label: String, content: String)]?) async throws -> Asset {
        let modelEntry = try resolveModel(display: row.model, path: path)
        // LY-7/CL-6: a `.decision` entry (a non-generative decision encoder) never builds an
        // LLM stage — it answers through a `DecisionEngine` instead, picked by
        // `modelEntry.family` inside `runDecisionDecider`.
        if modelEntry.runnerKind == .decision {
            return try await runDecisionDecider(desc, row: row, inputs: inputs, modelEntry: modelEntry, path: path)
        }
        let task = desc.name
        let (basePrompt, tags) = try Self.deciderPrompt(desc, row: row, inputs: inputs,
                                                        transcript: transcript, context: context)

        let stage = try await makeModelStage(modelEntry, .default)
        let (tag, rawReply) = try await Self.fireTag(stage: stage, prompt: basePrompt, tags: tags, rowLabel: path)
        tagBox.tag = tag

        // The payload follows Spec §7.4: Judge delivers the winning candidate (R2); Think
        // the model's own tool/final line (R3); the rest pass through (R1).
        if task == "Judge" {
            let (_, candidates) = DeciderFrame.splitJudgeBundle(inputs, tags: tags)
            if let index = tags.firstIndex(of: tag), index < candidates.count {
                return Asset(items: candidates[index].items)
            }
            return inputs.first ?? Asset(items: [])
        }
        if task == "Think" {
            return Asset(items: [Item(kind: .text, value: rawReply, path: nil, sourceText: nil)])
        }
        return inputs.first ?? Asset(items: [])
    }

    // MARK: - LY-7/CL-6: decision-encoder deciders (Laya, CLM)

    /// LY-7 (`RSI/DelegateLayaBacklog.md`, Phase LY-B), generalised by CL-6
    /// (`RSI/DelegateCLMBacklog.md` §CL-0 gate C, ruled (1) — one shared decider path). Neither
    /// engine reads frames — no `FramePreview.render`, no `fireTag`/F004 strict-parse — each
    /// answers a typed choice/score question about the state directly. Three
    /// separately-readable steps, unchanged in shape from LY-7:
    /// 1. `DecisionAsk` bundles the plain, engine-agnostic question (gates E/F) — the shared
    ///    part. Each conformer builds its own native question representation from it
    ///    (`DecisionEngine.swift`).
    /// 2. `engine.decide` is the one call into the actual engine (or a fake, in tests).
    /// 3. The tag-firing + detail-logging below never touches the engine itself.
    // SPEC-Q234 (`catflow-mlx/SPEC_QUESTIONS.md`, filed 2026-09-29: "a decider may be served
    // by a non-generative decision engine").
    //
    /// CL-7: every family a `DecisionEngine` conformer claims — the single source of truth
    /// `decisionEngineBoundModel(for:catalog:)` below checks against. Keep the two in sync: a
    /// third engine needs a case in the switch below **and** an entry in this set.
    static let decisionEngineFamilies: Set<String> = ["Laya", "CLM", "Clef", DeciderFlashCheckpoint.family]

    /// The families in the order the refusal sentence lists them, with the model names to use.
    /// `decisionEngineFamilies` is the set that decides routing; this is only its prose — a test
    /// asserts the two agree, so a fourth engine cannot leave the sentence stale.
    static let decisionEngineFamilyOrder: [(family: String, modelName: String)] = [
        ("Laya", "Laya 0.4B"), ("CLM", "CLM 8B"), ("Clef", "Clef Flash"),
        (DeciderFlashCheckpoint.family, DeciderFlashCheckpoint.display),
    ]

    /// The served deciders' names, for `runDecisionDecider`'s `default:` refusal.
    static var servedDeciderNames: [String] {
        decisionEngineFamilyOrder.map(\.modelName)
    }

    /// CL-7: whether `row` names a `runnerKind == .decision` entry a `DecisionEngine`
    /// actually serves — resolved the same way `resolveModel`/`runDecisionDecider` would, so
    /// the row inspector's frame-preview special case (`FlowRowInspectorView`) can't drift
    /// from what a real run does. `nil` when the row's model doesn't resolve, isn't
    /// `.decision`, or is a `.decision` family no `DecisionEngine` claims.
    static func decisionEngineBoundModel(for row: Row, catalog: [ModelEntry]) -> ModelEntry? {
        guard let display = row.model,
              case let .runnable(slot, _, _) = CatalogBridge.resolve(display, catalog: catalog),
              let model = slot.modelEntry,
              model.runnerKind == .decision,
              decisionEngineFamilies.contains(model.family) || model.family == InjectionGuardCheckpoint.family
        else { return nil }
        return model
    }

    /// MC2-6: whether `row` names a `.translate` entry, resolved exactly as `runModel` resolves it — so the row
    /// inspector's preview special case (`FlowRowInspectorView`) can't drift from what a real run does.
    static func translateBoundModel(for row: Row, catalog: [ModelEntry]) -> ModelEntry? {
        guard let display = row.model,
              case let .runnable(slot, _, _) = CatalogBridge.resolve(display, catalog: catalog),
              let model = slot.modelEntry,
              model.runnerKind == .translate
        else { return nil }
        return model
    }

    private func runDecisionDecider(_ desc: TaskDescriptor, row: Row, inputs: [Asset],
                                    modelEntry: ModelEntry, path: String) async throws -> Asset {
        let task = desc.name
        // Not in `decisionEngineFamilies`: those are the deciders that read the row's question, and the ones the refusals
        // below suggest instead.
        if modelEntry.family == InjectionGuardCheckpoint.family,
           let refusal = InjectionGuardDecisionEngine.refusal(task: task, tags: Self.declaredTags(row)) {
            throw FlowError.stageFailure(row: path, message: refusal)
        }
        // Judge, Think, Decide (and anything else reaching here) — a decision encoder only
        // serves the three frame-backed deciders whose answer is a typed choice/score, same
        // shape as AFM-2's Think refusal. The message names the row's own model, not a
        // hard-coded one — this refusal is shared by every decision-encoder family.
        guard task == "Classify" || task == "Gate" || task == "Score" else {
            throw FlowError.stageFailure(row: path,
                message: "\(modelEntry.displayName) doesn't serve \(task) — pick a language model for this row.")
        }

        let engine: any DecisionEngine
        switch modelEntry.family {
        case "Laya": engine = LayaDecisionEngine(askLaya: askLaya)
        case "CLM": engine = CLMDecisionEngine(askCLM: askCLM)
        case "Clef": engine = ClefDecisionEngine(askClef: askClef)
        case InjectionGuardCheckpoint.family: engine = InjectionGuardDecisionEngine(askGuard: askGuard)
        case DeciderFlashCheckpoint.family: engine = DeciderFlashDecisionEngine(askDeciderFlash: askDeciderFlash)
        default:
            // Any future `.decision` family no conformer claims yet — refuse clearly rather
            // than guess an engine, naming the row's own model **and** the models that are
            // served. The list comes from `decisionEngineFamilyOrder`, not a hard-coded
            // sentence, so adding an engine updates this refusal by construction.
            // One series, ending in "or a language model" — no force-unwrap, no second "or":
            // "pick Laya 0.4B, CLM 8B, Clef Flash, or a language model for this row."
            let listed = Self.servedDeciderNames.joined(separator: ", ")
            throw FlowError.stageFailure(row: path,
                message: "\(modelEntry.displayName) isn't available in workflows yet — "
                    + (listed.isEmpty
                        ? "pick a language model for this row."
                        : "pick \(listed), or a language model for this row."))
        }

        let tags = Self.declaredTags(row)
        let type: LayaQuestionType = task == "Score" ? .score : .choice
        let state = DeciderFrame.flatTexts(inputs).joined(separator: "\n")
        let ask = DecisionAsk(type: type, instructions: Self.layaInstructions(from: row.settings), tags: tags)

        let directory = ModelStore.shared.directory(forModelID: modelEntry.id)
        let answer: LayaAnswer
        do {
            answer = try await engine.decide(directory: directory, state: state, ask: ask)
        } catch let error as LayaPromptError {
            // Laya's `.tooManyOptions` ("too many options for the token budget"), CLM's "no
            // answer", and any other engine-side validation surface as a clear stage failure,
            // not a crash.
            throw FlowError.stageFailure(row: path, message: error.description)
        } catch let error as InjectionGuardError {
            throw FlowError.stageFailure(row: path, message: error.localizedDescription)
        } catch let error as DeciderFlashError {
            throw FlowError.stageFailure(row: path, message: error.localizedDescription)
        }

        let (tag, expectedLevel) = Self.layaFiredTag(answer: answer, type: type, tags: tags)
        tagBox.tag = tag
        // SPEC-Q235 (`catflow-mlx/SPEC_QUESTIONS.md`, filed 2026-09-29: the truncation info
        // code, recommended F012, not yet ratified) — stays code-less in `lastDeciderDetail`
        // until F012 lands; see `FlowRunner.swift`'s `lastDeciderDetail` doc comment.
        deciderDetailBox.detail = (
            tag: tag, confidence: answer.confidence,
            probabilities: Array(zip(tags, answer.probabilities)),
            expectedLevel: expectedLevel, stateTruncated: answer.stateTruncated)

        // Spec §7.4 R1, same as the LLM path: Classify/Gate/Score pass the input through.
        return inputs.first ?? Asset(items: [])
    }

    /// A declared `tags: a, b, c` clause, trailing in the criterion text — stripped for
    /// Laya's `instructions`, which must read as the bare question. `CatParser`'s own parse-
    /// time `extractTags` already removes this from a v0.8 row's `settings` before `runDecider`
    /// ever sees it, so this is normally a no-op in practice; kept explicit (not assumed) per
    /// LY-7's own instruction, and pinned by a test on the exact fixture LY-7 names:
    /// `"Urgency? tags: act, read, ignore"` → `"Urgency?"`.
    private static let reTagsClauseTrailing = NSRegularExpression.compiled(
        #"\s*tags:\s*(\w+(?:\s*,\s*\w+)*)\s*$"#)

    /// DECIDER-UNQUOTE-1: `CatParser.extractTags` (`CatParser.swift`) deliberately leaves the
    /// surrounding `"…"` on a quoted criterion in `row.settings` — it only lifts the `tags:`
    /// clause out of the *last* quoted span and re-wraps what's left (`newQuoted =
    /// "\"\(newInner)\""`), exactly like the reference parser's own `_extract_tags`
    /// (`catflow-mlx/src/catflow/core/parser.py:1225`, `new_quoted = f'"{new_inner}"'`). Both
    /// parsers hand the quotes on to the consumer on purpose — the reference's own generative
    /// decider path unquotes before use (`catflow-mlx/src/catflow/engines/llm.py:834`, `schema
    /// = _unquote(settings.strip())`). `layaInstructions` never did, so every decision-encoder
    /// Gate/Classify/Score sent its state head a question wrapped in literal `"…"` characters
    /// (found diagnosing smoke row 101, flow 78: CLM's Gate flipped `approve`/`hold` on 4 of 5
    /// invoices relative to the same question asked without the quotes). Unquote before
    /// stripping the tags clause — `FlowSettings.unquote` already does exactly the reference's
    /// `_unquote` (`FlowSettings.swift:91`).
    private static func layaInstructions(from settings: String?) -> String {
        let text = FlowSettings.unquote((settings ?? "").trimmingCharacters(in: .whitespaces))
        guard let match = reTagsClauseTrailing.firstMatch(in: text),
              let range = Range(match.range, in: text)
        else { return text }
        var out = text
        out.removeSubrange(range)
        return out.trimmingCharacters(in: .whitespaces)
    }

    /// Step 3 — Classify/Gate fire the winning label directly (`answer.choiceLabel`); Score
    /// fires the declared tag at the **argmax** probability level (gate F: a declared band,
    /// never an interpolation of `answer.scoreValue`) and returns that expected level
    /// separately, for `lastDeciderDetail` to log alongside the fired tag.
    private static func layaFiredTag(answer: LayaAnswer, type: LayaQuestionType, tags: [String])
        -> (tag: String, expectedLevel: Double?)
    {
        switch type {
        case .choice:
            return (answer.choiceLabel ?? tags.first ?? "", nil)
        case .score:
            var bestIndex = 0
            for i in 1 ..< answer.probabilities.count where answer.probabilities[i] > answer.probabilities[bestIndex] {
                bestIndex = i
            }
            let tag = tags.indices.contains(bestIndex) ? tags[bestIndex] : (tags.first ?? "")
            return (tag, answer.scoreValue)
        case .noul:
            return ("", nil)   // unreachable — Classify/Gate/Score never build a .noul question
        }
    }

    /// The decider's prompt + declared tags, extracted from `runDecider` (AFM-2) so
    /// `runAppleFoundationDecider` builds the identical prompt a real MLX decider would, and
    /// only the tag-acquisition step differs (F004 strict-parse-retry vs. AFM's guided
    /// generation). `static` — reads only its arguments, same reasoning as `fireTag`.
    private static func deciderPrompt(_ desc: TaskDescriptor, row: Row, inputs: [Asset],
                                      transcript: [FlowInterpreter.TranscriptEntry]?,
                                      context: [(label: String, content: String)]?) throws -> (prompt: String, tags: [String]) {
        let task = desc.name
        let settings = row.settings
        let ctxText = context?.map { "\($0.label): \($0.content)" }.joined(separator: "\n")
        let tags = Self.declaredTags(row)

        let basePrompt: String
        if desc.refName.hasPrefix("frames/") {
            // FV-2: goes through `FramePreview.render`, the same function the Properties-tab
            // preview calls (fact 7's Judge/Think/else split now lives there, once, instead
            // of here). `toolLines`/`soFar` are only read by the Think branch inside it;
            // computing them for every decider is cheap (empty edges/transcript otherwise).
            let toolLines = DeciderFrame.renderThinkTools(edges: row.clause?.edges ?? [])
            let soFar = DeciderFrame.renderTranscript(entries: transcript ?? [])
            basePrompt = try FramePreview.render(task: task, refName: desc.refName, settings: settings,
                                                 assets: inputs, tags: tags, tools: toolLines,
                                                 transcript: soFar, context: ctxText)
        } else {
            // `Decide` (the engine-backed decider) has no frame file — the Python's `decide`
            // builds the ask from the asset directly.
            // SPEC-Q230 (does this get a Properties-tab prompt box, and if so what does it
            // say when `text` isn't empty and this fallback never runs?) / SPEC-Q231 (`settings`
            // here is `row.settings` raw — quote marks and escapes included, never unquoted —
            // matching the reference's `_resolve_prompt`; any future box over this value
            // should still display the *unquoted* text, per every other editor in this app).
            let text = DeciderFrame.flatTexts(inputs).joined(separator: "\n")
            basePrompt = text.isEmpty ? settings ?? "" : text
        }
        return (basePrompt, tags)
    }

    // MARK: - AFM-2: Apple Foundation Models dispatch

    /// A frame-backed, non-decider row (Summarize, Rewrite, Translate, …) run against Apple
    /// Foundation Models instead of an MLX stage. Renders the identical frame `runModel`
    /// would (same `FrameRenderer` call), then hands the rendered prompt to the AFM executor
    /// with no system instructions — the frame's own text already carries the whole ask, same
    /// as the MLX path.
    private func runAppleFoundationFrame(_ desc: TaskDescriptor, row: Row, inputs: [Asset],
                                         path: String, ref: SystemModelRef) async throws -> Asset {
        guard case .ready = ref.readiness else {
            throw FlowError.stageFailure(row: path, message: Self.appleFoundationUnreadyMessage(ref))
        }
        guard let executor = AppleFoundationAvailability.makeExecutor() else {
            throw FlowError.stageFailure(row: path,
                                         message: "Apple Intelligence isn't available on this Mac right now.")
        }
        guard desc.refKind == .frame else {
            // AFM-2's curated task list is frame-backed text tasks plus the deciders above;
            // anything else naming the system slot is a manifest/task mismatch, not a row
            // the user can fix by editing settings.
            throw FlowError.stageFailure(row: path,
                                         message: "\(ref.displayName) doesn't serve \(desc.name) yet.")
        }
        guard !inputs.isEmpty else {
            throw FlowError.badInputCardinality(row: "\(path)", expected: "a text input", got: 0)
        }
        let frameName = desc.refName
            .replacingOccurrences(of: "frames/", with: "")
            .replacingOccurrences(of: ".frame.txt", with: "")
        let frame = try FrameRenderer.loadFrame(named: frameName)
        let prompt = try FrameRenderer.render(frameText: frame, settings: row.settings, assets: inputs)
        let text = try await executor.generate(instructions: "", prompt: prompt)
        return try persist(.text(text), rowLabel: "\(path)")
    }

    /// A decider row (Classify, Gate, Score, Judge, Decide) run against Apple Foundation
    /// Models' guided generation — never Spec §12.2's strict-parse-plus-one-retry path, and
    /// never **F010** (AFM-2). Builds the identical prompt `runDecider` would
    /// (`deciderPrompt`), then constrains the model's answer to the row's declared tags.
    /// `Think`'s tool/transcript loop is out of AFM's curated scope (not in AFM-2's decider
    /// list) — reaching here for `Think` means the row named the system slot by hand; refused
    /// the same way an unserved task is above.
    private func runAppleFoundationDecider(_ desc: TaskDescriptor, row: Row, inputs: [Asset], path: String,
                                           transcript: [FlowInterpreter.TranscriptEntry]?,
                                           context: [(label: String, content: String)]?,
                                           ref: SystemModelRef) async throws -> Asset {
        guard case .ready = ref.readiness else {
            throw FlowError.stageFailure(row: path, message: Self.appleFoundationUnreadyMessage(ref))
        }
        guard let executor = AppleFoundationAvailability.makeExecutor() else {
            throw FlowError.stageFailure(row: path,
                                         message: "Apple Intelligence isn't available on this Mac right now.")
        }
        let task = desc.name
        guard task != "Think" else {
            throw FlowError.stageFailure(row: path, message: "\(ref.displayName) doesn't serve Think yet.")
        }
        let (basePrompt, tags) = try Self.deciderPrompt(desc, row: row, inputs: inputs,
                                                        transcript: transcript, context: context)
        guard !tags.isEmpty else {
            throw FlowError.stageFailure(row: path, message: "Row \(path) declares no tags to decide between.")
        }
        let tag = try await executor.generateTag(instructions: "", prompt: basePrompt, tags: tags)
        guard tags.contains(tag) else {
            // Guided generation is supposed to make this unreachable — refuse rather than
            // guess if it ever isn't (the same "never a plausible wrong answer" rule F004
            // enforces on the MLX path).
            throw FlowError.stageFailure(row: path,
                                         message: "Apple Intelligence returned a tag outside the declared set (\(tags.joined(separator: ", "))).")
        }
        tagBox.tag = tag

        if task == "Judge" {
            let (_, candidates) = DeciderFrame.splitJudgeBundle(inputs, tags: tags)
            if let index = tags.firstIndex(of: tag), index < candidates.count {
                return Asset(items: candidates[index].items)
            }
            return inputs.first ?? Asset(items: [])
        }
        return inputs.first ?? Asset(items: [])
    }

    private static func appleFoundationUnreadyMessage(_ ref: SystemModelRef) -> String {
        switch ref.readiness {
        case .needsSetup(let reason, _): return reason
        case .unavailable(let reason): return reason
        case .ready, .needsDownload: return "\(ref.displayName) isn't ready."
        }
    }

    // MARK: - RM-2: provider dispatch

    /// SH-F42: the sentence for a task a provider row isn't sent. `providerName` is the ` @ ` suffix as the bridge writes it
    /// (`anthropic`, or the endpoint URL for a LAN row).
    static func providerTaskRefusal(_ ref: ProviderModelRef, task: String) -> String {
        "\(ref.displayName) runs on \(ref.providerName)'s servers, and \(task) isn't sent to a provider in this app. "
            + "Pick a model on this Mac."
    }

    private static func providerUnreadyMessage(_ ref: ProviderModelRef) -> String {
        switch ref.readiness {
        case .needsSetup(let reason, _): return reason
        case .unavailable(let reason): return reason
        case .ready, .needsDownload: return "\(ref.displayName) isn't ready."
        }
    }

    /// A provider's `max_tokens`, resolved through the manifest's own `resolveEngineSettings`
    /// (SET-1) — the same `maps_to`/default machinery every MLX manifest already uses, so a
    /// row's `max_tokens=` setting (or the manifest's own default) reaches the request body,
    /// never a hardcoded number. Falls back to `512` (the reference's own default) only when
    /// the manifest declares no `max_tokens` setting at all.
    static func providerMaxTokens(_ ref: ProviderModelRef, row: Row, path: String) throws -> Int {
        let resolved = try ref.manifest.resolveEngineSettings(row.settings, rowLabel: path)
        return resolved["max_tokens"].flatMap(Int.init) ?? Self.fallbackProviderMaxTokens
    }

    /// A frame-backed row (Answer, Summarize, Rewrite, …) or Generate (`engines.llm.generate`)
    /// run against a remote provider instead of an MLX stage. Any other task is refused first
    /// (SH-F42, SPEC-Q268): the provider path only sends the input text and returns the reply, so
    /// Redact would send the text off the Mac unredacted and Transcribe, Embed, Describe Image and
    /// the like would do none of their work. Mirrors
    /// `runAppleFoundationFrame`'s shape; the frame-vs-plain branch mirrors `runModel`'s own
    /// (a provider manifest's `tasks` list is advisory for the picker, same as AFM's, not a
    /// hard per-task allow-list at dispatch time — `44-FrontierEscalate.cat`'s own `Answer`
    /// row against `claude-sonnet @ anthropic` relies on exactly this: the manifest's
    /// `tasks: ["Generate", "Decide"]` doesn't list `Answer`, and the row still runs).
    private func runProviderFrame(_ desc: TaskDescriptor, row: Row, inputs: [Asset],
                                  path: String, ref: ProviderModelRef) async throws -> Asset {
        // SPEC-Q268: before the readiness check, so no key is asked for a task that can't run, and before any prompt is built.
        guard desc.refKind == .frame || desc.refName == "engines.llm.generate" else {
            throw FlowError.stageFailure(row: path, message: Self.providerTaskRefusal(ref, task: desc.name))
        }
        guard case .ready = ref.readiness else {
            throw FlowError.stageFailure(row: path, message: Self.providerUnreadyMessage(ref))
        }
        guard !inputs.isEmpty else {
            throw FlowError.badInputCardinality(row: "\(path)", expected: "a text input", got: 0)
        }
        let prompt: String
        if desc.refKind == .frame {
            let frameName = desc.refName
                .replacingOccurrences(of: "frames/", with: "")
                .replacingOccurrences(of: ".frame.txt", with: "")
            let frame = try FrameRenderer.loadFrame(named: frameName)
            prompt = try FrameRenderer.render(frameText: frame, settings: row.settings, assets: inputs)
        } else {
            prompt = DeciderFrame.flatTexts(inputs).joined(separator: "\n")
        }
        let maxTokens = try Self.providerMaxTokens(ref, row: row, path: path)
        let executor = ProviderAvailability.makeExecutor(for: ref.manifest)
        do {
            let text = try await executor.generate(instructions: "", prompt: prompt, maxTokens: maxTokens, temperature: 0)
            return try persist(.text(text), rowLabel: "\(path)")
        } catch let error as ProviderRequestError {
            throw FlowError.stageFailure(row: path, message: (try? ErrorCatalog.fill(
                code: "R904", values: ["provider": ref.displayName, "status": error.status], isV08: true)) ?? "")
        }
    }

    /// A decider row (Classify, Gate, Score, Judge, Decide) run against a remote provider.
    /// Every provider manifest declares `capabilities.constrained_decoding: false`, so this
    /// is Spec §12.2's strict-parse-plus-one-retry path via `fireTag` — the same F004
    /// mechanism the MLX path uses, wrapped through `ProviderStage` (`PipelineStage`) rather
    /// than reimplemented — and, unlike AFM's guided generation, **F010 is disclosed**: the
    /// row's tag is parsed, not guaranteed.
    private func runProviderDecider(_ desc: TaskDescriptor, row: Row, inputs: [Asset], path: String,
                                    transcript: [FlowInterpreter.TranscriptEntry]?,
                                    context: [(label: String, content: String)]?,
                                    ref: ProviderModelRef) async throws -> Asset {
        guard case .ready = ref.readiness else {
            throw FlowError.stageFailure(row: path, message: Self.providerUnreadyMessage(ref))
        }
        let task = desc.name
        // Same scope line AFM-2 drew: Think's tool/transcript loop is a much larger feature
        // than "call the provider and parse a tag," and no ported manifest's `tasks` names
        // it. A row that names Think against a provider directly is refused, not guessed.
        guard task != "Think" else {
            throw FlowError.stageFailure(row: path, message: "\(ref.displayName) doesn't serve Think yet.")
        }
        let (basePrompt, tags) = try Self.deciderPrompt(desc, row: row, inputs: inputs,
                                                        transcript: transcript, context: context)
        guard !tags.isEmpty else {
            throw FlowError.stageFailure(row: path, message: "Row \(path) declares no tags to decide between.")
        }
        let maxTokens = try Self.providerMaxTokens(ref, row: row, path: path)
        let executor = ProviderAvailability.makeExecutor(for: ref.manifest)
        let stage = ProviderStage(id: ref.id, name: ref.displayName, executor: executor,
                                  maxTokens: maxTokens, temperature: 0)
        let tag: String
        do {
            (tag, _) = try await Self.fireTag(stage: stage, prompt: basePrompt, tags: tags, rowLabel: path)
        } catch let error as ProviderRequestError {
            throw FlowError.stageFailure(row: path, message: (try? ErrorCatalog.fill(
                code: "R904", values: ["provider": ref.displayName, "status": error.status], isV08: true)) ?? "")
        }
        tagBox.tag = tag
        flagBox.providerDecider = ("F010", (try? ErrorCatalog.fill(
            code: "F010", values: ["n": path, "task": task, "provider": ref.displayName], isV08: true)) ?? "")

        if task == "Judge" {
            let (_, candidates) = DeciderFrame.splitJudgeBundle(inputs, tags: tags)
            if let index = tags.firstIndex(of: tag), index < candidates.count {
                return Asset(items: candidates[index].items)
            }
            return inputs.first ?? Asset(items: [])
        }
        return inputs.first ?? Asset(items: [])
    }

    /// F004: run the prompt, strict-parse the tag (whole-word, case-insensitive, longest
    /// first); one retry with a stricter ask; then raise rather than guess. Returns the
    /// fired tag and the raw reply (Think's R3 payload).
    ///
    /// `static` (DA-3a): the body reads only its arguments — `ExtractStructuredStage`'s
    /// yes/no gate reuses it as `decide(…, tags=("yes","no"))` without capturing `self`.
    /// (`stageConfig` above is likewise non-`private` for the same in-target reuse reason.)
    static func fireTag(stage: any PipelineStage, prompt: String, tags: [String],
                        rowLabel: String) async throws -> (String, String) {
        func reply(for ask: String) async throws -> String {
            let result = try await stage.run(.text(ask), progress: { _ in })
            if case .text(let s) = result { return s }
            return ""
        }
        let ask = "\(prompt)\n\nAnswer with exactly one of these words, nothing else: \(tags.joined(separator: ", "))"
        var text = try await reply(for: ask)
        if let tag = DeciderFrame.extractTag(from: text, tags: tags) { return (tag, text) }
        let retry = "\(prompt)\n\nAnswer with exactly one word, one of: \(tags.joined(separator: ", ")). Nothing else -- no punctuation, no explanation."
        text = try await reply(for: retry)
        if let tag = DeciderFrame.extractTag(from: text, tags: tags) { return (tag, text) }
        throw FlowError.stageFailure(row: rowLabel,
                                     message: "the model didn't answer with any of the declared tags (\(tags.joined(separator: ", "))) — F004 gave up rather than guess.")
    }

    /// A decider's declared tags: `row.tags` if declared, else the decide clause's edge tags.
    /// `static` (AFM-2) — `deciderPrompt` needs it and reads only its argument. Widened from
    /// `private` for FV-2 (`RSI/DelegateFrameViewBacklog.md` fact 13): the Properties-tab
    /// frame preview needs the same rule for `{tags}`, and re-deriving "row.tags, else the
    /// decide clause's edge tags" in a View would be exactly the second copy §6 warns against.
    static func declaredTags(_ row: Row) -> [String] {
        if let tags = row.tags, !tags.isEmpty { return tags }
        if let edges = row.clause?.edges, !edges.isEmpty { return edges.map(\.tag) }
        return []
    }

    /// Build the `StageConfig` for a model row. For TTS rows the settings' bare token (or
    /// `voice=`) is the voice — matching the Python's `voice = s.get("voice") or
    /// s.first_bare() or "af_heart"` — so `Speak Kokoro 82M; af_heart` uses `af_heart`.
    /// For ASR rows the settings' `lang=` becomes the language — the Python's
    /// `lang = s.get("lang")` — but **defaulted to "en"**: the app's `MLXAudioSTT` has no real
    /// auto-detection, and a `nil` language makes a weak model (e.g. Whisper Small) loop
    /// ("mother mother mother…"). The standalone run sheet already defaults to "en" for the
    /// same reason; this makes the flow behave identically. The default is a deliberate
    /// divergence from the Python (which leaves `language` unset and lets its own `mlx_whisper`
    /// detect) — recorded, not silent.
    /// For diffusion rows (CFM-R16-1) the settings' `seed`/`width`/`height`/`steps` become
    /// the config. The `{item}`/`{index}` substitution (an enclosing `<each>`) and the
    /// `_with_seed` derivation (`CachingExecutor`) have **already** run by the time dispatch
    /// reaches here, so `seed` is a concrete number when the row is stochastic — the stage
    /// sees exactly what the row settled on, never the `seed=auto`/`{item}` token.
    /// Internal (not `private`) so the settings→voice/language/seed mapping is unit-testable.
    ///
    /// MP7-W: `model` is the row's resolved catalog entry. For a FLUX.2 Klein row the manifest's settings this build cannot honour (`guidance` off its default, `negative`,
    /// `lora`, `controlnet`, `preview`, `quantize` outside 4/8) are refused by name here, never dropped, and a valid `quantize` rides on the config. Other diffusion rows are untouched.
    func stageConfig(for desc: TaskDescriptor, row: Row, path: String = "?", model: ModelEntry? = nil) throws -> StageConfig {
        let settings = FlowSettings(row.settings)
        if desc.refName == "engines.tts.speak" {
            if model?.hfModelId == VoxCPM2Checkpoint.repository {
                if let given = AudioRowSettings.firstGiven(row.settings) {
                    throw FlowError.invalidSettings(row: path, setting: given, detail: "VoxCPM2 uses its default synthesis settings.")
                }
                return StageConfig(flowTask: "Speak")
            }
            if model?.hfModelId == OmniVoiceCheckpoint.repository { return try OmniVoiceRow.config(row.settings, path: path) }
            let voice = settings.value(for: "voice") ?? settings.firstBare()
            let speed = Float(settings.value(for: "speed") ?? "") ?? Self.defaultSpeakSpeed
            // BS-6 (owner rulings R6 + R7, 2026-11-04): `seed=` and `trim_silence=` are declared by Kokoro's curated manifest and used
            // to be dropped here. Now carried to the stage, which honours them (`KokoroEngine`); a value that cannot be read is
            // refused by name, never ignored. `seed=auto` (a stochastic row `CachingExecutor` has not made concrete yet) means unset.
            var seed: UInt64?
            if let raw = settings.value(for: "seed")?.trimmingCharacters(in: .whitespacesAndNewlines), raw.lowercased() != "auto" {
                guard let value = UInt64(raw) else {
                    throw FlowError.invalidSettings(row: path, setting: "seed",
                                                    detail: "must be a whole number from 0 to 4294967295 — e.g. seed=7")
                }
                seed = value
            }
            // SPEC-Q244: the reference `engines/tts.py` never reads `trim_silence` although the manifest declares it (default true); unset stays "no trim".
            var trimSilence: Bool?
            if let raw = settings.value(for: "trim_silence")?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                switch raw {
                case "true": trimSilence = true
                case "false": trimSilence = false
                default:
                    throw FlowError.invalidSettings(row: path, setting: "trim_silence",
                                                    detail: "must be true or false — e.g. trim_silence=true")
                }
            }
            return StageConfig(voice: voice, speed: speed, seed: seed, flowTask: "Speak", trimSilence: trimSilence)
        }
        if desc.refName == "engines.asr.transcribe" {
            let language = settings.value(for: "lang") ?? Self.defaultTranscribeLanguage
            return StageConfig(language: language, flowTask: "Transcribe")
        }
        if desc.refName == "engines.diarize.identify_speakers" || desc.refName == "engines.audio_clean.clean_audio" || FileRows.run[desc.refName] != nil || [DetectObjectsRow.refName, "engines.matte.remove_background", "engines.colorize.colorize_image", "engines.denoise.denoise_photo", "engines.dewarp.flatten_page"].contains(desc.refName) {
            // SPEC-Q238 / SPEC-Q239 (owner ruling R1): neither row takes a setting in v1; the model is named on the row. Any setting is
            // refused by name (the CFM-R16-1 lesson), never ignored. The validator's E723 / E724 says the same statically.
            if let given = AudioRowSettings.firstGiven(row.settings) {
                throw FlowSettingRefusal(description:
                    "\(desc.name) doesn't take settings -- the model is named on the row and v1 has nothing else to set; remove \(given).")
            }
            return .default
        }
        if desc.refName == "engines.triposplat.reconstruct" {
            if let given = AudioRowSettings.firstGiven(row.settings) {
                throw FlowSettingRefusal(description: "Reconstruct Splat uses the installed model defaults. Remove " + given + ".")
            }
            return .default
        }
        if desc.refName == "engines.diffusion.estimate_depth" {
            // MC3-8 (issue #6, owner decision 7): the Estimate Depth row takes no settings. A `seed=`,
            // `steps=`, `width=`, `height=`, `scale=` or `quantize=` on it is refused **by name**, never
            // silently ignored (the CFM-R16-1 lesson). `DepthAnythingStage` has no knob for any of them.
            let refusedNames = ["seed", "steps", "width", "height", "scale", "quantize"]
            if let setting = refusedNames.first(where: { settings.value(for: $0) != nil }) {
                throw FlowSettingRefusal(description:
                    "Estimate Depth can't use a \(setting)= setting; remove it — Depth Anything V2 Small takes no settings.")
            }
            return .default
        }
        if desc.refName.hasPrefix("engines.diffusion.") {
            let number = { (key: String) -> String? in
                settings.value(for: key)?.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            // BG-2 (`RSI/DelegateBasicImageFlowsBacklog.md`): the `scale=` factor the
            // `seedvr2-3b.json` manifest declares as `number`, `min: 1`, `max: 4`,
            // `default: 2.0`. It used to be dropped on the floor — `SeedVR2SDK.makeStage`
            // hardcoded `scale: 2` — so flow 64's `scale=2.0` worked by coincidence and any
            // `scale=4` would have silently produced 2× output. Two deliberate rules:
            //
            // 1. `2.0` → `2` must work (flow 64 writes the float form), so parse as `Double`
            //    and accept only integral values — `1.5` is a typo or a misunderstanding of a
            //    factor that the stage models as an `Int`, and rounding it silently would be
            //    the CFM-R16-1 mistake in miniature.
            // 2. Out-of-range is an error, never a clamp: the manifest's 1…4 is the contract,
            //    and a clamp would hand back a wrong-sized image with a green tick.
            var scale: Int?
            if let raw = number("scale") {
                // Range is checked **on the `Double`**, before any `Int` conversion: `Int(1e30)`
                // traps, and a flow row is untrusted text (a `.cat` is shareable). The
                // integrality test comes first so `2.0` is accepted, then the range.
                guard let value = Double(raw), value.rounded() == value,
                      (1.0...4.0).contains(value) else {
                    throw FlowError.invalidSettings(
                        row: path, setting: "scale",
                        detail: "must be a whole number from 1 to 4 — e.g. scale=2")
                }
                scale = Int(value)
            }
            // MP7-W: no row label in the sentence; the interpreter wraps a thrown row error as "Row N failed: ...".
            // MC5-W (SPEC-Q251): an ACE-Step row honours `seed` and `steps` (1...20) only. Everything else the registry stage could be handed is refused by name here,
            // including `duration` and `lyrics`, which no `StageConfig` field carries (a flow row is a fixed 30 s, instrumental).
            if let model, AceStepSDK.claimsAceStep(model) {
                if let setting = ["duration", "lyrics", "width", "height", "scale", "quantize"].first(where: { number($0) != nil }) {
                    throw FlowSettingRefusal(description:
                        "ACE-Step 1.5 can't use a \(setting)= setting on a flow row yet; remove it — a flow row makes a fixed 30 s instrumental, and only seed= and steps= (1 to 20) apply.")
                }
                if let raw = number("steps"), Int(raw).map({ AceStepRunSettings.stepsRange.contains($0) }) != true {
                    throw FlowError.invalidSettings(row: path, setting: "steps", detail: "must be a whole number from 1 to 20 — e.g. steps=8")
                }
            }
            var quantize: Int?
            if let model, Flux2KleinBooking.isKlein(model) {
                if let sentence = Flux2KleinSDK.refusal(forRowSetting: { number($0) }, rowLabel: "") {
                    throw FlowSettingRefusal(description: sentence)
                }
                quantize = number("quantize").flatMap(Int.init)
            }
            return StageConfig(
                seed: number("seed").flatMap(UInt64.init),
                width: number("width").flatMap(Int.init),
                height: number("height").flatMap(Int.init),
                steps: number("steps").flatMap(Int.init),
                scale: scale,
                flowTask: desc.refName == PhotoEditRow.refName ? desc.name : nil,
                quantize: quantize,
                strength: desc.refName == PhotoEditRow.refName ? try PhotoEditRow.strength(settings, task: desc.name, path: path) : nil
            )
        }
        if desc.refName.hasPrefix("engines.rerank.") {
            // `query=` first, else the settings' first bare token — the same fallback
            // `firstBare()` already gives the diffusion prompt above. A row with neither
            // must fail loudly: MoC-3-2 (RSI/DelegateMoCBacklog.md), the CFM-R16-1 lesson
            // applied here — a wrong output nobody notices is worse than an error.
            guard let query = settings.value(for: "query") ?? settings.firstBare() else {
                throw FlowError.missingRerankQuery(row: path)
            }
            // MoC-FIX-2: `query="line one\nline two"` unescapes to a real newline
            // (`FlowSettings.unquote` processes `\n` inside quoted values — verified this
            // applies here too, not just in Swift: the Python `_settings.py::_unquote` does
            // the identical `\\n` → `\n` replacement). `RerankSDK.makeStage`'s stage packs
            // `"\(query)\n\(candidate)"` and splits on the first newline to recover the two
            // halves — a query containing one would silently steal the first line of the
            // first candidate. Refuse it here, at the seam, rather than let it corrupt
            // scores with no error and no crash.
            guard !query.contains("\n") else {
                throw FlowError.invalidSettings(
                    row: path, setting: "query",
                    detail: "can't contain a newline — it's packed with the candidate text on one line internally")
            }
            let topK = settings.value(for: "top_k")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .flatMap(Int.init)
            // SPEC-Q267: `prefix` traps on a negative count. A non-integer stays ignored (`nil`, keep all); `0` keeps nothing.
            if let topK, topK < 0 {
                throw FlowError.invalidSettings(row: path, setting: "top_k", detail: "can't be negative: use 0 or more")
            }
            return StageConfig(query: query, topK: topK)
        }
        if desc.refName == "engines.llm.generate" {
            return try llmRunConfig(.default, model: row.model, rowSettings: row.settings, path: path)
        }
        if desc.refName.hasPrefix("engines.vlm.") {
            // OCP-2-1 (`RSI/DelegateOCRPromptBacklog.md` §4), ported from
            // `catflow-mlx/src/catflow/engines/vlm.py:68-100`: `describe_image` uses
            // `s.first_bare() or "Describe this image."` and model-routed `ocr` uses
            // `s.first_bare() or "Extract all text from this image, verbatim."`. Passing the
            // bare token (or `nil`) is the whole fix — a `Describe Image` row's quoted
            // instruction never reached the model before. `nil` means **the SDK's own
            // default applies** (`VLMSDK.defaultPrompt` / `OCRSDK.ocrPrompt` / a PaddleOCR-VL
            // mode) — never a literal here. For a `.modes` model the token is a recognition
            // mode; `runModel` drops an out-of-set value to `nil` before the stage (OCP-2-3).
            // `lang=` folding (the Python's ` The text is in {lang}.` suffix on `ocr`) is out
            // of scope — a known remaining divergence, recorded in journal `2026-233`.
            return StageConfig(prompt: settings.firstBare())
        }
        if desc.refName == "engines.trellis2.reconstruct" {
            return try Self.meshStageConfig(settings, row: row, path: path)
        }
        return .default
    }

    /// SET-1 — apply the row's serving-manifest `engines.llm.*` settings schema to `base`:
    /// a row's bound `max_tokens=` / `temperature=`, else the manifest's declared defaults,
    /// over `StageConfig`'s hardcoded fallback (Registry §3, `catflow-mlx` `catalog/registry.py`
    /// + `engines/real.py::_resolve_for_run` — RA-04: "a framed row must receive its manifest's
    /// sampler defaults").
    ///
    /// **Framed generation rows' prose will change:** a manifest's `temperature: 0.3` replaces
    /// `StageConfig`'s 0.7 on every row naming that model (Qwen3 8B) — less varied, more
    /// repeatable, aligned with the reference (owner-approved 2026-09-10, journal `2026-251`).
    ///
    /// No model / no manifest / a `settings: {}` manifest → `base` unchanged (SPEC-Q76).
    /// Scope is `engines.llm.*` generation only: the decider gate and Extract Structured /
    /// Text to Table keep their task pins (`makeExtractionStage`, `runDecider`), never reached
    /// from here.
    func llmRunConfig(_ base: StageConfig, model display: String?, rowSettings: String?,
                      path: String) throws -> StageConfig {
        guard let display,
              let entry = CatalogBridge.entry(for: display),
              let manifest = CuratedManifest.load(manifestFile: entry.manifestFile),
              !manifest.settings.isEmpty else { return base }
        let resolved = try manifest.resolveEngineSettings(rowSettings, rowLabel: path)
        var config = base
        if let raw = resolved["max_tokens"], let value = Double(raw), value >= 1 {
            config.maxTokens = Int(value)
        }
        if let raw = resolved["temp"], let value = Float(raw) {
            config.temperature = value
        }
        return config
    }

    /// OCP-2-3 (RULED 2026-09-08: **validator warns, runtime ignores**). For a `.modes` model
    /// an out-of-set `prompt` (a recognition mode that isn't one of the model's) is dropped to
    /// `nil` so the SDK's own default applies. The SDK stays strict — `PaddleOCRSDK.makeStage`
    /// still throws `StageError.unsupportedSetting`, which the Run UI's picker can never
    /// trigger — so the leniency lives here, at the flow boundary the ruling is about. A
    /// `.freeText` / `.none` model's prompt is untouched (a `.none` model ignores it in its
    /// own `makeStage`; the row inspector warns that it is stranded).
    func sanitizedPrompt(_ config: StageConfig, for model: ModelEntry) async -> StageConfig {
        guard case let .modes(values, _) = await promptSupport(model),
              let prompt = config.prompt, !prompt.isEmpty, !values.contains(prompt)
        else { return config }
        var sanitized = config
        sanitized.prompt = nil
        return sanitized
    }

    /// SPEC-Q252 / PF-9 — resolve a `Redact` row's `only=` through the curated manifest (the settings authority) and
    /// map the eight writable names to `PrivacyFilterCategory`. Returns `nil` for "all eight" (decision 7's default).
    ///
    /// Unknown **keys** are refused by `CuratedManifest.resolveEngineSettings` (which names the model and the keys it
    /// takes); an unknown **category** is refused here by name. Never silently drops a value — a redaction that
    /// quietly covers fewer categories than the row asked for is the CFM-R16-1 failure mode.
    func redactCategories(for row: Row, path: String) throws -> Set<PrivacyFilterCategory>? {
        let rowLabel = "Redact row \(path)"
        guard let display = row.model, let bridge = CatalogBridge.entry(for: display),
              let manifest = CuratedManifest.load(manifestFile: bridge.manifestFile) else {
            throw FlowSettingRefusal(description:
                "\(rowLabel)'s model has no settings manifest in the app bundle — reinstall this build.")
        }
        let resolved = try manifest.resolveEngineSettings(row.settings, rowLabel: rowLabel)
        guard let raw = resolved["only"] else { return nil }
        var categories: Set<PrivacyFilterCategory> = []
        for token in raw.split(separator: ",", omittingEmptySubsequences: false) {
            let name = token.trimmingCharacters(in: .whitespaces).lowercased()
            guard let category = PrivacyFilterCategory(rawValue: name) else {
                let readable = name.isEmpty ? "an empty value" : "\"\(name)\""
                throw FlowSettingRefusal(description:
                    "\(rowLabel) doesn't know the category \(readable) — use a comma-separated subset of "
                        + "person, email, phone, url, address, date, account and secret.")
            }
            categories.insert(category)
        }
        return categories
    }

    private func persist(_ media: Media, rowLabel: String) throws -> Asset {
        switch media {
        case .text(let s):
            return Asset(items: [Item(kind: .text, value: s, path: nil, sourceText: nil)])
        case .audio(let buffer):
            let fm = FileManager.default
            try? fm.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
            let url = blobDirectory.appendingPathComponent("\(rowLabel).\(UUID().uuidString).wav")
            try AudioWriter.writeWAV(buffer, to: url)
            return Asset(items: [Item(kind: .audio, value: nil, path: url, sourceText: nil)])
        case .image(let image):
            let fm = FileManager.default
            try? fm.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
            let url = blobDirectory.appendingPathComponent("\(rowLabel).\(UUID().uuidString).png")
            guard let data = PNGEncoder.pngData(from: image.cgImage) else {
                throw FlowError.writeFailed(row: rowLabel, path: url.lastPathComponent)
            }
            try data.write(to: url)
            return Asset(items: [Item(kind: .image, value: nil, path: url, sourceText: nil)])
        case .splat(let data):
            try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
            let url = blobDirectory.appendingPathComponent(UUID().uuidString + ".splat")
            try data.write(to: url, options: .atomic)
            return Asset(items: [Item(kind: .file, value: nil, path: url, sourceText: nil)])
        case .mesh(let data):
            try FileManager.default.createDirectory(at: blobDirectory, withIntermediateDirectories: true)
            let url = blobDirectory.appendingPathComponent(UUID().uuidString + ".glb")
            try data.write(to: url, options: .atomic)
            return Asset(items: [Item(kind: .file, value: nil, path: url, sourceText: nil)])
        case .embedding:
            throw FlowError.unsupportedKind(row: rowLabel, kind: .vector)
        }
    }
}

/// MP7-W: a setting a model's stage cannot honour, refused with a full sentence. `String(describing:)` is how the flow interpreter reports a row failure, so the description
/// is the sentence ("Row 3 failed: FLUX.2 Klein 4B can't use a negative prompt in this build; remove the negative setting.").
nonisolated struct FlowSettingRefusal: Error, CustomStringConvertible, Equatable {
    let description: String
}

// MARK: - AS-3: the keys each model path reads, in *Add a setting…* menu order (read through `RowSettingKeys`)

nonisolated extension RealExecutor {
    /// `Speak` in `stageConfig`: `voice` RealExecutor.swift:1337, `speed` :1338, `trim_silence` :1352, `seed` :1343.
    static let speakSettingKeys = ["voice", "speed", "trim_silence", "seed"]
    /// `Transcribe` in `stageConfig`: `lang` RealExecutor.swift:1364. No curated manifest declares it.
    static let transcribeSettingKeys = ["lang"]
    /// Every `engines.diffusion.*` row in `stageConfig`: `seed` RealExecutor.swift:1436, `width` :1437, `height` :1438,
    /// `steps` :1439, `scale` :1404.
    static let diffusionSettingKeys = ["seed", "width", "height", "steps", "scale"]
    /// `quantize` is read for a FLUX.2 Klein row only (RealExecutor.swift:1433).
    static let kleinSettingKeys = ["quantize"]
    /// `strength` is read for an `Edit Image` row only (`PhotoEditRow.strength`).
    static let editImageSettingKeys = ["strength"]
    /// `Rerank` in `stageConfig`: `query` RealExecutor.swift:1449, `top_k` :1465. Read from the row, not from a manifest.
    static let rerankSettingKeys = ["query", "top_k"]
    /// The engine argument names (a manifest setting's `maps_to`) `llmRunConfig` reads: `max_tokens`
    /// RealExecutor.swift:1512, `temp` :1515.
    static let llmRunConfigReads = ["max_tokens", "temp"]
    /// The engine argument name `providerMaxTokens` reads: RealExecutor.swift:1191.
    static let providerMaxTokensReads = ["max_tokens"]
}

// MARK: - SH-4: the defaults a row has when it sets nothing (owner ruling SH-Q10)

nonisolated extension RealExecutor {
    /// `Speak` without a readable `speed`.
    static let defaultSpeakSpeed: Float = 1.0
    /// `Transcribe` without `lang`.
    static let defaultTranscribeLanguage = "en"
    /// A provider row whose resolved settings hold no whole-number `max_tokens`.
    static let fallbackProviderMaxTokens = 512
}

// MARK: - AM-W: Reconstruct Mesh (TRELLIS.2)

nonisolated extension RealExecutor {
    /// AM-W (TRELLIS.2, SPEC-Q271): `Reconstruct Mesh` reads `seed=`, `texture_size=` and `face_target=` (its manifest's three keys)
    /// and refuses every other setting by name. An unreadable or out-of-range value is refused, never clamped.
    /// `seed=auto` (a row `CachingExecutor` has not made concrete yet) means unset.
    static func meshStageConfig(_ settings: FlowSettings, row: Row, path: String) throws -> StageConfig {
        if let bare = settings.firstBare() {
            throw FlowSettingRefusal(description: "Reconstruct Mesh can't use `\(bare)`; remove it. It takes seed=, "
                + "texture_size= and face_target= only.")
        }
        if let key = settings.orderedKeys.first(where: { !meshSettingKeys.contains($0) }) {
            throw FlowSettingRefusal(description: "Reconstruct Mesh can't use `\(key)=`; remove it. It takes seed=, "
                + "texture_size= and face_target= only.")
        }
        var config = StageConfig()
        if let raw = settings.value(for: "seed")?.trimmingCharacters(in: .whitespaces), raw.lowercased() != "auto" {
            guard let seed = UInt64(raw), seed <= UInt64(UInt32.max) else {
                throw FlowError.invalidSettings(row: path, setting: "seed",
                                                detail: "must be a whole number from 0 to 4294967295 — e.g. seed=7")
            }
            config.seed = seed
        }
        if let raw = settings.value(for: "texture_size")?.trimmingCharacters(in: .whitespaces) {
            guard let size = Int(raw), Trellis2Engine.Settings.textureSizes.contains(size), size.nonzeroBitCount == 1 else {
                throw FlowError.invalidSettings(row: path, setting: "texture_size",
                                                detail: "must be 256, 512, 1024 or 2048 — e.g. texture_size=1024")
            }
            config.meshTextureSize = size
        }
        if let raw = settings.value(for: "face_target")?.trimmingCharacters(in: .whitespaces) {
            guard let faces = Int(raw), Trellis2Engine.Settings.faceTargets.contains(faces) else {
                throw FlowError.invalidSettings(row: path, setting: "face_target",
                                                detail: "must be a whole number from 10000 to 500000 — e.g. face_target=200000")
            }
            config.meshFaceTarget = faces
        }
        return config
    }

    static let meshSettingKeys = ["seed", "texture_size", "face_target"]
}
