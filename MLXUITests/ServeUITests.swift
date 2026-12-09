import Testing
import Foundation
@testable import MLXUIKit

// S1-5 — the Local Server UI's logic: gate-driven policy (pure), the controller's
// toggle → settings → server intent, the Connect snippets.

private let sampleModel = "mlx-community/Qwen3-4B-4bit"

private func freshDefaults() -> UserDefaults {
    UserDefaults(suiteName: "serve-ui-tests-\(UUID().uuidString)")!
}

@MainActor
private func environment() -> ServeEnvironment {
    ServeEnvironment(
        servedModelIDs: { [sampleModel] },
        installed: { InstalledModelIndex(entries: []) },
        appleFoundationReadiness: { nil },
        created: 1)
}

/// An index with these HF ids installed as chat models.
private func installedIndex(_ ids: [String]) -> InstalledModelIndex {
    InstalledModelIndex(entries: ids.map { .init(id: $0, hfModelId: $0, kind: .llm, ramGB: 4, downloadSizeGB: 2.67) })
}

/// Since S1-5d the controller counts *reachable* models (served AND installed), so the helper's
/// default Mac has the ids these tests serve installed, and AFM ready.
@MainActor
private func makeController(listenPort: UInt16 = 0, served: Set<String> = [], defaults: UserDefaults = freshDefaults(),
                            installed: @escaping () -> InstalledModelIndex = {
                                installedIndex([sampleModel, "b", "mlx-community/other"])
                            },
                            catalogLoaded: @escaping () -> Bool = { true },
                            evict: @escaping (String) async -> Void = { _ in }) -> LocalServerController {
    let server = LocalServer(settings: ServeSettings(servedModelIDs: served), defaults: nil,
                             listenPort: listenPort, environment: environment())
    return LocalServerController(server: server, defaults: defaults, installed: installed,
                                 appleFoundation: { .ready }, catalogLoaded: catalogLoaded, evict: evict)
}

private actor Evicted {
    private(set) var ids: [String] = []
    func add(_ id: String) { ids.append(id) }
}

// MARK: - Pure policy

@MainActor
struct LocalServerPolicyTests {
    @Test func servingAModelStartsAStoppedServerAndUnservingTheLastStopsIt() {
        let go = { (served: Int, status: LocalServer.Status) in
            LocalServerPolicy.action(gateAvailable: true, enabled: true, servedCount: served, status: status)
        }
        #expect(go(1, .stopped) == .start)
        #expect(go(1, .failed(reason: "port in use")) == .start)        // a retry
        #expect(go(2, .running(port: 1212)) == .none)
        #expect(go(1, .starting) == .none)
        #expect(go(0, .running(port: 1212)) == .stop)                   // un-served the last one
        #expect(go(0, .stopped) == .none)
    }

    @Test func switchingTheServerOffStopsItEvenWithModelsServed() {
        #expect(LocalServerPolicy.action(gateAvailable: true, enabled: false, servedCount: 3, status: .running(port: 1212)) == .stop)
        #expect(LocalServerPolicy.action(gateAvailable: true, enabled: false, servedCount: 3, status: .stopped) == .none)
    }

    @Test func aClosedGateNeverStartsAndStopsAnythingRunning() {
        #expect(LocalServerPolicy.action(gateAvailable: false, enabled: true, servedCount: 5, status: .stopped) == .none)
        #expect(LocalServerPolicy.action(gateAvailable: false, enabled: true, servedCount: 5, status: .running(port: 1212)) == .stop)
    }

    @Test func autoStartNeedsTheGateTheSwitchAndServedModels() {
        #expect(LocalServerPolicy.shouldAutoStart(gateAvailable: true, enabled: true, servedCount: 1))
        #expect(!LocalServerPolicy.shouldAutoStart(gateAvailable: false, enabled: true, servedCount: 1))   // hidden: skipped
        #expect(!LocalServerPolicy.shouldAutoStart(gateAvailable: true, enabled: false, servedCount: 1))
        #expect(!LocalServerPolicy.shouldAutoStart(gateAvailable: true, enabled: true, servedCount: 0))
    }

    @Test(arguments: [
        (true, LocalServer.Status.running(port: 1212), false),   // serving: stay running
        (true, LocalServer.Status.starting, false),
        (true, LocalServer.Status.stopped, true),                // not serving: quit as before
        (true, LocalServer.Status.failed(reason: "x"), true),
        (false, LocalServer.Status.running(port: 1212), true),   // hidden: always quit as before
        (false, LocalServer.Status.stopped, true),
    ])
    func theTerminateDecisionIsAPureFunctionOfGateAndStatus(gate: Bool, status: LocalServer.Status, terminates: Bool) {
        #expect(LocalServerPolicy.shouldTerminateAfterLastWindowClosed(gateAvailable: gate, status: status) == terminates)
    }

    @Test func theLocalServerPaneFollowsTheGateAndOnlyTheGate() {
        let hidden = LocalServerPolicy.visibleSettingsPanes(gateAvailable: false, hideProvidersPrivacy: false, chatAvailable: false)
        #expect(hidden == [.models, .providers, .agentTools, .privacy])                       // today's four
        let shown = LocalServerPolicy.visibleSettingsPanes(gateAvailable: true, hideProvidersPrivacy: false, chatAvailable: false)
        #expect(shown == [.models, .providers, .agentTools, .privacy, .localServer])          // a fifth
        // R12: not behind hideProvidersPrivacy.
        let providersHidden = LocalServerPolicy.visibleSettingsPanes(gateAvailable: true, hideProvidersPrivacy: true, chatAvailable: false)
        #expect(providersHidden == [.models, .agentTools, .localServer])
        #expect(LocalServerPolicy.visibleSettingsPanes(gateAvailable: false, hideProvidersPrivacy: true, chatAvailable: false) == [.models, .agentTools])
    }

    @Test func theChatPaneFollowsTheChatGateAndIsLast() {   // CP-5
        let withChat = LocalServerPolicy.visibleSettingsPanes(gateAvailable: false, hideProvidersPrivacy: false, chatAvailable: true)
        #expect(withChat == [.models, .providers, .agentTools, .privacy, .chat])
        let all = LocalServerPolicy.visibleSettingsPanes(gateAvailable: true, hideProvidersPrivacy: false, chatAvailable: true)
        #expect(all == [.models, .providers, .agentTools, .privacy, .localServer, .chat])
        #expect(LocalServerPolicy.visibleSettingsPanes(gateAvailable: true, hideProvidersPrivacy: true, chatAvailable: true) == [.models, .agentTools, .localServer, .chat])
        #expect(!LocalServerPolicy.visibleSettingsPanes(gateAvailable: true, hideProvidersPrivacy: false, chatAvailable: false).contains(.chat))
        #expect(LocalServerPolicy.resolvedPane(.chat, visible: [.models, .agentTools]) == .models)
    }

    @Test func aStalePaneSelectionLandsOnModels() {
        let hidden = LocalServerPolicy.visibleSettingsPanes(gateAvailable: false, hideProvidersPrivacy: false, chatAvailable: false)
        #expect(LocalServerPolicy.resolvedPane(.localServer, visible: hidden) == .models)
        #expect(LocalServerPolicy.resolvedPane(.privacy, visible: hidden) == .privacy)
    }

    @Test func theStatusSentences() {
        func s(_ status: LocalServer.Status, _ n: Int, _ enabled: Bool = true) -> String {
            LocalServerPolicy.statusSentence(status: status, servedCount: n, enabled: enabled)
        }
        #expect(s(.running(port: 1212), 2) == "Serving 2 models at 127.0.0.1:1212")
        #expect(s(.running(port: 1212), 1) == "Serving 1 model at 127.0.0.1:1212")
        #expect(s(.failed(reason: "Port 1212 is already in use."), 1) == "Port 1212 is already in use.")
        #expect(s(.stopped, 0) == "Not serving — turn on Serve for a model to start.")
        #expect(s(.stopped, 2, false) == "The server is off.")
        #expect(s(.starting, 1) == "Starting…")
    }
}

// MARK: - Controller

@Suite(.serialized)
@MainActor
struct LocalServerControllerTests {
    @Test func theFirstServeEverStartsTheServerAndOpensConnectOnce() async throws {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let defaults = freshDefaults()
        let controller = makeController(defaults: defaults)
        defer { Task { await controller.server.stop() } }

        await controller.setServed(sampleModel, true)
        guard case .running = controller.server.status else { Issue.record("not running: \(controller.server.status)"); return }
        #expect(controller.isServing(sampleModel))
        #expect(controller.showConnect && controller.connectModelID == sampleModel)
        #expect(defaults.bool(forKey: "localServerConnectShown"))                  // the first-run flag persisted

        controller.showConnect = false
        await controller.setServed("mlx-community/other", true)                    // a second serve: no sheet
        #expect(!controller.showConnect)

        let relaunched = LocalServerController(server: LocalServer(settings: ServeSettings(), defaults: nil, listenPort: 0,
                                                                   environment: environment()), defaults: defaults)
        #expect(relaunched.hasShownConnect)                                         // the flag survives a relaunch
    }

    @Test func unservingTheLastModelStopsTheServer() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController()
        await controller.setServed(sampleModel, true)
        await controller.setServed("b", true)
        await controller.setServed(sampleModel, false)
        #expect(controller.isRunning)                                              // one still served
        await controller.setServed("b", false)
        #expect(controller.server.status == .stopped)
        #expect(controller.servedIDs.isEmpty)
    }

    @Test func withTheGateClosedNothingChangesAndNothingStarts() async {
        LocalServerGate.overrideForTesting = false
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController()
        await controller.setServed(sampleModel, true)
        #expect(!controller.isServing(sampleModel))
        #expect(controller.server.status == .stopped)
        #expect(!controller.showConnect)
        controller.presentConnect(for: sampleModel)
        #expect(!controller.showConnect)
    }

    @Test func autoStartResumesWhenModelsWereLeftServedAndIsSkippedWhenHidden() async {
        let controller = makeController(served: [sampleModel])
        LocalServerGate.overrideForTesting = false
        await controller.autoStart()
        #expect(controller.server.status == .stopped)                              // hidden: skipped

        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        defer { Task { await controller.server.stop() } }
        await controller.autoStart()
        #expect(controller.isRunning)
    }

    @Test func autoStartDoesNothingWithNothingServedOrWhenSwitchedOff() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let empty = makeController()
        await empty.autoStart()
        #expect(empty.server.status == .stopped)

        let off = makeController(served: [sampleModel])
        await off.setServerEnabled(false)
        await off.autoStart()
        #expect(off.server.status == .stopped)
        #expect(!off.enabled)
    }

    @Test func switchingOffKeepsTheListAndSwitchingOnResumes() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: [sampleModel])
        defer { Task { await controller.server.stop() } }
        await controller.setServerEnabled(true)
        #expect(controller.isRunning)
        await controller.setServerEnabled(false)
        #expect(controller.server.status == .stopped)
        #expect(controller.servedIDs == [sampleModel])                             // the list is kept
        await controller.setServerEnabled(true)
        #expect(controller.isRunning)
    }

    @Test func aPortInUseIsAClearFailureAndTheNextServeRetries() async throws {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let first = makeController()
        await first.setServed(sampleModel, true)
        defer { Task { await first.server.stop() } }
        guard case .running(let taken) = first.server.status else { Issue.record("first not running"); return }

        let second = makeController(listenPort: taken)
        defer { Task { await second.server.stop() } }
        await second.setServed(sampleModel, true)
        guard case .failed(let reason) = second.server.status else { Issue.record("expected failure: \(second.server.status)"); return }
        #expect(reason.contains("\(taken)"))                                       // names the port
        #expect(second.statusSentence == reason)

        await first.server.stop()                                                  // the port frees up…
        await second.setServed("again", true)                                      // …and the next change retries
        #expect(second.isRunning)
    }

    @Test func aNewPortIsSavedAndClampedAndARunningServerRestarts() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: [sampleModel])
        defer { Task { await controller.server.stop() } }
        await controller.setServerEnabled(true)
        await controller.setPort(80)
        #expect(controller.server.settings.port == 1024)                           // clamped (S1-2 bounds)
        #expect(controller.isRunning)                                              // restarted (port override keeps it free)
    }
}

// MARK: - Connect snippets

struct ConnectSnippetsTests {
    @Test func theBaseURLIsTheIPv4Form() {
        #expect(ConnectSnippets.baseURL(port: 1212) == "http://127.0.0.1:1212/v1")
    }

    @Test func everyHarnessCarriesTheBaseURLOrPortAndTheModel() {
        for harness in ConnectSnippets.Harness.allCases {
            let text = ConnectSnippets.text(for: harness, port: 4321, modelID: sampleModel)
            #expect(text.contains(sampleModel), "\(harness)")
            #expect(text.contains("4321"), "\(harness)")
        }
    }

    @Test func curlStreamsAndPointsAtChatCompletions() {
        let text = ConnectSnippets.text(for: .curl, port: 1212, modelID: sampleModel)
        #expect(text.hasPrefix("curl -N http://127.0.0.1:1212/v1/chat/completions"))
        #expect(text.contains(#""stream": true"#))
    }

    @Test func openCodeIsAnOpenAICompatibleProviderWithABaseURLUnderOptions() throws {
        let text = ConnectSnippets.text(for: .openCode, port: 1212, modelID: sampleModel)
        let object = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])   // valid JSON
        let provider = try #require((object["provider"] as? [String: Any])?["mlxui"] as? [String: Any])
        #expect(provider["npm"] as? String == "@ai-sdk/openai-compatible")
        #expect((provider["options"] as? [String: Any])?["baseURL"] as? String == "http://127.0.0.1:1212/v1")
        #expect((provider["models"] as? [String: Any])?[sampleModel] != nil)
    }

    @Test func xcodeIsTheLocallyHostedPortRecipe() {
        let text = ConnectSnippets.text(for: .xcode, port: 1212, modelID: sampleModel)
        #expect(text.contains("Intelligence") && text.contains("Locally Hosted") && text.contains("Port to 1212"))
    }

    @Test func pythonUsesTheOpenAIClientWithABaseURL() {
        let text = ConnectSnippets.text(for: .python, port: 1212, modelID: sampleModel)
        #expect(text.contains(#"OpenAI(base_url="http://127.0.0.1:1212/v1", api_key="unused")"#))
    }

    @Test func aModelIDWithQuotesIsEscaped() throws {
        let text = ConnectSnippets.text(for: .openCode, port: 1212, modelID: #"we"ird\id"#)
        #expect(try JSONSerialization.jsonObject(with: Data(text.utf8)) is [String: Any])
    }

    @Test func contextLengthComesFromTheConfigAndFallsBackHonestly() {
        func length(_ json: String?) -> Int? { ConnectSnippets.contextLength(configJSON: json.map { Data($0.utf8) }) }
        #expect(length(#"{"max_position_embeddings": 40960}"#) == 40960)
        #expect(length(#"{"text_config": {"max_position_embeddings": 131072}}"#) == 131072)
        #expect(length(#"{"hidden_size": 8}"#) == nil)
        #expect(length(nil) == nil)
        // R51: the sheet shows the context length as a plain fact and nothing after it.
        #expect(ConnectSnippets.contextLine(contextLength: 40960) == "Context length: 40,960 tokens.")
        #expect(ConnectSnippets.contextLine(contextLength: nil) == "Context length: not stated by this model's config.")
    }

    // MARK: - S2-5: agent snippets

    private func facts(tools: Bool, context: Int? = 40_960,
                       thinking: Bool = false) -> ConnectSnippets.ModelFacts {
        ConnectSnippets.ModelFacts(modelID: sampleModel, supportsTools: tools, contextLength: context,
                                   thinkingAvailable: thinking)
    }

    private func openCodeJSON(_ model: ConnectSnippets.ModelFacts) throws -> [String: Any] {
        let text = ConnectSnippets.text(for: .openCode, port: 1212, model: model)
        let object = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        return object
    }

    private func openCodeModel(_ model: ConnectSnippets.ModelFacts) throws -> [String: Any] {
        let object = try openCodeJSON(model)
        let provider = try #require((object["provider"] as? [String: Any])?["mlxui"] as? [String: Any])
        return try #require((provider["models"] as? [String: Any])?[sampleModel] as? [String: Any])
    }

    /// A tool-capable model advertises tools, and the limits come straight from the window `/v1/models`
    /// reports and S2-6 enforces.
    @Test func aToolCapableModelGetsToolsAndLimitsFromTheWindow() throws {
        let model = try openCodeModel(facts(tools: true, context: 40_960))
        #expect(model["tool_call"] as? Bool == true)
        let limit = try #require(model["limit"] as? [String: Any])
        #expect(limit["context"] as? Int == 40_960)
        #expect(limit["output"] as? Int == 4_096)                  // R16's default
        // The Continue block carries the same two facts.
        let yaml = ConnectSnippets.text(for: .continueDev, port: 1212, model: facts(tools: true, context: 40_960))
        #expect(yaml.contains("provider: openai"))
        #expect(yaml.contains("      - tool_use"))
        #expect(yaml.contains("      contextLength: 40960"))
    }

    /// A model whose template can't take tools gets S1's plain-chat block: no tools, no limits, no
    /// thinking, in both app snippets. The model id and base URL are still there, so the block works.
    @Test func aModelWithoutToolSupportGetsThePlainBlock() throws {
        let model = try openCodeModel(facts(tools: false, context: 8_192, thinking: false))
        #expect(model["name"] != nil)
        #expect(model["tool_call"] == nil)
        #expect(model["limit"] == nil)
        #expect(model["reasoning"] == nil)
        #expect(model["options"] == nil)

        let yaml = ConnectSnippets.text(for: .continueDev, port: 1212, model: facts(tools: false, context: 8_192))
        #expect(yaml.contains(sampleModel))
        #expect(yaml.contains("http://127.0.0.1:1212/v1"))
        #expect(!yaml.contains("tool_use"))
        #expect(!yaml.contains("contextLength"))
        #expect(!yaml.contains("reasoning_effort"))
    }

    /// R51: the snippet follows the model's **tool capability** (S2-1's table) and its `config.json`'s
    /// window, through the same function the sheet calls; no readiness state is involved.
    @Test func theFactsFollowTheToolTableAndTheConfig() throws {
        func config(_ modelType: String, window: Int?) -> Data {
            let w = window.map { #","max_position_embeddings":\#($0)"# } ?? ""
            return Data(#"{"model_type":"\#(modelType)"\#(w)}"#.utf8)
        }
        let tooled = ServeModelFacts.facts(modelID: sampleModel, configData: config("qwen3", window: 40_960))
        #expect(tooled.supportsTools && tooled.contextLength == 40_960 && tooled.thinkingAvailable)
        let plain = ServeModelFacts.facts(modelID: sampleModel, configData: config("gemma2", window: 8_192))
        #expect(!plain.supportsTools && plain.contextLength == 8_192)
        #expect(ToolCallFormatTable.toolSupport(forModelType: "qwen3").acceptsTools
                && !ToolCallFormatTable.toolSupport(forModelType: "gemma2").acceptsTools)   // the table, not a guess
        // …and the two snippets differ exactly there
        #expect(try openCodeModel(tooled)["tool_call"] as? Bool == true)
        #expect(try openCodeModel(plain)["tool_call"] == nil)
        // a small window does not turn tools off (R51 removed the 32k criterion)
        let small = ServeModelFacts.facts(modelID: sampleModel, configData: config("qwen3", window: 8_192))
        #expect(small.supportsTools)
        #expect(try openCodeModel(small)["tool_call"] as? Bool == true)
    }

    /// The limits are the passed window, not a constant: two windows differ, and an unstated window
    /// says nothing rather than inventing a number (tools are still advertised).
    @Test func theLimitsFollowTheWindowAndAnUnknownWindowIsOmitted() throws {
        let small = try openCodeModel(facts(tools: true, context: 32_768))
        #expect((small["limit"] as? [String: Any])?["context"] as? Int == 32_768)
        let large = try openCodeModel(facts(tools: true, context: 262_144))
        #expect((large["limit"] as? [String: Any])?["context"] as? Int == 262_144)

        let unknown = try openCodeModel(facts(tools: true, context: nil))
        #expect(unknown["tool_call"] as? Bool == true)
        #expect(unknown["limit"] == nil)                      // no invented window
        let yaml = ConnectSnippets.text(for: .continueDev, port: 1212, model: facts(tools: true, context: nil))
        #expect(yaml.contains("tool_use"))
        #expect(!yaml.contains("contextLength"))
    }

    /// Thinking appears only for a family whose template reads `enable_thinking` (S2-3), and **never
    /// as an active request** (S2-5b, R30): the OpenCode block only declares the capability, and
    /// Continue's `reasoning_effort` line is a commented-out suggestion.
    @Test func theThinkingLinesAppearOnlyForThinkingFamiliesAndNeverAsk() throws {
        let thinking = try openCodeModel(facts(tools: true, context: 40_960, thinking: true))
        #expect(thinking["reasoning"] as? Bool == true)          // the capability flag…
        #expect(thinking["options"] == nil)                      // …and no effort is asked for
        let yamlThinking = ConnectSnippets.text(for: .continueDev, port: 1212,
                                                model: facts(tools: true, context: 40_960, thinking: true))
        #expect(yamlThinking.contains("# Uncommenting this turns thinking on for this model:"))
        #expect(yamlThinking.contains(#"#     reasoning_effort: "high""#))

        for model in [try openCodeModel(facts(tools: true, context: 40_960, thinking: false)),
                      try openCodeModel(facts(tools: false, context: 40_960, thinking: true))] {
            #expect(model["reasoning"] == nil)
            #expect(model["options"] == nil)
        }
        let yaml = ConnectSnippets.text(for: .continueDev, port: 1212, model: facts(tools: false, context: 40_960, thinking: true))
        #expect(!yaml.contains("reasoning_effort"))
    }

    /// S2-5b's rule, stated on its own: **no snippet asks for thinking.**
    @Test func noSnippetAsksForThinkingByDefault() throws {
        for tools in [true, false] {
            for thinking in [true, false] {
                let model = try openCodeModel(facts(tools: tools, context: 40_960, thinking: thinking))
                #expect(model["options"] == nil, "tools=\(tools) thinking=\(thinking)")
                let text = ConnectSnippets.text(for: .openCode, port: 1212,
                                                model: facts(tools: tools, context: 40_960, thinking: thinking))
                #expect(!text.contains("reasoningEffort"), "tools=\(tools) thinking=\(thinking)")

                let yaml = ConnectSnippets.text(for: .continueDev, port: 1212,
                                                model: facts(tools: tools, context: 40_960, thinking: thinking))
                for line in yaml.split(separator: "\n") where line.contains("reasoning_effort") {
                    #expect(line.trimmingCharacters(in: .whitespaces).hasPrefix("#"),
                            "tools=\(tools) thinking=\(thinking): \(line)")
                }
            }
        }
    }

    /// Every combination still produces something the harness could load: valid JSON for OpenCode,
    /// and the documented YAML skeleton for Continue.
    @Test func everyCombinationProducesLoadableText() throws {
        for tools in [true, false] {
            for thinking in [true, false] {
                for context in [nil, 32_768] as [Int?] {
                    _ = try openCodeJSON(facts(tools: tools, context: context, thinking: thinking))
                }
            }
            let yaml = ConnectSnippets.text(for: .continueDev, port: 1212, model: facts(tools: tools))
            #expect(yaml.hasPrefix("# ~/.continue/config.yaml"))
            #expect(yaml.contains("schema: v1"))
            #expect(yaml.contains("models:"))
            #expect(yaml.contains("  - name: \(sampleModel)"))
            #expect(yaml.contains("    apiBase: http://127.0.0.1:1212/v1"))
            #expect(!yaml.contains("{"))                      // YAML, not the deprecated config.json
        }
    }

    // MARK: - S3-4: Claude Code (C5) and Codex (C6)

    /// Qwen3-8B-4bit's real shape: 36 layers, 8 KV heads, head_dim 128 (147,456 KV bytes/token), window 40,960.
    private var qwen8BConfig: Data {
        Data(#"{"model_type":"qwen3","num_hidden_layers":36,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}"#.utf8)
    }
    private func qwen8B(ramGB: Double) -> ConnectSnippets.ModelFacts {
        ServeModelFacts.facts(modelID: "mlx-community/Qwen3-8B-4bit", configData: qwen8BConfig,
                              weightsBytes: 4_600_000_000, roomBytes: EngineCache.defaultBudget(totalRAMGB: Self.reportedRAMGB(ramGB)))
    }
    /// `SystemInfo` reports bytes ÷ 1e9, so a "18 GiB" Mac says 19.3: the units quirk behind the 11.6 GiB room.
    private static func reportedRAMGB(_ gib: Double) -> Double { gib * 1_073_741_824 / 1e9 }

    /// R53: usable = min(context_length, the largest prompt memory admission accepts). Qwen3-8B on an 18 GiB Mac
    /// is memory-bound (~29.4k); on 36 GiB the window is the limit, so it is the model's own 40,960.
    @Test func theUsableContextIsTheSmallerOfTheWindowAndWhatMemoryAdmits() {
        let small = qwen8B(ramGB: 18), large = qwen8B(ramGB: 36)
        #expect((29_300...29_500).contains(small.usableTokens ?? 0))
        #expect(large.usableTokens == 40_960)
        #expect(small.contextLength == 40_960 && small.usable != large.usable)
        // the pure function, on its own: a model whose memory isn't the limit gets its window; no profile → window
        let profile = ServeMemoryAdmission.profile(configData: qwen8BConfig, weightsBytes: 4_600_000_000,
                                                   roomBytes: EngineCache.defaultBudget(totalRAMGB: Self.reportedRAMGB(18)))
        #expect(ServeMemoryAdmission.usableTokens(profile: profile, contextLength: 8_192) == 8_192)
        #expect(ServeMemoryAdmission.usableTokens(profile: nil, contextLength: 8_192) == 8_192)
        #expect(ServeMemoryAdmission.usableTokens(profile: nil, contextLength: nil) == nil)
        // …and it is exactly the boundary `decide` draws
        if let profile, let usable = ServeMemoryAdmission.usableTokens(profile: profile, contextLength: nil) {
            guard case .admit = ServeMemoryAdmission.decide(profile: profile, promptTokens: usable) else {
                Issue.record("the usable prompt must be admitted"); return
            }
            guard case .refuse = ServeMemoryAdmission.decide(profile: profile, promptTokens: usable + 1) else {
                Issue.record("one more token must be refused"); return
            }
        }
    }

    /// The goldens: the exact text for Qwen3-8B on 18 GiB and on 36 GiB — only the context numbers differ.
    @Test func claudeCodeGoldens() {
        let small = qwen8B(ramGB: 18)
        let usable = small.usableTokens ?? 0
        let formattedUsable = "29,\(String(format: "%03d", usable % 1000))"
        let text = ConnectSnippets.text(for: .claudeCode, port: 1212, model: small)
        #expect(text == """
        # Claude Code works best with 64k+ tokens of context; this model holds about \(formattedUsable) on this Mac.

        export ANTHROPIC_BASE_URL=http://127.0.0.1:1212
        export ANTHROPIC_AUTH_TOKEN=unused    # any non-empty value; the local server doesn't check it
        export ANTHROPIC_MODEL=mlx-community/Qwen3-8B-4bit
        export ANTHROPIC_DEFAULT_HAIKU_MODEL=mlx-community/Qwen3-8B-4bit    # Claude Code's small background model
        export CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(usable)    # so it compacts before the server would refuse

        # MCP servers add to every request, and this model holds \(formattedUsable) tokens.
        # For a lean session, start Claude Code without MCP servers:
        claude --strict-mcp-config --mcp-config '{"mcpServers":{}}'
        """)
        let large = ConnectSnippets.text(for: .claudeCode, port: 1212, model: qwen8B(ramGB: 36))
        #expect(large.contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=40960"))
        #expect(large.contains("holds 40,960 tokens"))
        #expect(large.contains("Claude Code works best with 64k+ tokens of context; this model holds about 40,960 on this Mac."))
        #expect(!text.contains("40960") && text != large)
        #expect(!text.contains("modelOverrides") && !text.contains("--settings"))   // R58: it makes Claude Code ignore the window
        #expect(!text.contains("ANTHROPIC_SMALL_FAST_MODEL"))          // deprecated; the current variable is used
        #expect(!text.lowercased().contains("thinking"))               // nothing to set (R44)
    }

    @Test func codexGoldens() {
        let small = qwen8B(ramGB: 18)
        let usable = small.usableTokens ?? 0
        let text = ConnectSnippets.text(for: .codex, port: 1212, model: small)
        #expect(text == """
        # In your shell (any non-empty value; the local server doesn't check it):
        export MLXUI_API_KEY=unused

        # ~/.codex/config.toml — run Codex without MCP servers for now.
        model = "mlx-community/Qwen3-8B-4bit"
        model_provider = "mlxui"
        web_search = "disabled"
        model_context_window = \(usable)
        model_auto_compact_token_limit = \(usable * 9 / 10)

        [model_providers.mlxui]
        name = "AI Browser (local)"
        base_url = "http://127.0.0.1:1212/v1"
        wire_api = "responses"
        env_key = "MLXUI_API_KEY"
        stream_idle_timeout_ms = 1800000
        """)
        #expect(!text.contains("model_reasoning_effort"))                  // R40
        #expect(ConnectSnippets.text(for: .codex, port: 1212, model: qwen8B(ramGB: 36)).contains("model_context_window = 40960"))
        #expect(ConnectSnippets.codexCompactLimit(usable: 40_960) < 40_960)   // compaction must fit under the refusal line
    }

    /// R56: every served model gets both blocks. A model without tool support gets the same blocks plus one plain
    /// line; Apple Foundation Models (text only, window 8,192, no memory profile) likewise.
    @Test func aModelThatCannotCallToolsStillGetsBothBlocksWithAPlainLine() {
        let gemma = ServeModelFacts.facts(modelID: "mlx-community/gemma-2-9b-it-4bit",
                                          configData: Data(#"{"model_type":"gemma2","max_position_embeddings":8192}"#.utf8))
        let afm = ConnectSnippets.ModelFacts.plain("apple-foundation", contextLength: ConnectSnippets.appleFoundationContextLength)
        for model in [gemma, afm] {
            let claude = ConnectSnippets.text(for: .claudeCode, port: 1212, model: model)
            let codex = ConnectSnippets.text(for: .codex, port: 1212, model: model)
            #expect(claude.contains("# This model doesn't support tool calls, so agent tools won't work."), "\(model.modelID)")
            #expect(codex.contains("# This model doesn't support tool calls, so agent tools won't work."), "\(model.modelID)")
            #expect(claude.contains("export ANTHROPIC_BASE_URL=http://127.0.0.1:1212") && claude.contains("export ANTHROPIC_MODEL=\(model.modelID)"))
            #expect(claude.contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=8192"))                 // the usable-context settings stay
            #expect(claude.contains("Claude Code works best with 64k+ tokens of context; this model holds about 8,192 on this Mac."))
            #expect(codex.contains(#"base_url = "http://127.0.0.1:1212/v1""#) && codex.contains("model_context_window = 8192"))
            #expect(!claude.contains("can't be used with") && !codex.contains("can't be used with"))   // S3-4's lines are gone
        }
        // a tool-capable model carries neither line about tools
        let tooled = qwen8B(ramGB: 18)
        #expect(!ConnectSnippets.text(for: .claudeCode, port: 1212, model: tooled).contains("tool calls"))
        #expect(!ConnectSnippets.text(for: .codex, port: 1212, model: tooled).contains("tool calls"))
    }

    /// R56: the 64k line appears below 65,536 usable tokens and not at or above it; the block itself is never hidden.
    @Test func theSixtyFourKLineAppearsOnlyBelowTheThreshold() {
        func facts(_ usable: Int) -> ConnectSnippets.ModelFacts {
            ConnectSnippets.ModelFacts(modelID: "m/x", supportsTools: true, contextLength: 262_144, thinkingAvailable: false,
                                       usableTokens: usable)
        }
        let below = ConnectSnippets.text(for: .claudeCode, port: 1212, model: facts(65_535))
        let at = ConnectSnippets.text(for: .claudeCode, port: 1212, model: facts(65_536))
        #expect(below.contains("Claude Code works best with 64k+") && below.contains("about 65,535 on this Mac"))
        #expect(!at.contains("Claude Code works best with 64k+"))
        for text in [below, at] { #expect(text.contains("export ANTHROPIC_BASE_URL=")) }
        // Codex never carries the line (it is Claude Code's)
        #expect(!ConnectSnippets.text(for: .codex, port: 1212, model: facts(8_192)).contains("64k"))
    }

    /// R56: the context line adds what this Mac holds, only when that is less than the window.
    @Test func theContextLineSaysWhatThisMacHoldsWhenItIsLess() {
        #expect(ConnectSnippets.contextLine(contextLength: 40_960, usable: 29_372)
                == "Context length: 40,960 tokens (this Mac holds about 29,372).")
        #expect(ConnectSnippets.contextLine(contextLength: 40_960, usable: 40_960) == "Context length: 40,960 tokens.")
        #expect(ConnectSnippets.contextLine(contextLength: 40_960, usable: nil) == "Context length: 40,960 tokens.")
        #expect(ConnectSnippets.contextLine(contextLength: nil, usable: 5_000) == "Context length: not stated by this model's config.")
    }

    /// R59: the client choice is a menu (a segmented control no longer fits seven clients in 600 pt), and the
    /// sheet's size does not depend on the model.
    @Test func theClientChoiceIsAMenuNotASegmentedControl() {
        #expect(ConnectSheetLayout.clientPickerStyle == .menu)
        #expect(ConnectSheetLayout.clientPickerStyle != .segmented)
        #expect(ConnectSnippets.Harness.allCases.count >= 7)      // the reason: seven names no longer fit as segments
        #expect(ConnectSheetLayout.size == CGSize(width: 600, height: 520))
    }

    /// No block is ever hidden, for any model: tool-capable or not, memory-bound or not, with or without facts.
    @Test func noBlockIsHiddenForAnyModel() {
        let models: [ConnectSnippets.ModelFacts] = [
            qwen8B(ramGB: 18), qwen8B(ramGB: 36),
            ServeModelFacts.facts(modelID: "g/gemma", configData: Data(#"{"model_type":"gemma2"}"#.utf8)),
            .plain("apple-foundation", contextLength: 8_192), .plain("x/y"),
        ]
        for model in models {
            #expect(ConnectSnippets.text(for: .claudeCode, port: 1212, model: model).contains("export ANTHROPIC_BASE_URL="), "\(model.modelID)")
            #expect(ConnectSnippets.text(for: .codex, port: 1212, model: model).contains("[model_providers.mlxui]"), "\(model.modelID)")
        }
    }

    /// With no memory profile (e.g. an unreadable config) a tool-capable model falls back to its own window; with
    /// neither, the context lines are left out rather than invented.
    @Test func withoutAMemoryProfileTheWindowIsTheUsableContext() {
        let model = ConnectSnippets.ModelFacts(modelID: "m/x", supportsTools: true, contextLength: 32_768, thinkingAvailable: false)
        #expect(ConnectSnippets.text(for: .claudeCode, port: 1212, model: model).contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768"))
        #expect(ConnectSnippets.text(for: .codex, port: 1212, model: model).contains("model_context_window = 32768"))
        let unknown = ConnectSnippets.ModelFacts(modelID: "m/x", supportsTools: true, contextLength: nil, thinkingAvailable: false)
        #expect(!ConnectSnippets.text(for: .claudeCode, port: 1212, model: unknown).contains("MAX_CONTEXT_TOKENS"))
        #expect(!ConnectSnippets.text(for: .codex, port: 1212, model: unknown).contains("model_context_window"))
    }

    /// The port is the server's, not a constant.
    @Test func theBlocksUseTheServersPort() {
        let m = qwen8B(ramGB: 18)
        #expect(ConnectSnippets.text(for: .claudeCode, port: 4321, model: m).contains("ANTHROPIC_BASE_URL=http://127.0.0.1:4321\n"))
        #expect(ConnectSnippets.text(for: .codex, port: 4321, model: m).contains(#"base_url = "http://127.0.0.1:4321/v1""#))
    }

    /// R51: "I don't want Serve to show … whether it is Agent Ready etc." Nothing the sheet generates or
    /// shows may carry readiness wording, for any model.
    @Test func noReadinessWordingAnywhereOnTheConnectSheet() {
        let banned = ["agent-ready", "agent ready", "agentready", "tools supported", "may not fit", "not agent",
                      "works with any openai-compatible chat client", "chat only for now"]
        var texts = [ConnectSnippets.contextLine(contextLength: 40_960), ConnectSnippets.contextLine(contextLength: nil)]
        for harness in ConnectSnippets.Harness.allCases {
            for tools in [true, false] {
                texts.append(ConnectSnippets.text(for: harness, port: 1212, model: facts(tools: tools, thinking: tools)))
            }
        }
        for text in texts {
            for word in banned { #expect(!text.lowercased().contains(word), "\(word) in: \(text.prefix(60))") }
        }
    }

    /// Rule 14/R27: the one surface that hands out snippets is presented only through the gate.
    @Test func aClosedGateMeansNoSheetAndSoNoSnippet() {
        #expect(ConnectSheetPresentation.isPresented(gateAvailable: true, requested: true))
        #expect(!ConnectSheetPresentation.isPresented(gateAvailable: false, requested: true))
        #expect(!ConnectSheetPresentation.isPresented(gateAvailable: true, requested: false))
        #expect(!ConnectSheetPresentation.isPresented(gateAvailable: false, requested: false))
    }

    /// The exact text the sheet copies, printed so it can be loaded into the real harness
    /// (implementer verification, S2-5).
    @Test func printsTheAgentSnippetsForHarnessVerification() {
        let qwen = ConnectSnippets.ModelFacts(modelID: "mlx-community/Qwen3-8B-4bit",
                                              supportsTools: true, contextLength: 40_960,
                                              thinkingAvailable: true)
        print("S2-5 MEASURE opencode (Qwen3-8B):\n" + ConnectSnippets.text(for: .openCode, port: 1212, model: qwen))
        print("S2-5 MEASURE continue (Qwen3-8B):\n" + ConnectSnippets.text(for: .continueDev, port: 1212, model: qwen))
        let gemma = ConnectSnippets.ModelFacts(modelID: "mlx-community/gemma-2-9b-it-4bit",
                                               supportsTools: false, contextLength: 8_192, thinkingAvailable: false)
        print("S2-5 MEASURE opencode (gemma-2):\n" + ConnectSnippets.text(for: .openCode, port: 1212, model: gemma))
    }

    @Test func theRequestLogLineHoldsMetadataOnly() {
        let entry = RequestLogEntry(time: Date(timeIntervalSince1970: 0), userAgent: "ua/1", model: "m", promptTokens: 3,
                                    completionTokens: 4, durationSeconds: 1.25, status: 200, toolsIgnored: true)
        let line = RequestLogList.line(entry)
        #expect(line.contains("200") && line.contains("m") && line.contains("3→4 tok") && line.contains("1.2s") || line.contains("1.3s"))
        #expect(line.contains("ua/1") && line.contains("tools ignored"))
        #expect(!line.contains("tool call"))                       // a plain chat says nothing about tools
    }

    /// S2-2: a served tool call shows up as a count. Names and arguments have nowhere to go — the
    /// log entry has no field for them (rule 13).
    @Test func theRequestLogLineCountsToolCallsButNeverNamesThem() {
        let entry = RequestLogEntry(time: Date(timeIntervalSince1970: 0), userAgent: "ua/1", model: "m", promptTokens: 3,
                                    completionTokens: 4, durationSeconds: 1.25, status: 200, toolsIgnored: false,
                                    toolCalls: 2)
        let line = RequestLogList.line(entry)
        #expect(line.contains("2 tool calls"))

        let one = RequestLogEntry(time: Date(timeIntervalSince1970: 0), userAgent: nil, model: "m", promptTokens: nil,
                                  completionTokens: nil, durationSeconds: 0.5, status: 200, toolsIgnored: false,
                                  toolCalls: 1)
        #expect(RequestLogList.line(one).contains("1 tool call"))
    }

    /// S2-3: the log line says "thinking" when it was on — the flag only.
    @Test func theRequestLogLineNotesThinkingWithoutTheThinking() {
        let base = RequestLogEntry(time: Date(timeIntervalSince1970: 0), userAgent: nil, model: "m",
                                   promptTokens: 3, completionTokens: 4, durationSeconds: 0.5,
                                   status: 200, toolsIgnored: false)
        #expect(!RequestLogList.line(base).contains("thinking"))

        var on = base
        on.reasoningOn = true
        #expect(RequestLogList.line(on).contains("thinking"))
    }
}

// MARK: - Live wiring (S1-5's by-hand run found the model directory built from the unslugged HF id)

struct LiveMLXBackendWiringTests {
    @Test func theLiveBackendPointsAtTheSlugDirectoryInstallManagerWrites() {
        let entry = InstalledModelIndex.Entry(id: "mlx-community--Qwen3-4B-4bit", hfModelId: "mlx-community/Qwen3-4B-4bit",
                                              kind: .llm, ramGB: 3, downloadSizeGB: 2)
        let backend = ServeEnvironment.mlxBackend(for: entry)
        #expect(backend.directory == ModelStore.shared.directory(forModelID: "mlx-community--Qwen3-4B-4bit"))
        #expect(backend.directory.lastPathComponent == "mlx-community--Qwen3-4B-4bit")          // one component, no nested "mlx-community/"
        #expect(backend.directory.deletingLastPathComponent() == ModelStore.shared.modelsDirectory)
        #expect(backend.footprintBytes == Int64(3 * 1_073_741_824))
    }
}

// MARK: - The detail page's Serve toggle (S1-5b)

struct ServeToggleVisibilityTests {
    private func show(_ state: InstallState, disk: Bool = false, kind: RunnerKind = .llm, gate: Bool = true) -> Bool {
        ServeToggleVisibility.shouldShow(state: state, isInstalledOnDisk: disk, runnerKind: kind, gateAvailable: gate)
    }

    @Test func aModelInTheInstalledStateShowsTheToggle() {
        // The S1-B hand-check bug: `.installed` is a different branch of the page than "idle but on disk".
        #expect(show(.installed))
        #expect(show(.installed, disk: true))
    }

    @Test func anIdleModelShowsItOnlyWhenItsFilesAreOnDisk() {
        #expect(show(.idle, disk: true))
        #expect(!show(.idle, disk: false))
    }

    @Test func nothingShowsWhileInstallingOrFailedOrGated() {
        for state in [InstallState.resolving, .downloading(progress: 0.5, downloaded: 1, total: 2), .verifying,
                      .error("x", canRetry: true), .needsAuth("x")] {
            #expect(!show(state, disk: true))
        }
    }

    @Test func onlyMLXChatModelsCanBeServed() {
        for kind in [RunnerKind.asr, .tts, .vision, .embedding, .ocr, .image, .unsupported] {
            #expect(!show(.installed, kind: kind), "\(kind)")
        }
    }

    @Test func aClosedGateHidesItInEveryState() {
        #expect(!show(.installed, gate: false))
        #expect(!show(.idle, disk: true, gate: false))
    }
}

// MARK: - S1-5c: "reachable now" (owner ruling 1)

struct ServeReachTests {
    @Test(arguments: [(true, true, true), (true, false, false), (false, true, false), (false, false, false)])
    func reachableNeedsTheListAndTheMasterSwitch(inList: Bool, master: Bool, reachable: Bool) {
        let served: Set<String> = inList ? ["m"] : []
        #expect(ServeReach.isReachable(id: "m", served: served, masterEnabled: master) == reachable)
    }

    @Test func theRuleIsTheSameForAppleFoundationModels() {
        #expect(ServeReach.isReachable(id: ServedModels.appleFoundationID, served: [ServedModels.appleFoundationID], masterEnabled: true))
        #expect(!ServeReach.isReachable(id: ServedModels.appleFoundationID, served: [ServedModels.appleFoundationID], masterEnabled: false))
    }
}

@Suite(.serialized)
@MainActor
struct ServeReachControllerTests {
    @Test func switchingTheMasterOffKeepsTheListButNothingIsReachableAndOnRestoresEverything() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: [sampleModel, ServedModels.appleFoundationID, "mlx-community/other"])
        defer { Task { await controller.server.stop() } }
        await controller.setServerEnabled(true)
        #expect(controller.isReachable(sampleModel) && controller.isReachable(ServedModels.appleFoundationID))

        await controller.setServerEnabled(false)
        #expect(controller.servedIDs.count == 3)                                    // the list is kept
        #expect(!controller.isReachable(sampleModel))                               // …but none is reachable now
        #expect(!controller.isReachable(ServedModels.appleFoundationID))
        #expect(controller.isServing(sampleModel))                                  // still "in the list"

        await controller.setServerEnabled(true)                                     // restores every one
        #expect(["mlx-community/other", sampleModel, ServedModels.appleFoundationID].allSatisfy(controller.isReachable))
    }

    @Test func switchingServeOnFromAModelPageTurnsTheMasterSwitchOn() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: ["mlx-community/other"])
        defer { Task { await controller.server.stop() } }
        await controller.setServerEnabled(false)
        #expect(!controller.isReachable(sampleModel))
        await controller.setServed(sampleModel, true)                               // R24
        #expect(controller.enabled && controller.isRunning)
        #expect(controller.isReachable(sampleModel))
        #expect(controller.isReachable("mlx-community/other"))                      // the earlier one is back too
    }
}

// MARK: - S1-5c: the memory guard (owner ruling 2)

struct ServeMemoryTests {
    @Test func aModelThatExceedsThisMacsRAMBlocksServeWithTheReason() throws {
        let reason = try #require(ServeMemory.blockedReason(modelRAMGB: 24, systemRAMGB: 16))
        #expect(reason.contains("Needs 24 GB RAM") && reason.contains("16 GB"))
        #expect(ServeMemory.blockedReason(modelRAMGB: 16, systemRAMGB: 16) == nil)         // equal fits (ModelEntry.exceedsRAM is `>`)
        #expect(ServeMemory.blockedReason(modelRAMGB: 6.75, systemRAMGB: 18) == nil)
    }

    @Test func theBlockMatchesTheRuleThatReplacesRunWithNeedsNGB() {
        for ram in [8.0, 16.0, 16.5, 24.0] {
            let model = makeEntry(ramGB: ram)
            #expect((ServeMemory.blockedReason(modelRAMGB: model.ramGB, systemRAMGB: 16) != nil) == model.exceedsRAM(16), "\(ram)")
        }
    }

    @Test func aBlockedToggleIsDisabledUnlessTheModelIsAlreadyReachable() {
        #expect(ServeMemory.isToggleDisabled(blockedReason: "x", isReachable: false))
        #expect(!ServeMemory.isToggleDisabled(blockedReason: "x", isReachable: true))       // you can always turn it off
        #expect(!ServeMemory.isToggleDisabled(blockedReason: nil, isReachable: false))
    }

    @Test func theTooLargeSentenceNamesTheModelItsSizeAndTheBudget() {
        #expect(ServeMemory.tooLargeSentence(model: "mlx-community/Big-70B", modelRAMGB: 42, capacityBytes: Int64(10.8 * 1_073_741_824))
                == "mlx-community/Big-70B needs 42.0 GB; the Local Server can use 10.8 GB on this Mac.")
    }

    @Test func exceedsBudgetIsStrictlyLargerThanTheWholeBudget() {
        let ten = Int64(10 * 1_073_741_824)
        #expect(ServeMemory.exceedsBudget(modelRAMGB: 10.5, capacityBytes: ten))
        #expect(!ServeMemory.exceedsBudget(modelRAMGB: 10, capacityBytes: ten))
        #expect(!ServeMemory.exceedsBudget(modelRAMGB: 3, capacityBytes: ten))
    }

    private func index(_ entries: [(String, Double, RunnerKind)]) -> InstalledModelIndex {
        InstalledModelIndex(entries: entries.map { .init(id: $0.0.replacingOccurrences(of: "/", with: "--"), hfModelId: $0.0, kind: $0.2, ramGB: $0.1, downloadSizeGB: $0.1 / 1.5) })
    }

    @Test func theNoteAppearsOnlyWhenTheServedModelsTogetherExceedTheBudget() {
        let ten = Int64(10 * 1_073_741_824)
        let installed = index([("a/one", 6, .llm), ("a/two", 6, .llm), ("a/three", 3, .llm)])
        #expect(ServeMemory.note(servedIDs: ["a/one", "a/two"], installed: installed, capacityBytes: ten) == ServeMemory.doesNotAllFitNote)
        #expect(ServeMemory.note(servedIDs: ["a/one"], installed: installed, capacityBytes: ten) == nil)
        #expect(ServeMemory.note(servedIDs: ["a/one", "a/three"], installed: installed, capacityBytes: ten) == nil)   // 6 + 3 = 9 GB fits in 10
        #expect(ServeMemory.note(servedIDs: ["a/one", "a/two", "a/three"], installed: installed, capacityBytes: ten) == ServeMemory.doesNotAllFitNote)
    }

    @Test func theNoteCountsOnlyServedInstalledMLXChatModels() {
        let ten = Int64(10 * 1_073_741_824)
        let installed = index([("a/one", 6, .llm), ("a/embed", 8, .embedding), ("a/unserved", 8, .llm)])
        // an installed-but-unserved model, a non-chat model, a served-but-not-installed id and Apple Foundation Models don't count
        let served: Set<String> = ["a/one", "a/embed", "a/gone", ServedModels.appleFoundationID]
        #expect(ServeMemory.note(servedIDs: served, installed: installed, capacityBytes: ten) == nil)
    }

    @MainActor
    @Test func theControllerShowsTheNoteFromItsInjectedCatalogAndBudget() {
        let installed = index([("a/one", 6, .llm), ("a/two", 6, .llm)])
        let server = LocalServer(settings: ServeSettings(servedModelIDs: ["a/one", "a/two"]), defaults: nil, listenPort: 0,
                                 environment: environment())
        let tight = LocalServerController(server: server, defaults: freshDefaults(), installed: { installed },
                                          budgetBytes: Int64(10 * 1_073_741_824))
        #expect(tight.memoryNote == "These models don't all fit in memory at once — switching between them reloads each one.")
        let roomy = LocalServerController(server: server, defaults: freshDefaults(), installed: { installed },
                                          budgetBytes: Int64(32 * 1_073_741_824))
        #expect(roomy.memoryNote == nil)
    }
}

// The 503 for a served model larger than the whole budget (route, no socket).
struct ServeMemoryRouteTests {
    private static let body = #"{"model":"a/big","messages":[{"role":"user","content":"hi"}]}"#

    private func env(ramGB: Double, capacityGB: Double, backend: FakeBackend, kind: RunnerKind = .llm) -> ServeEnvironment {
        var env = ServeEnvironment(
            servedModelIDs: { ["a/big"] },
            installed: { InstalledModelIndex(entries: [.init(id: "a--big", hfModelId: "a/big", kind: kind, ramGB: ramGB,
                                                                      downloadSizeGB: ramGB / 1.5)]) },
            appleFoundationReadiness: { nil }, created: 1,
            backendFor: { _ in backend })
        env.memoryCapacityBytes = Int64(capacityGB * 1_073_741_824)
        return env
    }

    private func call(_ env: ServeEnvironment) async -> ServeResponse? {
        let data = Data(Self.body.utf8)
        let head = ServeRequestHead(method: "POST", path: "/v1/chat/completions", host: "127.0.0.1:1212", origin: nil,
                                    transferEncoding: nil, contentLength: String(data.count), userAgent: nil)
        if case .full(let response) = await ServeAPI.handle(head: head, guard: RequestGuard(port: 1212), environment: env, body: { data }) {
            return response
        }
        return nil
    }

    @Test func aModelLargerThanTheWholeBudgetIs503WithTheSentenceAndIsNeverLoaded() async throws {
        let backend = FakeBackend([.text("never"), .finish(.stop)])
        let response = try #require(await call(env(ramGB: 42, capacityGB: 10.8, backend: backend)))
        #expect(response.status == 503)
        let error = try #require((try JSONSerialization.jsonObject(with: response.body) as? [String: Any])?["error"] as? [String: Any])
        #expect(error["message"] as? String == "a/big needs 42.0 GB; the Local Server can use 10.8 GB on this Mac.")
        #expect(error["code"] as? String == "model_too_large")
        #expect(response.headers["Retry-After"] == nil)                       // waiting won't make it fit
        #expect(backend.requests.isEmpty)                                     // refused before loading
    }

    @Test func aModelThatFitsTheBudgetIsServedNormally() async throws {
        let backend = FakeBackend([.text("ok"), .finish(.stop)])
        let response = try #require(await call(env(ramGB: 6.75, capacityGB: 10.8, backend: backend)))
        #expect(response.status == 200)
        #expect(backend.requests.count == 1)
    }

    @Test func theBoundaryIsTheWholeBudget() async throws {
        let at = try #require(await call(env(ramGB: 10, capacityGB: 10, backend: FakeBackend([.finish(.stop)]))))
        #expect(at.status == 200)
        let over = try #require(await call(env(ramGB: 10.01, capacityGB: 10, backend: FakeBackend([.finish(.stop)]))))
        #expect(over.status == 503)
    }
}


// MARK: - S1-5d: uninstall, one reachable set, launch reconcile

@Suite(.serialized)
@MainActor
struct ServeReachableSetTests {
    private final class Disk: @unchecked Sendable {
        var ids: [String]
        init(_ ids: [String]) { self.ids = ids }
    }

    @Test func uninstallingAServedModelUnservesItEvictsItAndLeavesTheOthersServing() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let disk = Disk(["mlx-community/Ministral", "mlx-community/Qwen3-8B"])
        let evicted = Evicted()
        let controller = makeController(installed: { installedIndex(disk.ids) }, evict: { await evicted.add($0) })
        defer { Task { await controller.server.stop() } }
        await controller.setServed("mlx-community/Ministral", true)
        await controller.setServed("mlx-community/Qwen3-8B", true)
        #expect(controller.statusSentence.hasPrefix("Serving 2 models"))

        disk.ids = ["mlx-community/Qwen3-8B"]                                       // Ministral deleted
        await controller.modelUninstalled("mlx-community/Ministral")
        #expect(controller.servedIDs == ["mlx-community/Qwen3-8B"])
        #expect(controller.reachableIDs == ["mlx-community/Qwen3-8B"])
        #expect(controller.statusSentence.hasPrefix("Serving 1 model at"))
        #expect(await evicted.ids == ["mlx-community/Ministral"])
        #expect(controller.isRunning)
    }

    @Test func uninstallingTheLastServedModelStopsTheServer() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let disk = Disk([sampleModel])
        let controller = makeController(installed: { installedIndex(disk.ids) })
        await controller.setServed(sampleModel, true)
        #expect(controller.isRunning)
        disk.ids = []
        await controller.modelUninstalled(sampleModel)
        #expect(controller.servedIDs.isEmpty)
        #expect(controller.server.status == .stopped)
    }

    @Test func aRepoStillInstalledUnderAnotherCardIsLeftServed() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let evicted = Evicted()
        let controller = makeController(installed: { installedIndex([sampleModel]) }, evict: { await evicted.add($0) })
        defer { Task { await controller.server.stop() } }
        await controller.setServed(sampleModel, true)
        await controller.modelUninstalled(sampleModel)                              // directory was kept
        #expect(controller.isServing(sampleModel))
        #expect(await evicted.ids.isEmpty)
    }

    @Test func theStatusSentenceListAndPolicyAllCountReachableNotStored() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        // Stored: an installed model, a deleted one, and AFM while Apple Intelligence isn't ready.
        let server = LocalServer(settings: ServeSettings(servedModelIDs: [sampleModel, "gone/model", ServedModels.appleFoundationID]),
                                 defaults: nil, listenPort: 0, environment: environment())
        let controller = LocalServerController(server: server, defaults: freshDefaults(),
                                               installed: { installedIndex([sampleModel]) },
                                               appleFoundation: { .needsSetup(reason: "off", action: nil) },
                                               catalogLoaded: { true }, evict: { _ in })
        defer { Task { await controller.server.stop() } }
        #expect(controller.servedIDs.count == 3)
        #expect(controller.reachableIDs == [sampleModel])                           // == what /v1/models lists
        #expect(controller.reachableIDs == Set(ServedModels.ids(served: controller.servedIDs, installed: installedIndex([sampleModel]),
                                                                 appleFoundation: .needsSetup(reason: "off", action: nil))))
        #expect(controller.statusSentence == "Not serving — turn on Serve for a model to start."
                || controller.statusSentence == "The server is stopped.")
        await controller.autoStart()
        #expect(controller.statusSentence.hasPrefix("Serving 1 model at"))
        #expect(!controller.isReachable("gone/model"))
        #expect(!controller.isReachable(ServedModels.appleFoundationID))
    }

    @Test func nothingReachableMeansNoAutoStartEvenWithAStoredList() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: ["gone/model"], installed: { installedIndex([]) })
        await controller.autoStart()
        #expect(controller.server.status == .stopped)
    }

    @Test func launchDropsServedIdsThatAreNoLongerInstalledAndEvictsThem() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let evicted = Evicted()
        let controller = makeController(served: [sampleModel, "gone/model", ServedModels.appleFoundationID],
                                        installed: { installedIndex([sampleModel]) }, evict: { await evicted.add($0) })
        defer { Task { await controller.server.stop() } }
        await controller.autoStart()
        #expect(controller.servedIDs == [sampleModel, ServedModels.appleFoundationID])   // AFM is kept
        #expect(await evicted.ids == ["gone/model"])
        #expect(controller.isRunning)
    }

    @Test func withTheGateClosedLaunchLeavesThePersistedListAlone() async {
        LocalServerGate.overrideForTesting = false
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(served: ["gone/model"], installed: { installedIndex([]) })
        await controller.autoStart()
        await controller.modelUninstalled("gone/model")
        #expect(controller.servedIDs == ["gone/model"])
        #expect(controller.server.status == .stopped)
    }

    // S1-5e (R26): an unreadable / empty catalog makes every model look uninstalled — that must
    // never be read as "the user deleted them all".
    @Test func anUnloadedCatalogLeavesTheServedListAndEvictsNothingAtLaunchAndOnUninstall() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let evicted = Evicted()
        let controller = makeController(served: [sampleModel, "gone/model"], installed: { installedIndex([]) },
                                        catalogLoaded: { false }, evict: { await evicted.add($0) })
        defer { Task { await controller.server.stop() } }
        await controller.autoStart()
        await controller.modelUninstalled("gone/model")
        #expect(controller.servedIDs == [sampleModel, "gone/model"])
        #expect(await evicted.ids.isEmpty)
    }

    @Test func theLiveCatalogCheckIsTrueWhenTheBundledCatalogDecodes() {
        #expect(InstalledModelIndex.catalogLoaded)                                   // browser.json ships non-empty
    }

    @Test func anUnloadedCatalogNeverEvictsAnUnservedModelOnUninstall() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let evicted = Evicted()
        let controller = makeController(installed: { installedIndex([]) }, catalogLoaded: { false },
                                        evict: { await evicted.add($0) })
        await controller.modelUninstalled(sampleModel)                              // never served; can't tell it's gone
        #expect(await evicted.ids.isEmpty)
    }

    @Test func servingAModelThatIsNotInstalledDoesNotStartTheServer() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let controller = makeController(installed: { installedIndex([]) })
        defer { Task { await controller.server.stop() } }
        await controller.setServed("gone/model", true)                              // stored 1, reachable 0
        #expect(controller.server.status == .stopped)
    }
}
