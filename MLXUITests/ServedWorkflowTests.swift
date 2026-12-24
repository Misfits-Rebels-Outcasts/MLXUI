import Testing
import Foundation
@testable import MLXUIKit

// S4 — served workflows: which ones can be, what a run does with a caller's text, and the `/mcp` address.

// MARK: - The predicate

struct FlowCallableTests {
    private func verdict(_ rows: String, header: String = "mlxflow 0.8") throws -> FlowCallable.Verdict {
        FlowCallable.verdict(for: try CatParser.parse("\(header)\n\(rows)\n"))
    }

    @Test func readsOneTextFileAndSavesText() throws {
        #expect(try verdict("1. Read Text   notes/in.txt\n2. Save Text   out.txt")
                == .callable(.file(task: "Read Text", path: "notes/in.txt")))
        #expect(try verdict("1. Read CSV   sales.csv\n2. Table to Text   format=csv")
                == .callable(.file(task: "Read CSV", path: "sales.csv")))
        #expect(try verdict("1. Template   \"hello\"\n2. Save Text   out.txt") == .callable(.none))
    }

    @Test(arguments: [
        ("1. Read Text   a.txt\n2. Ask Human   \"OK?\"\n3. Save Text   b.txt", "It waits for a person to answer."),
        ("1. Template   \"https://example.com\"\n2. Web Fetch\n3. Save Text   b.txt", "It uses the internet."),
        ("1. Read Text   a.txt\n2. Read Text   b.txt\n3. Save Text   c.txt", "It reads more than one file."),
        ("1. Read PDF   a.pdf\n2. Save Text   b.txt", "It starts from something other than text."),
        ("1. Template   \"x\"\n\n2. Read Text   a.txt\n3. Save Text   b.txt", "It reads a file partway through."),
        ("1. Template   \"x\"\n2. Make Barcode   type=qr\n3. Save Image   b.png", "It saves something other than text."),
        ("1. Template   \"x\"\n2. Make Barcode   type=qr", "It doesn't end in text."),
        ("1. Template   \"x\"\n2. Stage Print", "It prepares something to send, post or print."),
    ])
    func refusesWithTheReason(rows: String, reason: String) throws {
        #expect(try verdict(rows).reasons.contains(reason))
    }

    @Test(arguments: [("network", "It uses the internet."), ("offdevice", "It sends its text to an online model."),
                      ("events", "It starts on its own, from a schedule or a new file."), ("code", "It runs code.")])
    func aHeaderFlagRefusesEvenWithPlainRows(flag: String, reason: String) throws {
        #expect(try verdict("1. Read Text   a.txt\n2. Save Text   b.txt", header: "mlxflow 0.8; \(flag)").reasons == [reason])
    }

    @Test func aProblemMissingModelsAndARefusalAreReasons() throws {
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Text   a.txt\n2. Save Text   b.txt\n")
        #expect(FlowCallable.verdict(for: doc, issues: ["Row 2 is odd."]).reasons == ["The workflow has a problem to fix first: Row 2 is odd."])
        #expect(FlowCallable.verdict(for: doc, missingModels: ["A", "B"]).reasons == ["Install its models first: A, B."])
        #expect(FlowCallable.verdict(for: doc, refusal: "Too big.").reasons == ["Too big."])
    }

    /// The bundled Basic flows, by gallery number: exactly the ones that are text in, text out.
    @Test func theBasicShelf() throws {
        let callable = try GalleryLoader.loadMetadata().filter(\.isBasic).filter {
            FlowCallable.verdict(for: try GalleryLoader.loadDocument(flowID: $0.flowID)).input != nil
        }.map(\.number)
        #expect(Set([82, 83, 89, 92, 94]).isSubset(of: callable))
        #expect(!callable.contains(87) && !callable.contains(88), "a chart and a printout aren't text: \(callable)")
    }
}

struct WorkflowToolNameTests {
    private func flow(_ id: String, _ title: String) -> ServedWorkflow { .init(id: id, title: title, summary: "", input: .none) }

    @Test func namesArePlainAndUnique() {
        #expect(WorkflowToolName.slug("Translate a Letter") == "translate_a_letter")
        #expect(WorkflowToolName.slug("Größe & Prüfung!") == "große_prufung" || WorkflowToolName.slug("Größe & Prüfung!").allSatisfy { $0.isASCII })
        #expect(WorkflowToolName.slug("—") == "workflow")
        #expect(WorkflowToolName.slug(String(repeating: "a", count: 200)).count == WorkflowToolName.maxLength)

        let names = WorkflowToolName.names(for: [flow("a", "Brief"), flow("b", "brief"), flow("c", "Résumé")])
        #expect(names["c"] == "resume")
        #expect(names["a"] != names["b"] && names["a"]!.hasPrefix("brief_") && names["b"]!.hasPrefix("brief_"))
    }
}

// MARK: - Running on a caller's text

struct WorkflowRunnerTests {
    private let root = FileManager.default.temporaryDirectory.appendingPathComponent("served-\(UUID().uuidString)", isDirectory: true)
    private var runs: URL { root.appendingPathComponent("runs") }

    private func source(_ rows: String) throws -> WorkflowSource {
        let folder = root.appendingPathComponent("mine", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let text = "mlxflow 0.8\n\(rows)\n"
        try text.write(to: folder.appendingPathComponent("Mine.cat"), atomically: true, encoding: .utf8)
        try "my own text".write(to: folder.appendingPathComponent("in.txt"), atomically: true, encoding: .utf8)
        try "my last result".write(to: folder.appendingPathComponent("out.txt"), atomically: true, encoding: .utf8)
        return WorkflowSource(id: "mine", title: "Mine", summary: "", text: text, folder: folder, fileName: "Mine.cat")
    }

    private func run(_ source: WorkflowSource, input: FlowCallable.Input = .file(task: "Read Text", path: "in.txt"), text: String?) async throws -> String {
        try await WorkflowRunner.run(source, input: input, text: text, root: runs, makeContext: { _, scope, home in
            let executor = RealExecutor(workspace: scope.workspace, flowID: scope.locationID, blobDirectory: home,
                                        makeModelStage: { _, _ in throw FlowError.stageFailure(row: "?", message: "no model") },
                                        installedModelIDs: [], catalog: [])
            return FlowRunner.RunContext(scope: scope, blobDirectory: home, executor: executor)
        }, progress: { _ in })
    }

    private func leftovers() -> [String] { (try? FileManager.default.contentsOfDirectory(atPath: runs.path)) ?? [] }

    @Test func usesTheCallersTextAndLeavesThePersonsFolderAlone() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let flow = try source("1. Read Text   in.txt\n2. Save Text   out.txt")
        #expect(try await run(flow, text: "Guten Tag") == "Guten Tag")
        let folder = try #require(flow.folder)
        #expect(try String(contentsOf: folder.appendingPathComponent("in.txt"), encoding: .utf8) == "my own text")
        #expect(try String(contentsOf: folder.appendingPathComponent("out.txt"), encoding: .utf8) == "my last result")
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted() == ["Mine.cat", "in.txt", "out.txt"])
        #expect(leftovers().isEmpty)
    }

    @Test func returnsTheLastTextWhenNothingIsSaved() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(try await run(source("1. Read Text   in.txt"), text: "Bonjour") == "Bonjour")
    }

    @Test func severalSavedFilesAreNamed() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let flow = try source("1. Read Text   in.txt\n2. Save Text   a.txt\n3. Save Text   b.txt (1)")
        let result = try await run(flow, text: "Hallo")
        #expect(result.contains("a.txt:\nHallo"))
        #expect(result.contains("b.txt:\nHallo"))
    }

    @Test func aFailedRunSaysSoAndNeverReturnsAnOldResult() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let flow = try source("1. Read Text   in.txt\n2. Rewrite   Qwen3 4B; \"shorter\"\n3. Save Text   out.txt")
        do { let text = try await run(flow, text: "Hallo"); Issue.record("returned \(text)") } catch let error as WorkflowRunError {
            #expect(error.sentence.hasPrefix("The workflow stopped"))
        }
        #expect(leftovers().isEmpty)
    }

    @Test func missingTextIsRefused() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let flow = try source("1. Read Text   in.txt\n2. Save Text   out.txt")
        await #expect(throws: WorkflowRunError.self) { try await run(flow, text: nil) }
        await #expect(throws: WorkflowRunError.self) { try await run(flow, text: "") }
    }

    @Test func aPathOutsideTheCopyIsRefused() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let flow = try source("1. Read Text   ../in.txt\n2. Save Text   out.txt")
        await #expect(throws: (any Error).self) { try await run(flow, input: .file(task: "Read Text", path: "../in.txt"), text: "x") }
    }
}

// MARK: - `/mcp`

private final class Probe: @unchecked Sendable {
    private let lock = NSLock()
    private var _served: [ServedWorkflow] = [.init(id: "one", title: "Shout", summary: "Shouts.", input: .file(task: "Read Text", path: "in.txt"))]
    private var _started = 0, _cancelled = 0
    var served: [ServedWorkflow] { get { lock.withLock { _served } } set { lock.withLock { _served = newValue } } }
    var started: Int { lock.withLock { _started } }
    var cancelled: Int { lock.withLock { _cancelled } }
    func start() { lock.withLock { _started += 1 } }
    func cancel() { lock.withLock { _cancelled += 1 } }
}

struct MCPEndpointTests {
    private let probe = Probe()

    /// "slow" runs until it is cancelled; anything else is shouted back.
    private func environment(_ endpoint: MCPEndpoint = MCPEndpoint(patience: .milliseconds(100), keepAlive: .milliseconds(50))) -> ServeEnvironment {
        let probe = probe
        return ServeEnvironment(
            servedModelIDs: { [] }, installed: { InstalledModelIndex(entries: []) }, appleFoundationReadiness: { nil }, created: 0,
            workflows: WorkflowToolsBox(WorkflowTools(list: { probe.served }, run: { _, text, progress in
                probe.start()
                progress(WorkflowStep(number: 1, total: 2, name: "Read Text"))
                if text == "bad" { throw WorkflowRunError("It broke.") }
                if text == "slow" {
                    do { try await Task.sleep(for: .seconds(30)) } catch { probe.cancel(); throw error }
                }
                if text == "late" { try await Task.sleep(for: .milliseconds(400)) }
                return (text ?? "").uppercased()
            })), mcp: endpoint)
    }

    private struct Answer { let status: Int; let headers: [String: String]; let text: String
        func header(_ name: String) -> String? { headers.first { $0.key.caseInsensitiveCompare(name) == .orderedSame }?.value } }

    private func reply(_ env: ServeEnvironment, _ method: String = "POST", _ body: String = "", headers: [String: String] = [:],
                       origin: String? = nil, host: String = "127.0.0.1:1212") async -> ServeReply {
        let all = ["Host": host, "Content-Type": "application/json", "Accept": "application/json, text/event-stream"].merging(headers) { $1 }
        let head = ServeRequestHead(method: method, path: "/mcp", host: host, origin: origin, transferEncoding: nil,
                                    contentLength: "\(body.utf8.count)")
        return await ServeAPI.handle(head: head, headers: all.map { (name: $0.key, value: $0.value) }, guard: RequestGuard(port: 1212),
                                     environment: env, body: { Data(body.utf8) })
    }

    private func answer(_ reply: ServeReply) async -> Answer {
        switch reply {
        case .full(let response): return Answer(status: response.status, headers: response.headers, text: String(decoding: response.body, as: UTF8.self))
        case .stream(let status, let headers, let bytes):
            var data = Data()
            for await chunk in bytes { data.append(contentsOf: chunk) }
            return Answer(status: status, headers: headers, text: String(decoding: data, as: UTF8.self))
        }
    }

    /// A request that carries its own version (2026-07-28), as Claude Code sends it.
    private func alone(_ env: ServeEnvironment, _ method: String, _ params: String = "", name: String? = nil) async -> ServeReply {
        let meta = #""_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"t","version":"1"},"io.modelcontextprotocol/clientCapabilities":{}}"#
        var headers = ["MCP-Protocol-Version": "2026-07-28", "Mcp-Method": method]
        headers["Mcp-Name"] = name
        return await reply(env, "POST", #"{"jsonrpc":"2.0","id":1,"method":"\#(method)","params":{\#(params.isEmpty ? "" : params + ",")\#(meta)}}"#, headers: headers)
    }

    private func call(_ text: String, tool: String = "shout") -> String { #""name":"\#(tool)","arguments":{"text":"\#(text)"}"# }

    private func open(_ env: ServeEnvironment) async throws -> [String: String] {
        let first = await answer(reply(env, "POST", #"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#))
        #expect(first.status == 200)
        let session = ["Mcp-Session-Id": try #require(first.header("Mcp-Session-Id")), "MCP-Protocol-Version": "2025-06-18"]
        #expect(await answer(reply(env, "POST", #"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, headers: session)).status == 202)
        return session
    }

    private func eventually(_ what: Comment, _ check: () async -> Bool) async {
        for _ in 0..<100 { if await check() { return }; try? await Task.sleep(for: .milliseconds(50)) }
        Issue.record(what)
    }

    @Test func theGuardComesFirst() async {
        let env = environment()
        #expect(await answer(reply(env, "POST", "{}", origin: "http://evil.test")).status == 403)
        #expect(await answer(reply(env, "GET", host: "evil.test:1212")).status == 403)
        #expect(await answer(reply(env, "OPTIONS")).status == 403)
        #expect(await answer(reply(env, "POST", String(repeating: "[", count: 500))).status == 400)
        #expect(probe.started == 0)
    }

    @Test func aRequestOnItsOwnListsAndRuns() async {
        let env = environment()
        let list = await answer(alone(env, "tools/list"))
        #expect(list.status == 200 && list.text.contains(#""name":"shout""#), "\(list)")
        #expect(list.text.contains(#""required":["text"]"#))
        let run = await answer(alone(env, "tools/call", call("hallo"), name: "shout"))
        #expect(run.status == 200 && run.text.contains("HALLO"), "\(run)")
        #expect(await env.mcp.sessionCount == 0)
    }

    @Test func aSessionListsRunsAndEnds() async throws {
        let env = environment()
        let session = try await open(env)
        let list = await answer(reply(env, "POST", #"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, headers: session))
        #expect(list.text.contains(#""name":"shout""#), "\(list)")
        let run = await answer(reply(env, "POST", #"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{\#(call("hallo"))}}"#, headers: session))
        #expect(run.text.contains("HALLO"), "\(run)")
        #expect((200..<300).contains(await answer(reply(env, "DELETE", headers: session)).status))
        #expect(await env.mcp.sessionCount == 0)
        #expect(await answer(reply(env, "POST", #"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#, headers: session)).status == 404)
    }

    @Test func failuresAreToolErrorsInPlainWords() async {
        let env = environment()
        let bad = await answer(alone(env, "tools/call", call("bad"), name: "shout"))
        #expect(bad.text.contains("It broke.") && bad.text.contains(#""isError":true"#), "\(bad)")
        let unknown = await answer(alone(env, "tools/call", call("x", tool: "nope"), name: "nope"))
        #expect(unknown.text.contains("Unknown tool"), "\(unknown)")
    }

    @Test func aWorkflowSwitchedOffIsGoneAtOnce() async {
        let env = environment()
        _ = await answer(alone(env, "tools/list"))
        probe.served = []
        #expect(await answer(alone(env, "tools/call", call("hallo"), name: "shout")).text.contains("Unknown tool"))
        #expect(probe.started == 0)
    }

    @Test func aSlowAnswerKeepsTheConnectionAlive() async {
        let slow = await answer(alone(environment(), "tools/call", call("late"), name: "shout"))
        #expect(slow.status == 200 && slow.text.hasPrefix(": keep-alive"), "\(slow)")
        #expect(slow.text.contains("event: message\ndata: {") && slow.text.contains("LATE"))
    }

    @Test func leavingStopsTheRunInBothKindsOfClient() async throws {
        let env = environment()
        let session = try await open(env)
        for (index, sessionHeaders) in [nil, session].enumerated() {
            do {
                let pending: ServeReply = if let sessionHeaders {
                    await reply(env, "POST", #"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{\#(call("slow"))}}"#, headers: sessionHeaders)
                } else { await alone(env, "tools/call", call("slow"), name: "shout") }
                guard case .stream(_, _, let bytes) = pending else { Issue.record("not a stream"); return }
                await eventually("the run never started") { probe.started == index + 1 }
                let reader = Task { for await _ in bytes {} }
                try await Task.sleep(for: .milliseconds(100))
                reader.cancel()
            }
            await eventually("client \(index) left and its run went on") { probe.cancelled == index + 1 }
            await eventually("the call is still booked") { await env.mcp.callCount == 0 }
        }
        #expect(await env.queue.runningCount == 0)
    }

    @Test func stoppingTheServerStopsRunsAndSessions() async throws {
        let env = environment()
        _ = try await open(env)
        let pending = await alone(env, "tools/call", call("slow"), name: "shout")
        await eventually("the run never started") { probe.started == 1 }
        await env.mcp.shutdown()
        await eventually("the run went on") { probe.cancelled == 1 }
        #expect(await env.mcp.sessionCount == 0)
        withExtendedLifetime(pending) {}
        #expect(await answer(alone(env, "tools/list")).status == 200)             // and it can start again
    }

    @Test func runsWaitTheirTurnAndAFullLineSaysBusy() async throws {
        var env = environment()
        env.queue = ServeQueue(globalCap: 1, perModelDepth: 0)
        let first = await alone(env, "tools/call", call("slow"), name: "shout")
        await eventually("the run never started") { probe.started == 1 }
        let second = await answer(alone(env, "tools/call", call("hallo"), name: "shout"))
        #expect(second.text.contains("busy"), "\(second)")
        withExtendedLifetime(first) {}
        await env.mcp.shutdown()
    }

    @Test func abandonedSessionsMakeRoom() async throws {
        let env = environment(MCPEndpoint(limit: 2))
        let oldest = try await open(env)
        for _ in 0..<3 { _ = try await open(env) }
        #expect(await env.mcp.sessionCount == 2)
        #expect(await answer(reply(env, "POST", #"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, headers: oldest)).status == 404)

        let idle = environment(MCPEndpoint(idleLimit: .milliseconds(50)))
        _ = try await open(idle)
        try await Task.sleep(for: .milliseconds(150))
        _ = try await open(idle)
        #expect(await idle.mcp.sessionCount == 1)
    }

    @Test func connectedClientsHearThatTheListChanged() async throws {
        let env = environment()
        let session = try await open(env)
        guard case .stream(_, _, let bytes) = await reply(env, "GET", headers: session.merging(["Accept": "text/event-stream"]) { $1 }) else {
            Issue.record("GET isn't a stream"); return
        }
        let heard = Task { () -> Bool in
            for await chunk in bytes where String(decoding: chunk, as: UTF8.self).contains("tools/list_changed") { return true }
            return false
        }
        try await Task.sleep(for: .milliseconds(100))
        await env.mcp.toolsChanged()
        let limit = Task { try await Task.sleep(for: .seconds(5)); heard.cancel() }
        #expect(await heard.value)
        limit.cancel()
    }

    @Test func theLogHoldsNoNameAndNoText() async {
        let env = environment()
        _ = await answer(alone(env, "tools/call", call("geheim"), name: "shout"))
        let lines = env.requestLog.entries
        #expect(lines.count == 1 && lines.first?.model == "workflow" && lines.first?.status == 200)
        #expect(!"\(lines)".lowercased().contains("geheim") && !"\(lines)".contains("shout"))
    }
}

// MARK: - Settings, switches, setup text

@MainActor private final class FakeHost: WorkflowHosting {
    var refused: Set<String> = []
    func verdict(for id: String) -> FlowCallable.Verdict { refused.contains(id) ? .refused(["No."]) : .callable(.none) }
    func workflow(for id: String) -> ServedWorkflow? {
        refused.contains(id) ? nil : ServedWorkflow(id: id, title: id, summary: "", input: .none)
    }
    func run(_ id: String, text: String?, progress: @escaping @Sendable (WorkflowStep) -> Void) async throws -> String { "ran \(id)" }
}

@MainActor @Suite(.serialized)
struct ServeWorkflowSwitchTests {
    private func controller() -> LocalServerController {
        let defaults = UserDefaults(suiteName: "workflows-\(UUID().uuidString)")!
        let server = LocalServer(settings: ServeSettings(), defaults: nil, listenPort: 0)
        return LocalServerController(server: server, defaults: defaults, installed: { InstalledModelIndex(entries: []) },
                                     appleFoundation: { nil }, catalogLoaded: { true }, evict: { _ in })
    }

    @Test func settingsKeepTheSwitchesAndReadOldFiles() throws {
        let settings = ServeSettings().serving("m", true).servingFlow("f", true).settingPort(1300)
        let back = try JSONDecoder().decode(ServeSettings.self, from: JSONEncoder().encode(settings))
        #expect(back == settings && back.servedFlowIDs == ["f"] && back.servedModelIDs == ["m"])
        #expect(try JSONDecoder().decode(ServeSettings.self, from: Data(#"{"port":1212,"servedModelIDs":["m"]}"#.utf8)).servedFlowIDs.isEmpty)
        #expect(settings.servingFlow("f", false).servedFlowIDs.isEmpty)
    }

    @Test func aWorkflowAloneRunsTheServerAndTheLastOneStopsIt() async {
        LocalServerGate.overrideForTesting = true
        defer { LocalServerGate.overrideForTesting = nil }
        let c = controller(), host = FakeHost()
        c.attach(workflows: host)
        #expect(!c.isRunning && c.servedWorkflows.isEmpty)                       // off until switched on
        host.refused = ["bad"]
        await c.setWorkflowServed("bad", true)
        #expect(!c.isRunning && !c.isServingWorkflow("bad"))
        await c.setWorkflowServed("good", true)
        #expect(c.isRunning && c.servedWorkflows.map(\.id) == ["good"])
        #expect(c.statusSentence.hasPrefix("Serving 1 workflow at 127.0.0.1:"))
        host.refused.insert("good")                                             // its model was uninstalled, say
        await c.refreshWorkflows()
        #expect(!c.isRunning && c.isServingWorkflow("good"))                     // the choice is kept
        host.refused = []
        await c.refreshWorkflows()
        #expect(c.isRunning)
        await c.setWorkflowServed("good", false)
        #expect(!c.isRunning && c.servedWorkflows.isEmpty)
    }

    @Test func aClosedGateServesNothing() async {
        LocalServerGate.overrideForTesting = false
        defer { LocalServerGate.overrideForTesting = nil }
        let c = controller()
        c.attach(workflows: FakeHost())
        await c.setWorkflowServed("good", true)
        #expect(!c.isRunning && c.servedWorkflows.isEmpty && c.server.settings.servedFlowIDs.isEmpty)
    }

    @Test func theCountsReadAsWords() {
        #expect(LocalServerPolicy.servedText(models: 2, workflows: 0) == "2 models")
        #expect(LocalServerPolicy.servedText(models: 0, workflows: 1) == "1 workflow")
        #expect(LocalServerPolicy.servedText(models: 1, workflows: 3) == "1 model and 3 workflows")
    }

    @Test func setupBlocksPointAtTheAddress() throws {
        for client in MCPSnippets.Client.allCases {
            #expect(MCPSnippets.text(for: client, port: 1300).contains("http://127.0.0.1:1300/mcp"))
        }
        let cursor = try JSONSerialization.jsonObject(with: Data(MCPSnippets.text(for: .cursor, port: 1212).utf8)) as? [String: Any]
        #expect(cursor?["mcpServers"] != nil)
    }
}
