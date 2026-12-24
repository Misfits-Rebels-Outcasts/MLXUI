import Foundation
import MCP

// S4 — `/mcp`: the served workflows as MCP tools, on the Local Server's own port. This file imports the MCP SDK and
// must not import FlyingFox (both name `HTTPRequest` / `HTTPResponse`); `ServeAPI` hands it plain values, after the
// request guard has run.

nonisolated enum MCPReply: Sendable {
    case full(status: Int, headers: [String: String], body: Data)
    case stream(status: Int, headers: [String: String], body: AsyncStream<[UInt8]>)
}

/// Serves both kinds of client: those that open a session with `initialize` (Codex) get a server each, and those that
/// send every request on its own (Claude Code, protocol 2026-07-28) share one.
actor MCPEndpoint {
    /// Sessions a client abandoned (it quit without DELETE) are dropped after this long without a request or an open stream.
    static let sessionIdleLimit: Duration = .seconds(30 * 60)
    static let sessionLimit = 32
    /// Marks a request so that its tool run can be stopped when the client goes away. Set here, never by a client.
    private static let callHeader = "X-MLXUI-Call"

    private struct Session {
        let server: Server
        let transport: StatefulHTTPServerTransport
        var lastUsed: ContinuousClock.Instant
        /// Requests and event streams still open; a session in use is never dropped.
        var open = 0
    }

    private let idleLimit: Duration
    private let limit: Int
    /// How long a reply may stay undecided before this side starts an event stream, which is what notices a client
    /// that has gone away.
    private let patience: Duration
    private let keepAlive: Duration
    private var sessions: [String: Session] = [:]
    private var shared: (server: Server, transport: StatelessHTTPServerTransport)?
    private var calls: [String: Task<String, any Error>] = [:]
    /// The last few calls whose client left before the run was booked, oldest first.
    private var abandoned: [String] = []

    init(idleLimit: Duration = MCPEndpoint.sessionIdleLimit, limit: Int = MCPEndpoint.sessionLimit,
         patience: Duration = .seconds(1), keepAlive: Duration = .seconds(1)) {
        self.idleLimit = idleLimit
        self.limit = max(1, limit)
        self.patience = patience
        self.keepAlive = keepAlive
    }

    var sessionCount: Int { sessions.count }
    var callCount: Int { calls.count }

    // MARK: - Requests

    func handle(method: String, headers: [(name: String, value: String)], body: Data, port: Int,
                environment: ServeEnvironment) async -> MCPReply {
        let call = UUID().uuidString
        let fields = headers.filter { $0.name.caseInsensitiveCompare(Self.callHeader) != .orderedSame }
            + [(name: Self.callHeader, value: call)]
        let request = HTTPRequest(method: method, headerFields: fields, body: body, path: "/mcp")
        let work = Task { await self.route(request, port: port, environment: environment) }

        let acceptsEvents = request.value(forHeader: HTTPHeaderName.accept)?.contains("text/event-stream") ?? false
        guard acceptsEvents else {
            let response = await withTaskCancellationHandler { await work.value } onCancel: {
                work.cancel()
                Task { await self.abandon(call) }
            }
            return reply(response, call: call)
        }
        if let response = await Self.first(of: work, within: patience) { return reply(response, call: call) }
        return .stream(status: 200, headers: ["Content-Type": "text/event-stream", "Cache-Control": "no-cache"],
                       body: lateStream(work, call: call))
    }

    /// The served set changed: every connected client is told to ask for the tools again.
    func toolsChanged() async {
        let servers = sessions.values.map(\.server) + (shared.map { [$0.server] } ?? [])
        for server in servers { try? await server.notify(ToolListChangedNotification.message()) }
    }

    /// The Local Server stopped: stop the runs, end the sessions.
    func shutdown() async {
        for task in calls.values { task.cancel() }
        let servers = sessions.values.map(\.server) + (shared.map { [$0.server] } ?? [])
        sessions = [:]
        shared = nil
        for server in servers { await server.stop() }
    }

    // MARK: - Routing

    private func route(_ request: HTTPRequest, port: Int, environment: ServeEnvironment) async -> HTTPResponse {
        do {
            if request.statelessProtocolVersion != nil {
                return await (try await sharedTransport(port: port, environment: environment)).handleRequest(request)
            }
            await dropIdleSessions()
            if let id = request.value(forHeader: HTTPHeaderName.sessionID) {
                guard let transport = sessions[id]?.transport else {
                    return .error(statusCode: 404, .invalidRequest("This session has ended. Connect again."))
                }
                begin(id)
                let response = await transport.handleRequest(request)
                if request.method == "DELETE", (200..<300).contains(response.statusCode), let ended = sessions.removeValue(forKey: id) {
                    await ended.server.stop()
                    return response
                }
                return tracked(response, session: id)
            }
            guard request.method == "POST", Self.isInitialize(request.body) else {
                return .error(statusCode: 400, .invalidRequest("Start with an initialize request."))
            }
            guard await makeRoom() else {
                return .error(statusCode: 503, .internalError("Too many apps are connected."))
            }
            let transport = StatefulHTTPServerTransport(validators: [
                OriginValidator.localhost(port: port), AcceptHeaderValidator(mode: .requiresEventStream),
                ContentTypeValidator(), ProtocolVersionValidator(), SessionValidator(),
            ])
            let server = await makeServer(environment)
            try await server.start(transport: transport)
            let response = await transport.handleRequest(request)
            guard let id = response.headers.first(where: { $0.key.caseInsensitiveCompare(HTTPHeaderName.sessionID) == .orderedSame })?.value else {
                await server.stop()
                return response
            }
            sessions[id] = Session(server: server, transport: transport, lastUsed: .now, open: 1)
            return tracked(response, session: id)
        } catch {
            return .error(statusCode: 500, .internalError("The server couldn't answer."))
        }
    }

    private func sharedTransport(port: Int, environment: ServeEnvironment) async throws -> StatelessHTTPServerTransport {
        if let shared { return shared.transport }
        let transport = StatelessHTTPServerTransport(validators: [
            OriginValidator.localhost(port: port), AcceptHeaderValidator(mode: .requiresJSON),
            ContentTypeValidator(), ProtocolVersionValidator(),
        ])
        let server = await makeServer(environment)
        if let shared { return shared.transport }              // another request set it up while this one waited
        shared = (server, transport)
        try await server.start(transport: transport)
        return transport
    }

    private static func isInitialize(_ body: Data?) -> Bool {
        guard let body, let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else { return false }
        return object["method"] as? String == "initialize"
    }

    // MARK: - Sessions

    private func begin(_ id: String) {
        sessions[id]?.open += 1
        sessions[id]?.lastUsed = .now
    }

    private func end(_ id: String) {
        sessions[id]?.open -= 1
        sessions[id]?.lastUsed = .now
    }

    /// Counts the session as in use until the reply, stream included, is over.
    private func tracked(_ response: HTTPResponse, session id: String) -> HTTPResponse {
        guard case .stream(let events) = response.body else { end(id); return response }
        let (copy, continuation) = AsyncThrowingStream<Data, any Error>.makeStream()
        let pump = Task {
            do { for try await chunk in events { continuation.yield(chunk) } } catch {}
            continuation.finish()
            self.end(id)
        }
        continuation.onTermination = { _ in pump.cancel() }
        return HTTPResponse(statusCode: response.statusCode, headers: response.headers, body: .stream(copy))
    }

    private func dropIdleSessions() async {
        let now = ContinuousClock.now
        for (id, session) in sessions where session.open <= 0 && now - session.lastUsed > idleLimit {
            sessions[id] = nil
            await session.server.stop()
        }
    }

    /// At the limit the least recently used session that isn't in use makes way; its client gets a 404 and reconnects.
    private func makeRoom() async -> Bool {
        while sessions.count >= limit {
            guard let oldest = sessions.filter({ $0.value.open <= 0 }).min(by: { $0.value.lastUsed < $1.value.lastUsed }) else { return false }
            sessions[oldest.key] = nil
            await oldest.value.server.stop()
        }
        return true
    }

    // MARK: - Tools

    private func makeServer(_ environment: ServeEnvironment) async -> Server {
        let server = Server(name: MCPServerIdentity.name, version: MCPServerIdentity.version, capabilities: [.tools(listChanged: true)])
        await server.setHandler(for: ListTools.self) { _, _ in
            let workflows = await environment.workflows.value.list()
            let names = WorkflowToolName.names(for: workflows)
            return .init(tools: workflows.map { Self.tool($0, name: names[$0.id] ?? $0.id) })
        }
        await server.setHandler(for: CallTool.self) { [weak self] params, context in
            guard let self else { throw CancellationError() }
            let workflows = await environment.workflows.value.list()
            let names = WorkflowToolName.names(for: workflows)
            guard let workflow = workflows.first(where: { names[$0.id] == params.name }) else {
                throw MCPError.invalidParams("Unknown tool: \(params.name)")
            }
            let started = environment.now()
            let status: Int
            let result: CallTool.Result
            do {
                let text = try await self.call(workflow, text: params.arguments?["text"]?.stringValue, context: context,
                                               environment: environment)
                (status, result) = (200, .text(text))
            } catch is CancellationError {
                Self.log(499, started, context, environment)
                throw CancellationError()
            } catch {
                let sentence = (error as? WorkflowRunError)?.sentence ?? "The workflow couldn't run. \(FlowErrorDisplay.sentence(for: error))"
                (status, result) = (error as? WorkflowRunError == Self.busy ? 503 : 422, .error(sentence))
            }
            Self.log(status, started, context, environment)
            return result
        }
        return server
    }

    static let busy = WorkflowRunError("This Mac is busy with other requests. Try again shortly.")

    private static func tool(_ workflow: ServedWorkflow, name: String) -> Tool {
        let schema: Value
        switch workflow.input {
        case .none:
            schema = ["type": "object", "properties": [:]]
        case .file(let task, _):
            let what = switch task {
            case "Read CSV": "The table to work on, as CSV text with a header row."
            case "Read JSON": "The data to work on, as JSON text."
            default: "The text to work on."
            }
            schema = ["type": "object", "properties": ["text": ["type": "string", "description": .string(what)]],
                      "required": ["text"]]
        }
        return Tool(name: name, description: workflow.summary, inputSchema: schema, title: workflow.title,
                    annotations: [.readOnly, .openWorld(false)])
    }

    /// One run at a time, in the same line as chat requests: two models on one GPU is worse than waiting.
    private func call(_ workflow: ServedWorkflow, text: String?, context: Server.HandlerContext,
                      environment: ServeEnvironment) async throws -> String {
        let id = context.httpRequest?.value(forHeader: Self.callHeader) ?? UUID().uuidString
        guard !abandoned.contains(id) else { throw CancellationError() }
        let step = StepBox()
        let run = Task {
            guard let ticket = await environment.queue.reserve(model: "workflow") else { throw Self.busy }
            do {
                try await environment.queue.waitTurn(ticket)
                let result = try await environment.workflows.value.run(workflow.id, text) { step.value = $0 }
                await environment.queue.release(ticket)
                return result
            } catch {
                await environment.queue.release(ticket)
                throw error
            }
        }
        calls[id] = run
        // Sent only to a client that asked for progress. The count of seconds always rises, as the protocol wants.
        let ticker = Task {
            var seconds = 0.0
            while (try? await Task.sleep(for: .seconds(1))) != nil {
                seconds += 1
                try? await context.reportProgress(seconds, message: step.value?.sentence ?? "Waiting for this Mac to be free")
            }
        }
        defer { ticker.cancel(); calls[id] = nil }
        return try await withTaskCancellationHandler { try await run.value } onCancel: { run.cancel() }
    }

    private nonisolated final class StepBox: @unchecked Sendable {
        private let lock = NSLock()
        private var step: WorkflowStep?
        var value: WorkflowStep? {
            get { lock.withLock { step } }
            set { lock.withLock { step = newValue } }
        }
    }

    /// Metadata only (rule 13): that a workflow ran, never which one or what it was given.
    private static func log(_ status: Int, _ started: Date, _ context: Server.HandlerContext, _ environment: ServeEnvironment) {
        environment.requestLog.record(RequestLogEntry(
            time: started, userAgent: context.httpRequest?.value(forHeader: "User-Agent"), model: "workflow",
            promptTokens: nil, completionTokens: nil, durationSeconds: environment.now().timeIntervalSince(started),
            status: status, toolsIgnored: false))
    }

    // MARK: - Replies

    /// The client went away. The SDK stops a call only when it is itself streaming the reply, so this side does it.
    private func abandon(_ call: String) {
        if let run = calls[call] { run.cancel(); return }
        abandoned = abandoned.suffix(63) + [call]
    }

    private func reply(_ response: HTTPResponse, call: String) -> MCPReply {
        switch response.body {
        case .empty: return .full(status: response.statusCode, headers: response.headers, body: Data())
        case .data(let data): return .full(status: response.statusCode, headers: response.headers, body: data)
        case .stream(let events):
            let (bytes, continuation) = AsyncStream<[UInt8]>.makeStream()
            let pump = Task {
                do { for try await chunk in events { continuation.yield(Array(chunk)) } } catch {}
                continuation.finish()
            }
            continuation.onTermination = { reason in
                pump.cancel()
                if case .cancelled = reason { Task { await self.abandon(call) } }
            }
            return .stream(status: response.statusCode, headers: response.headers, body: bytes)
        }
    }

    /// A reply still undecided after `patience`: an event stream with a comment every `keepAlive`, then the answer.
    private func lateStream(_ work: Task<HTTPResponse, Never>, call: String) -> AsyncStream<[UInt8]> {
        let (bytes, continuation) = AsyncStream<[UInt8]>.makeStream()
        let beat = keepAlive
        let ping = Task {
            while !Task.isCancelled {
                continuation.yield(Array(": keep-alive\n\n".utf8))
                try? await Task.sleep(for: beat)
            }
        }
        let pump = Task {
            let response = await work.value
            ping.cancel()
            switch response.body {
            case .empty: break
            case .data(let data): continuation.yield(Array("event: message\ndata: ".utf8) + Array(data) + Array("\n\n".utf8))
            case .stream(let events):
                do { for try await chunk in events { continuation.yield(Array(chunk)) } } catch {}
            }
            continuation.finish()
        }
        continuation.onTermination = { reason in
            ping.cancel()
            pump.cancel()
            guard case .cancelled = reason else { return }
            work.cancel()
            Task { await self.abandon(call) }
        }
        return bytes
    }

    /// `work`'s value if it comes within `limit`; `work` goes on either way.
    private static func first(of work: Task<HTTPResponse, Never>, within limit: Duration) async -> HTTPResponse? {
        let (stream, continuation) = AsyncStream<HTTPResponse?>.makeStream()
        let wait = Task { continuation.yield(await work.value) }
        let timer = Task { if (try? await Task.sleep(for: limit)) != nil { continuation.yield(nil) } }
        defer { wait.cancel(); timer.cancel() }
        for await value in stream { return value }
        return nil
    }
}
