import Testing
import Foundation
@testable import MLXUIKit

/// FX-5 (SH-F42; SPEC-Q268): a row that names a provider model is sent only when its task is a frame task, Generate or a
/// decider. Any other task is refused by name before the readiness check and before a prompt is built, so a Redact row
/// can't send unredacted text off the Mac. The executor is a recording mock behind `ProviderAvailability.executorOverride`;
/// no test sets a key, reads one or makes a request.
@Suite(.serialized)
struct CatFlowProviderTaskGuardTests {

    private final class RecordingExecutor: ProviderExecuting, @unchecked Sendable {
        private(set) var calls = 0
        func generate(instructions: String, prompt: String, maxTokens: Int, temperature: Double) async throws -> String {
            calls += 1
            return "ship"
        }
    }

    private static let providers = ["claude-sonnet @ anthropic", "deepseek-v4-flash @ deepseek", "gpt-5.6-luna @ openai"]
    private static let refusedTasks = ["Redact", "Transcribe", "Text to Table", "Extract Structured", "Describe Image", "Embed"]

    private func realExecutor() -> RealExecutor {
        RealExecutor(
            workspace: FlowWorkspace(root: FileManager.default.temporaryDirectory),
            flowID: "fx5",
            blobDirectory: FileManager.default.temporaryDirectory,
            makeModelStage: { _, _ in throw StageError.unsupportedModel(id: "unused", kind: .llm) },
            installedModelIDs: [],
            catalog: [])
    }

    private func providerRef(_ display: String) throws -> ProviderModelRef {
        guard case .runnable(.provider(let ref), _, _) = CatalogBridge.resolve(display, catalog: []) else {
            Issue.record("\(display) doesn't resolve to a provider slot")
            throw FlowError.stageFailure(row: "fx5", message: "unresolved")
        }
        return ref
    }

    private let input = Asset(items: [Item(kind: .text, value: "Rufen Sie Frau Müller an: 0151 234 567.",
                                           path: nil, sourceText: nil)])

    private func run(_ row: Row) async -> (error: String?, calls: Int) {
        let mock = RecordingExecutor()
        ProviderAvailability.executorOverride = mock
        defer { ProviderAvailability.executorOverride = nil }
        do {
            _ = try await realExecutor().execute(path: "1", row: row, inputs: [input])
            return (nil, mock.calls)
        } catch {
            return (String(describing: error), mock.calls)
        }
    }

    // MARK: - refused

    @Test func aTaskThatIsNotAFrameGenerateOrDeciderIsRefusedOnEveryProvider() async throws {
        for display in Self.providers {
            let ref = try providerRef(display)
            for task in Self.refusedTasks {
                let result = await run(Row(task: task, model: display, settings: nil))
                let expected = String(describing: FlowError.stageFailure(
                    row: "1", message: "\(display) runs on \(ref.providerName)'s servers, and \(task) isn't sent to a "
                        + "provider in this app. Pick a model on this Mac."))
                #expect(result.error == expected, "\(display) / \(task): \(result.error ?? "no error")")
                #expect(result.calls == 0, "\(display) / \(task) reached the provider")
            }
        }
    }

    @Test func theRefusalComesBeforeTheReadinessMessage() async throws {
        for display in Self.providers {
            let result = await run(Row(task: "Redact", model: display, settings: nil))
            #expect(result.error?.contains("isn't sent to a provider in this app") == true, "\(display)")
            #expect(result.error?.contains("Add your") != true, "\(display)")
        }
    }

    @Test func theMessageNamesTheProviderAsTheBridgeWritesIt() throws {
        #expect(try providerRef("claude-sonnet @ anthropic").providerName == "anthropic")
        #expect(try providerRef("deepseek-v4-flash @ deepseek").providerName == "deepseek")
        #expect(try providerRef("gpt-5.6-luna @ openai").providerName == "openai")
    }

    /// No LAN manifest is bundled, so the sentence is built from a manifest made here: the endpoint URL is the provider name.
    @Test func aLANRowReadsWithTheEndpointAsTheProvider() {
        let manifest = CuratedManifest(id: "macstudio/qwen3-32b", display: "qwen3-32b @ http://mac-studio.local:8080",
                                       kind: "provider", egress: "lan", settings: [:], resources: nil)
        let ref = ProviderModelRef(manifest: manifest, readiness: .ready)
        #expect(RealExecutor.providerTaskRefusal(ref, task: "Embed")
                == "qwen3-32b @ http://mac-studio.local:8080 runs on http://mac-studio.local:8080's servers, and Embed "
                + "isn't sent to a provider in this app. Pick a model on this Mac.")
    }

    // MARK: - still served

    /// Whatever the Keychain holds, a served task is never refused as a task: with no key it stops at the readiness
    /// message and the mock isn't called; with one it goes on to the mock.
    private func expectServed(_ row: Row, display: String) async throws {
        let ref = try providerRef(display)
        let result = await run(row)
        #expect(result.error?.contains("isn't sent to a provider in this app") != true, "\(row.task ?? "") \(display)")
        if case .needsSetup(let reason, _) = ref.readiness {
            #expect(result.error?.contains(reason) == true, "\(row.task ?? "") \(display): \(result.error ?? "no error")")
            #expect(result.calls == 0)
        }
    }

    @Test func framesGenerateAndDecidersStillTakeTheirOwnPath() async throws {
        for display in Self.providers {
            for task in ["Summarize", "Answer", "Generate"] {
                try await expectServed(Row(task: task, model: display, settings: nil), display: display)
            }
            try await expectServed(Row(task: "Gate", model: display, settings: "\"Ready to ship?\"",
                                       tags: ["ship", "hold"]), display: display)
            try await expectServed(Row(task: "Decide", model: display, settings: "\"Which?\"",
                                       tags: ["ship", "hold"]), display: display)
        }
    }

    @Test func aMockedKeyedProviderStillAnswersAFrameRow() async throws {
        // The ready path is covered with a key in `CatFlowRemoteModelsTests`; here only that the guard lets a frame through.
        let ref = try providerRef("claude-sonnet @ anthropic")
        guard case .ready = ref.readiness else { return }
        let result = await run(Row(task: "Answer", model: "claude-sonnet @ anthropic", settings: nil))
        #expect(result.error == nil)
        #expect(result.calls == 1)
    }

    // MARK: - bundled flow and help

    @Test func theBundledProviderFlowStillChecksClean() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let text = try String(contentsOf: repository.appendingPathComponent("MLXUI/Resources/Gallery/44-FrontierEscalate.cat"),
                              encoding: .utf8)
        #expect(text.contains("@ anthropic") && text.contains("Answer"))
        let issues = FlowValidator.checkFlow(try CatParser.parseForValidation(text),
                                             registry: CuratedManifest.installedFlowRegistry())
        #expect(issues.map(\.code) == [])
    }

    @Test func noOtherBundledFlowNamesAProvider() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["BasicGallery", "Gallery", "Workspaces"] {
            let directory = repository.appendingPathComponent("MLXUI/Resources/\(folder)")
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                if Self.providers.contains(where: text.contains) { users.append(file) }
            }
        }
        #expect(users == ["44-FrontierEscalate.cat"], "\(users)")
    }
}
