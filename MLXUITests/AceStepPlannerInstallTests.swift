import CryptoKit
import Foundation
import Testing
@testable import MLXUIKit

/// MC6-3 (R2): the planner add-on. Stub network, tiny pinned files; no real traffic and no real store.
@Suite(.serialized)
@MainActor
struct AceStepPlannerInstallTests {

    // MARK: Stub network

    final class Net: URLProtocol, @unchecked Sendable {
        nonisolated(unsafe) static var bodies: [String: Data] = [:]
        nonisolated(unsafe) static var urls: [String] = []
        nonisolated(unsafe) static var slow = false
        nonisolated(unsafe) static var status = 200
        static let lock = NSLock()
        static func reset(_ files: [String: Data]) { lock.withLock { bodies = files; urls = []; slow = false; status = 200 } }
        static var asked: [String] { lock.withLock { urls } }
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            guard let url = request.url else { return }
            let (body, slow, status) = Self.lock.withLock { () -> (Data, Bool, Int) in
                Self.urls.append(url.absoluteString)
                return (Self.bodies[url.lastPathComponent] ?? Data(), Self.slow, Self.status)
            }
            if let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: ["Content-Length": "\(body.count)"]) {
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            }
            if slow {   // one byte, then nothing until it is stopped
                client?.urlProtocol(self, didLoad: body.prefix(1))
                return
            }
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }

    static let files: [String: Data] = ["config.json": Data("{}".utf8), "tokenizer.json": Data("tokens".utf8), "model.safetensors": Data(repeating: 7, count: 5000)]

    static func pinned() -> [PinnedComponent] {
        ["config.json", "tokenizer.json", "model.safetensors"].map { name in
            let data = files[name] ?? Data()
            return PinnedComponent(name, bytes: Int64(data.count), sha256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
                                   repository: AceStepPlannerAddOn.repository, revision: AceStepPlannerAddOn.revision)
        }
    }

    struct Setup { let base: URL, store: ModelStore, installer: AceStepPlannerInstaller; var model: URL { store.directory(forHFModelID: "ACE-Step/Ace-Step1.5") } }

    static func setup(aceStep: Bool = true, freeGB: Double = 500) throws -> Setup {
        Net.reset(files)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("planner-\(UUID().uuidString)", isDirectory: true)
        let store = ModelStore(baseDirectory: base)
        if aceStep {
            try FileManager.default.createDirectory(at: store.directory(forHFModelID: "ACE-Step/Ace-Step1.5"), withIntermediateDirectories: true)
            try Data().write(to: store.installedMarker(forHFModelID: "ACE-Step/Ace-Step1.5"))
        }
        let c = URLSessionConfiguration.ephemeral
        c.protocolClasses = [Net.self]
        return Setup(base: base, store: store, installer: AceStepPlannerInstaller(store: store, session: URLSession(configuration: c), components: pinned(), availableDiskGB: { _ in freeGB }))
    }

    private func scratchIsEmpty(_ s: Setup) -> Bool {
        !FileManager.default.fileExists(atPath: s.store.downloadDirectory(forModelID: "ACE-Step--acestep-5Hz-lm-0.6B").path)
    }

    // MARK: Pins

    @Test func thePinnedFilesAreTheRecordedOnes() {
        #expect(AceStepPlannerAddOn.components.map(\.path) == ["config.json", "tokenizer.json", "model.safetensors"])
        #expect(AceStepPlannerAddOn.downloadBytes == 1_350_127_349)
        #expect(AceStepPlannerAddOn.components.allSatisfy { $0.repository == "ACE-Step/acestep-5Hz-lm-0.6B" && $0.revision == "148d8ea0225bdab342ee1ae3a354275ccd60ca80" && $0.sha256.count == 64 })
        #expect(AceStepPlannerAddOn.downloadURL(AceStepPlannerAddOn.components[0])?.absoluteString
            == "https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B/resolve/148d8ea0225bdab342ee1ae3a354275ccd60ca80/config.json")
    }

    /// The main install never brings the planner: its file list has nothing of it.
    @Test func theAceStepInstallDoesNotIncludeThePlanner() {
        #expect(!AceStepInstallTests.selected().contains { $0.contains("lm-0.6B") })
    }

    // MARK: Install

    @Test func onlyTheButtonDownloads() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        s.installer.refresh()
        #expect(Net.asked.isEmpty && s.installer.state == .notInstalled)
        s.installer.install()
        #expect(s.installer.isBusy)
        await s.installer.finished()
        #expect(s.installer.state == .installed)
        #expect(Net.asked == AceStepPlannerAddOn.components.compactMap { AceStepPlannerAddOn.downloadURL($0)?.absoluteString }, "the three pinned files, once each")
        for (name, data) in Self.files { #expect(try Data(contentsOf: s.model.appendingPathComponent("acestep-5Hz-lm-0.6B/\(name)")) == data) }
        #expect(scratchIsEmpty(s))
        s.installer.install()
        #expect(Net.asked.count == 3, "already installed: nothing to do")
    }

    @Test func removingAceStepRemovesThePlanner() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        s.installer.install()
        await s.installer.finished()
        let manager = InstallManager(store: s.store)
        let entry = makeEntry(id: "ACE-Step--Ace-Step1.5", downloadSizeGB: 6.33, hfModelId: "ACE-Step/Ace-Step1.5")
        manager.uninstall(entry, catalog: [entry], installedModelIDs: [entry.id])
        s.installer.refresh()
        #expect(!FileManager.default.fileExists(atPath: s.model.path))
        #expect(s.installer.state == .notInstalled)
    }

    @Test func aDamagedDownloadIsRefusedAndLeavesNothing() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        Net.reset(Self.files.merging(["model.safetensors": Data(repeating: 8, count: 5000)]) { $1 })   // right size, wrong bytes
        s.installer.install()
        await s.installer.finished()
        guard case .failed = s.installer.state else { Issue.record("\(s.installer.state)"); return }
        #expect(!FileManager.default.fileExists(atPath: s.model.appendingPathComponent("acestep-5Hz-lm-0.6B").path) && scratchIsEmpty(s))
        Net.reset(Self.files)
        s.installer.install()   // the button again
        await s.installer.finished()
        #expect(s.installer.isInstalled)
    }

    @Test func aServerErrorIsShown() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        Net.lock.withLock { Net.status = 404 }
        s.installer.install()
        await s.installer.finished()
        guard case .failed(let message) = s.installer.state else { Issue.record("\(s.installer.state)"); return }
        #expect(!message.isEmpty && !s.installer.isInstalled && scratchIsEmpty(s))
    }

    @Test func cancelStopsAndCleansUp() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        Net.lock.withLock { Net.slow = true }
        s.installer.install()
        for _ in 0 ..< 200 where Net.asked.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        s.installer.cancel()
        #expect(s.installer.state == .notInstalled)
        for _ in 0 ..< 20 { try await Task.sleep(for: .milliseconds(10)); #expect(s.installer.state == .notInstalled) }
        #expect(scratchIsEmpty(s) && Net.asked.count == 1)
    }

    @Test func withoutAceStepOrWithoutRoomNothingIsInstalled() async throws {
        let gone = try Self.setup(aceStep: false)
        defer { try? FileManager.default.removeItem(at: gone.base) }
        gone.installer.install()
        await gone.installer.finished()
        guard case .failed = gone.installer.state else { Issue.record("\(gone.installer.state)"); return }
        #expect(!FileManager.default.fileExists(atPath: gone.model.path), "no orphan folder")

        let full = try Self.setup(freeGB: 0)
        defer { try? FileManager.default.removeItem(at: full.base) }
        full.installer.install()
        guard case .failed = full.installer.state else { Issue.record("\(full.installer.state)"); return }
        #expect(Net.asked.isEmpty, "refused before any traffic")
    }

    /// A planner folder whose weights are cut short is not "installed".
    @Test func sizesDecideWhatIsInstalled() async throws {
        let s = try Self.setup()
        defer { try? FileManager.default.removeItem(at: s.base) }
        s.installer.install()
        await s.installer.finished()
        try Data([1]).write(to: s.model.appendingPathComponent("acestep-5Hz-lm-0.6B/model.safetensors"))
        s.installer.refresh()
        #expect(s.installer.state == .notInstalled)
    }


}
