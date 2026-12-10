import Foundation
import Testing
@testable import MLXUIKit

@MainActor
struct InklingInstallTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXUI_TEST_INKLING_INSTALL"] == "1"))
    func coldInstallResumesOnceAndAReopenedInstallerReusesIt() async throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let models = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
            .domains.flatMap(\.allModels)
        let model = try #require(models.first { $0.hfModelId == InklingEngine.repository && $0.modelType == .vision })
        let adapter = Installer(model: model, scratch: scratch)
        let coordinator = ModelInstallCoordinator()
        coordinator.installer = adapter
        defer { coordinator.cancelAll() }

        let task = Task {
            await coordinator.request(
                ModelInstallNeed(toolName: "describe_image", modelDisplayName: model.displayName,
                                 modelID: model.id, downloadGB: model.downloadSizeGB, license: model.license),
                conversationID: nil)
        }
        let offerDeadline = ContinuousClock.now.advanced(by: .seconds(5))
        while coordinator.cards.isEmpty, ContinuousClock.now < offerDeadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        let card = try #require(coordinator.cards.first)
        try #require(card.phase == .offering, "Install card ended in \(card.phase)")
        coordinator.startDownload(card.id)
        let deadline = ContinuousClock.now.advanced(by: .seconds(900))
        while coordinator.cards.first?.phase == .downloading, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(250))
        }
        try #require(coordinator.cards.first?.phase == .installed,
                     "Install card ended in \(String(describing: coordinator.cards.first?.phase))")
        let resumed = await task.value
        #expect(resumed)
        #expect(adapter.finishedCount == 1)
        coordinator.toolResumed("describe_image")
        #expect(coordinator.cards.isEmpty)

        let reopened = InstallManager(store: adapter.store)
        var reused = 0
        reopened.install(model) { _ in reused += 1 }
        #expect(reused == 1)
        let directory = adapter.store.directory(forHFModelID: model.hfModelId)
        try ModelFileSelector.validatePinnedLayout(InklingCheckpoint.components, in: directory)
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("mtp.safetensors").path))
        print("Inkling cold install resumed once and reused the pinned marker after reopening.")
    }

    private final class Installer: ModelInstalling {
        let model: ModelEntry
        let store: ModelStore
        let manager: InstallManager
        let scratch: URL
        private(set) var finishedCount = 0

        init(model: ModelEntry, scratch: URL) {
            self.model = model
            self.scratch = scratch
            let store = ModelStore(baseDirectory: scratch)
            self.store = store
            manager = InstallManager(store: store)
        }

        func entry(forModelID id: String) -> ModelEntry? { model.id == id ? model : nil }
        func state(of entry: ModelEntry) -> InstallState {
            manager.isInstalled(entry) ? .installed : manager.modelStates[entry.id] ?? .idle
        }
        func start(_ entry: ModelEntry) { manager.install(entry) }
        func cancel(_ entry: ModelEntry) { manager.cancel(entry) }
        func installFinished(_ entry: ModelEntry) { finishedCount += 1 }
        func changed(_ entry: ModelEntry) async { try? await Task.sleep(for: .milliseconds(200)) }
        func availableDiskGB() -> Double {
            let capacity = try? scratch.resourceValues(forKeys: [.volumeAvailableCapacityKey])
                .volumeAvailableCapacity
            return Double(capacity ?? 0) / 1_000_000_000
        }
    }
}
