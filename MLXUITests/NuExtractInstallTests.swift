import Foundation
import Testing
@testable import MLXUIKit

/// The app's own install, from Hugging Face to an extraction, relaunch and uninstall. Downloads 3.05 GB, so it is skipped
/// unless `TEST_RUNNER_MLXUI_TEST_NUEXTRACT_INSTALL_HOME` names an empty scratch home that `TEST_RUNNER_CFFIXED_USER_HOME`
/// also points at: the person's own models and registry are never touched.
@MainActor
struct NuExtractInstallTests {
    nonisolated static let home = NuExtractSamples.env["MLXUI_TEST_NUEXTRACT_INSTALL_HOME"]

    @Test(.enabled(if: home != nil, "needs an empty scratch home"))
    func installsRunsRelaunchesAndUninstalls() async throws {
        let store = ModelStore.shared
        try #require(store.baseDirectory.path.hasPrefix(try #require(Self.home) + "/"), "not the scratch home: \(store.baseDirectory.path)")
        let state = AppState()
        state.loadBrowserData()
        let model = try #require(state.browserData?.domains.flatMap { $0.allModels }.first { $0.family == "nuextract" })
        try #require(!state.installManager.isInstalled(model), "the scratch home must start empty")
        func registered() throws -> InstalledModel? {
            try JSONDecoder().decode(InstalledModels.self, from: Data(contentsOf: store.installedRegistryURL)).models[model.id]
        }

        // Download and verify.
        state.installModel(model)
        waiting: while true {
            switch state.installManager.modelStates[model.id] {
            case .installed: break waiting
            case .error(let message, _), .needsAuth(let message):
                Issue.record("install failed: \(message)")
                return
            default: try await Task.sleep(for: .milliseconds(500))
            }
        }
        let folder = store.directory(forHFModelID: model.hfModelId)
        let pins = NuExtractCheckpoint.components
        for pin in pins { try await pin.verify(at: folder.appendingPathComponent(pin.path)) }
        #expect(Set(try FileManager.default.contentsOfDirectory(atPath: folder.path)) == Set(pins.map(\.path) + [".installed"]))
        #expect(!FileManager.default.fileExists(atPath: store.downloadDirectory(forHFModelID: model.hfModelId).path))
        #expect(state.installedModelIDs.contains(model.id))
        #expect(try registered()?.path == "models/\(model.id)")
        NuExtractSamples.report("NUEXTRACT install ok: \(pins.count) files, registry \(try registered()?.sizeBytes ?? 0) bytes")

        // Resolve and extract from that folder.
        let resolved = try #require(state.registry.bestModule(for: model))
        #expect(resolved.sdk is NuExtractSDK)
        #expect(!state.installedChatModels.contains { $0.id == model.id })
        let stage = try resolved.sdk.makeStage(for: model, config: StageConfig(extractionTemplate: NuExtractSamples.template))
        guard case .text(let json) = try await stage.run(.text(NuExtractSamples.invoiceText), progress: { _ in }) else {
            Issue.record("not text")
            return
        }
        #expect(NuExtractSamples.wrongFields(in: json).isEmpty)
        NuExtractSamples.report("NUEXTRACT installed extraction: \(json)")

        // The flat config the app wrote on that first load doesn't make the install look incomplete, now or after a relaunch.
        #expect(FileManager.default.fileExists(atPath: folder.appendingPathComponent("preprocessor_config.json").path))
        for pin in pins { try await pin.verify(at: folder.appendingPathComponent(pin.path)) }
        #expect(state.installManager.isInstalled(model))
        let relaunched = AppState()
        relaunched.loadBrowserData()
        #expect(relaunched.installedModelIDs.contains(model.id))
        #expect(relaunched.flowReadyModelIDs.contains(model.id))
        #expect(relaunched.installManager.isInstalled(model))

        relaunched.uninstallModel(model)
        #expect(!FileManager.default.fileExists(atPath: folder.path))
        #expect(!relaunched.installManager.isInstalled(model))
        #expect(!relaunched.flowReadyModelIDs.contains(model.id))
        #expect(try registered() == nil)
        NuExtractSamples.report("NUEXTRACT relaunch and uninstall ok")
    }
}
