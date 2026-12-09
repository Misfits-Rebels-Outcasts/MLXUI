import Foundation
import Testing
@testable import MLXUIKit

@MainActor
struct TripoSplatInstallTests {
    @Test func selectsOnlyTheFourCommunityWeightsAndOfficialVAE() throws {
        let components = try #require(ModelFileSelector.pinnedComponents(for: "mlx-community/tripo_splat_mlx"))
        #expect(components.count == 5)
        let community = components.filter { $0.repository == TripoSplatCheckpoint.repository }
        #expect(Set(community.map(\.path)) == ["birefnet.safetensors", "dino_v3_vit_h.safetensors",
            "triposplat_fp16.safetensors", "triposplat_vae_decoder_fp16.safetensors"])
        #expect(community.allSatisfy { $0.revision == "4b8f64a28ff96c3311cf2e0f6e39a936d47b0b8b" })
        let vae = try #require(components.first { $0.repository == "black-forest-labs/FLUX.2-klein-4B" })
        #expect(vae.path == "vae/diffusion_pytorch_model.safetensors")
        #expect(vae.revision == "e7b7dc27f91deacad38e78976d1f2b499d76a294")
        #expect(components.reduce(Int64(0)) { $0 + $1.bytes } == 3_611_097_606)
    }

    @Test func sameSizeCorruptWeightFailsVerification() async throws {
        let component = PinnedComponent("sample", bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", repository: TripoSplatCheckpoint.repository,
                                                       revision: TripoSplatCheckpoint.revision)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        try Data("abc".utf8).write(to: file)
        try await component.verify(at: file)
        try Data("abd".utf8).write(to: file)
        await #expect(throws: InstallError.self) { try await component.verify(at: file) }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_INSTALL_SMOKE"] == "1"))
    func downloadsIntoScratchAndReusesItOffline() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = ModelStore(baseDirectory: folder)
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let model = try #require(catalog.domains.flatMap(\.allModels).first { $0.hfModelId == TripoSplatCheckpoint.repository })
        let installer = InstallManager(store: store)
        installer.install(model)
        let deadline = ContinuousClock.now.advanced(by: .seconds(1200))
        while installer.modelStates[model.id]?.isActive == true && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(250))
        }
        try #require(installer.modelStates[model.id] == .installed,
                     "Scratch install ended in \(String(describing: installer.modelStates[model.id]))")
        let directory = store.directory(forHFModelID: model.hfModelId)
        try ModelFileSelector.validatePinnedLayout(TripoSplatCheckpoint.components, in: directory)
        let reopened = InstallManager(store: store)
        var reused = false
        reopened.install(model) { _ in reused = true }
        #expect(reused, "a fresh manager reuses the marker synchronously without starting a download")
        try FileManager.default.removeItem(at: directory.appendingPathComponent("triposplat_vae_decoder_fp16.safetensors"))
        #expect(throws: InstallError.self) { try ModelFileSelector.validatePinnedLayout(TripoSplatCheckpoint.components, in: directory) }
        #expect(!reopened.isInstalled(model))
        #expect(!reopened.readyModelIDs(registered: [model.id], catalog: [model]).contains(model.id))
        #expect(reopened.loadInstalled(modelIDs: [model.id], catalog: [model]).isEmpty)
    }
}
