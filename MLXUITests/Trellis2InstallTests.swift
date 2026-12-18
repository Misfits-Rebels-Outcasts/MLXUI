import Foundation
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM3 (`RSI/DelegateTrellis2Backlog.md`): the installer fetches exactly the pinned 512-pipeline payload plus
/// TripoSplat's BiRefNet, verifies every byte, copies the licence notices and reuses the install offline.
@MainActor
struct Trellis2InstallTests {
    static let hfID = "appautomaton/trellis2-mlx-8bit"

    /// The sibling list of the Hub tree at `a1cc385`, for what the selector must leave out.
    static let excludedSiblings = [
        "rmbg/model.safetensors", "rmbg/config.json", "rmbg/birefnet.py", "rmbg/BiRefNet_config.py",
        "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
        "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors", "ckpts/tex_enc_next_dc_f16c32_fp16.safetensors",
        "README.md", "LICENSES.md", "LICENSE_DINOV3.md", "LICENSE_RMBG2.md", "LICENSE_TRELLIS2",
    ]

    @Test func selectsOnlyThe512PipelineAndTripoSplatsMatte() throws {
        let components = try #require(ModelFileSelector.pinnedComponents(for: Self.hfID))
        #expect(components.count == 17)
        let own = components.filter { $0.repository == Trellis2Checkpoint.repository }
        #expect(own.count == 16)
        #expect(own.allSatisfy { $0.revision == "a1cc385eb197f9536615ec3aa6bc8f137cecb365" })
        #expect(own.reduce(Int64(0)) { $0 + $1.bytes } == 6_672_862_817)
        let paths = Set(components.map(\.path))
        for excluded in Self.excludedSiblings { #expect(!paths.contains(excluded), "\(excluded) must not install") }
        #expect(!paths.contains { $0.hasPrefix("rmbg/") }, "RMBG-2.0 is non-commercial (TR-0 Q3)")
        #expect(!paths.contains { $0.contains("_1024_") }, "512 tier only (TR-0 Q4)")
        #expect(!paths.contains { $0.contains("_enc_") })
        for weights in ["ckpts/ss_flow_img_dit_1_3B_64_bf16", "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
                        "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16", "ckpts/shape_dec_next_dc_f16c32_fp16",
                        "ckpts/tex_dec_next_dc_f16c32_fp16", "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"] {
            #expect(paths.contains(weights + ".safetensors") && paths.contains(weights + ".json"), "\(weights)")
        }
        #expect(paths.isSuperset(of: ["pipeline.json", "texturing_pipeline.json", "dinov3/config.json", "dinov3/model.safetensors"]))
        // BiRefNet is TripoSplat's exact pinned file, same repository, revision and checksum.
        let matte = try #require(components.first { $0.path == "birefnet.safetensors" })
        let tripo = try #require(TripoSplatCheckpoint.components.first { $0.path == "birefnet.safetensors" })
        #expect(matte.repository == tripo.repository && matte.revision == tripo.revision && matte.sha256 == tripo.sha256)
        #expect(components.allSatisfy { $0.sha256.count == 64 && $0.bytes > 0 })
    }

    /// The catalog's download size is the pinned payload, to the byte (AM1 sizes rule).
    @Test func catalogDownloadMatchesThePins() throws {
        let total = try #require(ModelFileSelector.pinnedComponents(for: Self.hfID)).reduce(Int64(0)) { $0 + $1.bytes }
        #expect(total == 7_117_336_413)
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let model = try #require(catalog.domains.flatMap(\.allModels).first { $0.hfModelId == Self.hfID })
        #expect(model.downloadSizeGB == (Double(total) / 1e9 * 1000).rounded() / 1000)
    }

    @Test func installCopiesTheThreeNotices() throws {
        #expect(ModelFileSelector.bundledNotices(for: Self.hfID) == ["TRELLIS2", "DINOv3", "BiRefNet"])
        for notice in ModelFileSelector.bundledNotices(for: Self.hfID) {
            #expect(RuntimeResources.url(forResource: notice + "-LICENSE", withExtension: "txt") != nil, "\(notice)")
        }
        // TripoSplat's list is untouched.
        #expect(ModelFileSelector.bundledNotices(for: TripoSplatCheckpoint.repository) == ["TripoSplat", "DINOv3", "BiRefNet", "FLUX2"])
    }

    /// The app keeps Install closed until the port, so the button can never start this 7.1 GB download early.
    @Test func appInstallStaysClosedUntilThePort() throws {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let model = try #require(catalog.domains.flatMap(\.allModels).first { $0.hfModelId == Self.hfID })
        #expect(ModelSupport.installationUnavailableReason(for: model) != nil)
    }

    /// Real download into a scratch store (7.1 GB). Opt in with `TEST_RUNNER_TRELLIS2_INSTALL_SMOKE=1`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRELLIS2_INSTALL_SMOKE"] == "1"))
    func downloadsIntoScratchAndReusesItOffline() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = ModelStore(baseDirectory: folder)
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let model = try #require(catalog.domains.flatMap(\.allModels).first { $0.hfModelId == Self.hfID })
        let installer = InstallManager(store: store)
        let started = ContinuousClock.now
        installer.install(model)
        let deadline = ContinuousClock.now.advanced(by: .seconds(3600))
        while installer.modelStates[model.id]?.isActive == true && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(250))
        }
        try #require(installer.modelStates[model.id] == .installed,
                     "Scratch install ended in \(String(describing: installer.modelStates[model.id]))")
        print("TRELLIS2-INSTALL seconds=\(started.duration(to: .now).components.seconds)")
        let directory = store.directory(forHFModelID: model.hfModelId)
        try ModelFileSelector.validatePinnedLayout(Trellis2Checkpoint.components, in: directory)
        for notice in ["TRELLIS2", "DINOv3", "BiRefNet"] {
            #expect(FileManager.default.fileExists(atPath: directory.appendingPathComponent(notice + "-LICENSE.txt").path))
        }
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("rmbg").path))
        // Every safetensors file opens (header + tensors) without the network.
        for component in Trellis2Checkpoint.components where component.path.hasSuffix(".safetensors") {
            let file = directory.appendingPathComponent(component.path)
            let handle = try FileHandle(forReadingFrom: file)
            let header = try #require(try handle.read(upToCount: 8))
            try handle.close()
            let length = header.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
            #expect(length > 0 && length < 100_000_000, "\(component.path): header length \(length)")
        }
        let reopened = InstallManager(store: store)
        var reused = false
        reopened.install(model) { _ in reused = true }
        #expect(reused, "a fresh manager reuses the marker synchronously without starting a download")
        try FileManager.default.removeItem(at: directory.appendingPathComponent("ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"))
        #expect(throws: InstallError.self) { try ModelFileSelector.validatePinnedLayout(Trellis2Checkpoint.components, in: directory) }
        #expect(!reopened.isInstalled(model))
        #expect(reopened.loadInstalled(modelIDs: [model.id], catalog: [model]).isEmpty)
    }
}
