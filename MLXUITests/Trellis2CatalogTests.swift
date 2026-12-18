import Foundation
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM1 (`RSI/DelegateTrellis2Backlog.md`): the catalog entry exists before the native port, and nothing can
/// install or run it until AM3 pins its files and AM4e registers the module.
@MainActor
struct Trellis2CatalogTests {
    static let hfID = "appautomaton/trellis2-mlx-8bit"

    private func entry() throws -> ModelEntry {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let section = try #require(catalog.sidebarSections.first { $0.id == "images-videos" })
        #expect(section.domainIds.contains("image-to-3d"))
        let domain = try #require(catalog.domains.first { $0.id == "image-to-3d" })
        return try #require(domain.allModels.first { $0.hfModelId == Self.hfID })
    }

    @Test func imageTo3DEntryCarriesTheProvisionalSizes() throws {
        let model = try entry()
        #expect(model.displayName == "TRELLIS.2")
        #expect(model.source == .mlx)
        #expect(model.modelType == .mesh)
        #expect(model.architecture == "TRELLIS.2")
        #expect(model.license == "MIT / DINOv3")
        // The 512-pipeline file set at revision a1cc385, not the whole 11.25 GB repository.
        #expect(model.downloadSizeGB == 6.673)
        // The measured peak of the Python reference, pending AM-T's native measurement.
        #expect(model.ramGB == 15.4)
        #expect(model.ramGB >= model.downloadSizeGB)
        #expect(model.contextWindow == nil)
        #expect(model.speedTokensPerSec == nil)
        #expect(model.benchmarks == nil)
        let variant = try #require(model.variants?.first)
        #expect(model.variants?.count == 1)
        #expect(variant.hfModelId == model.hfModelId)
        #expect(variant.qualityPercent == 100)
        #expect(variant.downloadSizeGB == model.downloadSizeGB)
        #expect(variant.ramGB == model.ramGB)
    }

    @Test func installAndRunStayUnavailableUntilThePort() throws {
        let model = try entry()
        #expect(model.runnerKind == .unsupported)
        #expect(ModelSupport.unsupportedReason(for: model) != nil)
        #expect(ModelSupport.installationUnavailableReason(for: model) != nil)
        // Without its pinned components the installer would fetch the whole repository, RMBG-2.0 included.
        #expect(ModelFileSelector.pinnedComponents(for: Self.hfID) == nil)
    }

    @Test func installRequestIsIgnoredWhileUnavailable() throws {
        let model = try entry()
        let manager = InstallManager(store: ModelStore(baseDirectory: FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-am1-" + UUID().uuidString)))
        manager.install(model)
        #expect(manager.modelStates[model.id] == nil)
    }

    @Test func otherImageTo3DEntriesAreUnaffected() throws {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let domain = try #require(catalog.domains.first { $0.id == "image-to-3d" })
        let splat = try #require(domain.allModels.first { $0.hfModelId == "mlx-community/tripo_splat_mlx" })
        #expect(ModelSupport.installationUnavailableReason(for: splat) == nil)
        #expect(ModelSupport.unsupportedReason(for: splat) == nil)
    }
}
