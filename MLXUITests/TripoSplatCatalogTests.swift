import Foundation
import Testing
@testable import MLXUI

@MainActor
struct TripoSplatCatalogTests {
    @Test func imageTo3DPreviewIsDiscoverableBeforeInstallationIsAvailable() throws {
        let url = try #require(Bundle.main.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let section = try #require(catalog.sidebarSections.first { $0.id == "images-videos" })
        #expect(section.domainIds.contains("image-to-3d"))
        let domain = try #require(catalog.domains.first { $0.id == "image-to-3d" })
        let model = try #require(domain.allModels.first { $0.hfModelId == "mlx-community/tripo_splat_mlx" })
        #expect(model.displayName == "TripoSplat")
        #expect(model.modelType == .splat)
        #expect(model.runnerKind == .unsupported)
        #expect(ModelSupport.installationUnavailableReason(for: model) != nil)
        let variant = try #require(model.variants?.first)
        #expect(variant.hfModelId == model.hfModelId)
        #expect(variant.qualityPercent == 100)
        #expect(variant.downloadSizeGB == model.downloadSizeGB)
        #expect(variant.ramGB == model.ramGB)
    }
}
