import Foundation
import Testing
@testable import MLXUIKit

@MainActor
struct TripoSplatCatalogTests {
    @Test func imageTo3DEntryHasThePublishedCheckpointsAndNotices() throws {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url))
        let section = try #require(catalog.sidebarSections.first { $0.id == "images-videos" })
        #expect(section.domainIds.contains("image-to-3d"))
        let domain = try #require(catalog.domains.first { $0.id == "image-to-3d" })
        let model = try #require(domain.allModels.first { $0.hfModelId == "mlx-community/tripo_splat_mlx" })
        #expect(model.displayName == "TripoSplat")
        #expect(model.source == .mlx)
        #expect(model.architecture == "TripoSplat")
        #expect(model.license == "MIT / DINOv3 / Apache-2.0")
        #expect(model.description?.contains("SplatStudio reference") == true)
        #expect(model.contextWindow == nil)
        #expect(model.speedTokensPerSec == nil)
        #expect(model.benchmarks == nil)
        #expect(model.variants?.count == 1)
        for notice in ["TripoSplat", "DINOv3", "BiRefNet", "FLUX2"] {
            let url = try #require(RuntimeResources.url(forResource: notice + "-LICENSE", withExtension: "txt"))
            #expect(try String(contentsOf: url, encoding: .utf8).count > 500)
        }
        #expect(model.modelType == .splat)
        #expect(model.runnerKind == .splat)
        #expect(ModelSupport.unsupportedReason(for: model) == nil)
        #expect(TripoSplatSDK().claim(model) == .exact)
        let variant = try #require(model.variants?.first)
        #expect(variant.hfModelId == model.hfModelId)
        #expect(variant.qualityPercent == 100)
        #expect(variant.downloadSizeGB == model.downloadSizeGB)
        #expect(variant.ramGB == model.ramGB)
    }
}
