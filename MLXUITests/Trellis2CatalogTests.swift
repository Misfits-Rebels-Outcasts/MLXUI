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
        // AM3: the pinned components (512-pipeline set at a1cc385 + TripoSplat's BiRefNet), not the 11.25 GB repository.
        #expect(model.downloadSizeGB == 7.117)
        // AM-T's native measurement (owner-approved 6.4, 2026-12-19). Below the download: the models load one at a time.
        #expect(model.ramGB == 6.4)
        // Below the download, so the entry carries CAT-GUARD-1's "Floor exempt" marker (`CatalogGuardTests`).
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

    /// AM5: the module is registered, so Install and Run are available and the entry resolves to TRELLIS.2.
    @Test func installAndRunAreAvailableOnceThePortIsRegistered() throws {
        let model = try entry()
        #expect(model.runnerKind == .mesh)
        #expect(ModelSupport.unsupportedReason(for: model) == nil)
        #expect(ModelSupport.installationUnavailableReason(for: model) == nil)
        let registry = ModelRegistry()
        Trellis2Module.register(into: registry)
        #expect(registry.bestModule(for: model)?.descriptor.id == "trellis2")
    }

    /// AM5: with the model no longer held back, the pin table alone keeps RMBG-2.0 (CC BY-NC) out: the installer's default
    /// pins for this repository are exactly the TRELLIS.2 checkpoint plus BiRefNet, and none lies under `rmbg/`.
    @Test func thePinnedInstallNeverIncludesRMBG() throws {
        let model = try entry()
        let pins = try #require(ModelFileSelector.pinnedComponents(for: model.hfModelId))
        #expect(pins.map(\.path) == Trellis2Checkpoint.components.map(\.path))
        #expect(!pins.contains { $0.path.lowercased().contains("rmbg") })
        #expect(pins.contains { $0.path == "birefnet.safetensors" })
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

// AM2: the description, metadata and licence notices — every fact the detail page and Compare render.
extension Trellis2CatalogTests {

    /// Pinned so the only dashes are the sanctioned nulls: Speed (no tokens/s for a 3D model), Context, benchmarks (none
    /// published) and languages (an image model).
    @Test func metadataRendersWithNoUnsanctionedDash() throws {
        let e = try entry()
        #expect(e.descriptionSource == "curated")
        #expect(e.taskTags == ["image-to-3d", "mesh-generation"])
        #expect(e.lastUpdated == "2026-08-14")   // HF lastModified at revision a1cc385
        #expect(e.communityLikes == 1)
        #expect(e.communityDownloads != nil)
        #expect(e.formattedDownloads() != "—")
        #expect(e.speedTokensPerSec == nil)
        #expect(e.contextWindow == nil)
        #expect(e.benchmarks == nil)
        #expect(e.languages == nil)
        #expect(e.paramSize == "4B")
        #expect(e.summary?.isEmpty == false)
        #expect(DataNormalizer.normalizeArchitecture(e.architecture) == "TRELLIS.2")
        #expect(DataNormalizer.downloadSize(gb: e.downloadSizeGB) == "7.1 GB")
    }

    /// The combined licence line shows whole; the substring pass would otherwise read "mit" and drop DINOv3.
    @Test func licenceDisplaysBothComponents() throws {
        #expect(DataNormalizer.normalizeLicense(try entry().license) == "MIT / DINOv3")
        // No other entry's display moves: the exact-only key never reaches the substring pass.
        #expect(DataNormalizer.normalizeLicense("MIT") == "MIT")
        #expect(DataNormalizer.normalizeLicense("mit") == "MIT")
    }

    /// What it does, the measured reference timing, the licences (TR-0 Q1/Q3), and no claim the card doesn't make.
    @Test func descriptionStatesOutputTimingAndLicences() throws {
        let d = try #require(try entry().description)
        #expect(d.contains("GLB"))
        #expect(d.contains("5 to 8 minutes"))
        #expect(d.contains("MIT License"))
        #expect(d.contains("DINOv3 License"))
        #expect(d.contains("RMBG-2.0") && d.contains("not installed"))
        #expect(d.contains("BiRefNet"))
        for banned in ["state-of-the-art", "faster than", "benchmark", "watertight", "print-ready"] {
            #expect(!d.lowercased().contains(banned), "unsupported claim: \(banned)")
        }
    }

    /// The notices the installer copies in AM3. DINOv3's text is the one TripoSplat already ships (one file, unique names).
    @Test func licenceNoticesShipWithTheApp() throws {
        let mit = try #require(RuntimeResources.url(forResource: "TRELLIS2-LICENSE", withExtension: "txt"))
        let text = try String(contentsOf: mit, encoding: .utf8)
        #expect(text.hasPrefix("MIT License"))
        #expect(text.contains("Copyright (c) Microsoft Corporation."))
        let dino = try #require(RuntimeResources.url(forResource: "DINOv3-LICENSE", withExtension: "txt"))
        #expect(try String(contentsOf: dino, encoding: .utf8).contains("DINO Materials"))
    }
}
