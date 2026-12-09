import AppKit
import Foundation
import Testing
@testable import MLXUIKit

struct Qwen35VisionTests {
    nonisolated static let hfID = "mlx-community/Qwen3.5-0.8B-4bit"
    nonisolated static let display = "Qwen3.5 0.8B Vision"

    @Test @MainActor func catalogClaimsVisionAndOffersTheNamedSlot() throws {
        let catalog = try JSONDecoder().decode(
            BrowserData.self, from: Data(contentsOf: ModelSmoke.repoRoot.appendingPathComponent("MLXUI/Resources/browser.json"))
        ).domains.flatMap(\.allModels)
        let entry = try #require(catalog.first { $0.hfModelId == Self.hfID })
        #expect(catalog.filter { $0.hfModelId == Self.hfID }.map(\.modelType) == [.vision])
        #expect(entry.displayName == Self.display)
        #expect(entry.architecture == "Qwen3_5ForConditionalGeneration")
        #expect(entry.contextWindow == 262144)
        #expect(entry.downloadSizeGB == 0.65)
        #expect(entry.ramGB == 3.2)
        #expect(entry.license == "apache-2.0")
        let variants = try #require(entry.variants)
        #expect(variants.count == 1)
        #expect(variants.first?.downloadSizeGB == entry.downloadSizeGB)
        #expect(variants.first?.ramGB == entry.ramGB)
        #expect(entry.benchmarks == nil)

        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        let claimable = Set(catalog.filter { registry.bestModule(for: $0) != nil }.map(\.id))
        #expect(registry.bestModule(for: entry)?.sdk.id == "vlm")
        let bridge = try #require(CatalogBridge.entry(for: Self.display))
        let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
        #expect(manifest.id == entry.hfModelId)
        #expect(manifest.tasks == ["Describe Image"])
        #expect(manifest.engine == "mlx-vlm")
        #expect(manifest.settings.isEmpty)

        let task = "Describe Image"
        #expect(TaskModels.defaultModel(forTask: task, catalog: catalog, claimableModelIDs: claimable) == "LFM2-VL 1.6B")
        let spec = try #require(ModelToolSpec.all.first { $0.name == "describe_image" })
        let candidates = CapabilityResolver.orderedCandidates(task: task, kinds: spec.kinds, catalog: catalog,
                                                              claimableModelIDs: claimable)
        let preferred = try #require(candidates.first)
        let cold = ModelToolRuntime(catalog: catalog, installedModelIDs: [], claimableModelIDs: claimable,
                                    totalRAMGB: 19) { blobs, _ in
            await MainActor.run { MockExecutor(blobDirectory: blobs) }
        }
        let choices = ModelToolRunner.alternatives(for: spec, excluding: preferred.id, runtime: cold)
        #expect(choices.contains { $0.id == entry.id })
        #expect(choices.contains { $0.displayName == "Inkling 2 Mini VQA" })
        #expect(CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: [entry.id],
                                          claimableModelIDs: claimable, totalRAMGB: 19) == .ready(entry))
        #expect(CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: [entry.id, preferred.id],
                                          claimableModelIDs: claimable, totalRAMGB: 19) == .ready(preferred))
    }

    @Test func installerPinsAllSingleImageFilesFromThePublishedSnapshot() throws {
        let siblings = [
            ".gitattributes", "README.md", "chat_template.jinja", "config.json", "model.safetensors",
            "model.safetensors.index.json", "preprocessor_config.json", "processor_config.json",
            "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json",
        ]
        let files = try #require(ModelFileSelector.pinnedComponents(for: Self.hfID))
        #expect(files.map(\.path) == siblings.filter { ![".gitattributes", "README.md", "video_preprocessor_config.json"].contains($0) })
        #expect(files.allSatisfy { $0.repository == Self.hfID && $0.revision == "da28692b5f139cb0ec58a356b437486b7dac7462" })
        #expect(files.reduce(0) { $0 + $1.bytes } == 652_026_758)
        #expect(files.allSatisfy { $0.sha256.count == 64 })
    }
}
