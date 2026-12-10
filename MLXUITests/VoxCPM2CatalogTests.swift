import Testing
@testable import MLXUIKit

@MainActor
struct VoxCPM2CatalogTests {
    static let display = "VoxCPM2 4-bit"

    @Test func catalogResolvesToGenericTTSAndKeepsKokoroAsDefault() throws {
        let entry = try ModelSmoke.catalogEntry(VoxCPM2Checkpoint.repository)
        let kokoro = try ModelSmoke.catalogEntry("mlx-community/Kokoro-82M-bf16")
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(entry.displayName == Self.display)
        #expect(entry.runnerKind == .tts)
        #expect(entry.architecture == "VoxCPM2")
        #expect(entry.license == "apache-2.0")
        #expect(entry.downloadSizeGB == 2.30)
        #expect(entry.ramGB == 8.7)
        #expect(entry.variants?.first?.ramGB == entry.ramGB)
        #expect(entry.variants?.count == 1)
        #expect(registry.bestModule(for: entry)?.sdk.id == "mlx-audio-tts")

        let bridge = try #require(CatalogBridge.entry(for: Self.display))
        let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
        #expect(bridge.pinnedID == VoxCPM2Checkpoint.repository)
        #expect(manifest.tasks == ["Speak"])
        #expect(manifest.settings.isEmpty)
        let document = try CatParser.parse("mlxflow 0.8\n1. Speak VoxCPM2 4-bit")
        let row = try #require(document.rows.first)
        #expect(RowSettingKeys.menu(for: row, catalog: [entry]).isEmpty)

        let spec = try #require(ModelToolSpec.spec(named: "speak"))
        let catalog = [entry, kokoro]
        let ids: Set<String> = [entry.id, kokoro.id]
        #expect(CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: ids,
                                          claimableModelIDs: ids, totalRAMGB: 19) == .ready(kokoro))
        #expect(CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: [entry.id],
                                          claimableModelIDs: ids, totalRAMGB: 19) == .ready(entry))
        let cold = ModelToolRuntime(catalog: catalog, installedModelIDs: [], claimableModelIDs: ids, totalRAMGB: 19) { _, _ in
            fatalError("Candidate discovery must not create an executor")
        }
        #expect(ModelToolRunner.candidates(for: spec, excluding: kokoro.id, runtime: cold).contains { $0.id == entry.id })
    }

    @Test func installerSelectsCompletePinnedSynthesisPayload() throws {
        let files = try #require(ModelFileSelector.pinnedComponents(for: VoxCPM2Checkpoint.repository))
        #expect(Set(files.map(\.path)) == [
            "config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        ])
        #expect(Set(files.map(\.revision)) == ["dc9e5c187858da5f4a13dc4c247e297339216381"])
        #expect(files.reduce(0) { $0 + $1.bytes } == 2_300_904_017)
    }
}
