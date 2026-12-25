import CoreGraphics
import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// Granite Docling without its weights: how a page is cut up, the prompt, the Markdown, and who claims it.
@MainActor
struct GraniteDoclingTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == GraniteDoclingCheckpoint.repository })
    }

    // MARK: Page

    @Test func aPageIsCutIntoTilesOfTheClosestShape() {
        typealias Grid = GraniteDoclingPage.Grid
        #expect(GraniteDoclingPage.grid(width: 1_240, height: 1_754) == Grid(rows: 3, columns: 2))
        #expect(GraniteDoclingPage.grid(width: 512, height: 512).tiles == 1)
        // A square needs more tiles only when it has the pixels for them.
        #expect(GraniteDoclingPage.grid(width: 2_048, height: 2_048) == Grid(rows: 5, columns: 5))
        #expect(GraniteDoclingPage.grid(width: 8_000, height: 500) == Grid(rows: 1, columns: 16))
        // Wide and detailed: up to 54 tiles.
        let wide = GraniteDoclingPage.grid(width: 6_000, height: 4_000)
        #expect(wide.rows * wide.columns > 32 && wide.rows * wide.columns <= 54)
    }

    /// The ids are the tokenizer's own answer for the published prompt (`tokenizers`, 2026-12-25).
    @Test func thePromptMatchesTheTokenizer() {
        let image = GraniteDoclingPage.image
        #expect(GraniteDoclingPage.prompt(.init(rows: 1, columns: 1), perTile: 1)
            == [100264, 882, 100265, 100328, 100867, image, 198, 100326, 100257, 198, 100264, 78191, 100265])
        #expect(GraniteDoclingPage.prompt(.init(rows: 2, columns: 2), perTile: 1)
            == [100264, 882, 100265, 100328, 100867, image, 100328, 100868, image, 198, 100328, 100883, image, 100328, 100884, image, 271,
                100328, 100333, image, 100328, 100326, 100257, 198, 100264, 78191, 100265])
        let largest = GraniteDoclingPage.prompt(.init(rows: 6, columns: 9), perTile: 256)
        #expect(largest.count { $0 == image } == 55 * 256)
        #expect(largest.count + GraniteDoclingStage.maxTokens < 32_768)
    }

    @Test func resizingKeepsFlatColourAndEdges() throws {
        let flat = GraniteDoclingPage.resized(MLXArray.full([30, 20, 3], values: MLXArray(Float(77))), width: 7, height: 50)
        #expect(flat.shape == [50, 7, 3])
        #expect(try MLXErrorGuard.read(flat.reshaped(-1), as: Float.self).allSatisfy { $0 == 77 })
        // Black above white, halved: still black above white.
        let half = concatenated([MLXArray.zeros([32, 8, 3]), MLXArray.full([32, 8, 3], values: MLXArray(Float(255)))])
        let small = try MLXErrorGuard.read(GraniteDoclingPage.resized(half, width: 4, height: 32)[0..., 0, 0], as: Float.self)
        #expect(small[10] == 0 && small[21] == 255)
    }

    @Test func neighbouringPatchesAreJoined() throws {
        let x = MLXArray((0 ..< 16).map(Float.init), [1, 16, 1])
        let joined = try MLXErrorGuard.read(GraniteDoclingPath.joined(x, factor: 2).reshaped(-1), as: Float.self)
        #expect(joined == [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])
    }

    // MARK: Markdown

    @Test func headingsTextAndFurniture() {
        let markup = """
        <doclang><page_header><layer value="furniture"/><location value="1"/>Bulletin</page_header><heading level="1"><location value="3"/>Report</heading>\
        <text><location value="9"/>Up by <bold>14.2 </bold>percent, H<subscript>2</subscript>O &amp; a < b</text></doclang>
        """
        #expect(DocLangMarkdown.convert(markup) == "Bulletin\n\n# Report\n\nUp by **14.2** percent, H<sub>2</sub>O & a < b")
    }

    @Test func tablesKeepTheirColumnsWhenCellsAreJoined() {
        let markup = """
        <table><location value="1"/><caption>Table 1</caption><ched/>Ship<ched/>July<lcel/><nl/><ucel/><ched/>In<ched/>Out<nl/>\
        <fcel/>Cargo|bulk<fcel/>112<ecel/><nl/></table>
        """
        #expect(DocLangMarkdown.convert(markup) == """
        Table 1

        | Ship | July |  |
        | --- | --- | --- |
        |  | In | Out |
        | Cargo\\|bulk | 112 |  |
        """)
        #expect(DocLangMarkdown.convert("<table><fcel/>Delivery<fcel/>15.00<nl/></table>") == "|  |  |\n| --- | --- |\n| Delivery | 15.00 |")
    }

    @Test func listsUseThePagesOwnMarkers() {
        let markup = """
        <list><ldiv><marker>•</marker></ldiv><location value="1"/>Repair the light<ldiv/>– two motors<list class="ordered"><ldiv/>inner</list></list>\
        <list class="ordered"><ldiv><marker>4.</marker></ldiv>Close<ldiv/>5. Check<ldiv><marker>a)</marker></ldiv>Sign</list>
        """
        #expect(DocLangMarkdown.convert(markup) == "- Repair the light\n- two motors\n  1. inner\n\n4. Close\n5. Check\n- a) Sign")
    }

    @Test func formulasCodePicturesAndFields() {
        #expect(DocLangMarkdown.convert("<formula><location value=\"1\"/>a < b_1</formula>") == "$$\na < b_1\n$$")
        #expect(DocLangMarkdown.convert("<text>so <formula>x^2</formula> grows</text>") == "so $x^2$ grows")
        #expect(DocLangMarkdown.convert("<code><label value=\"Python\"/><![CDATA[if a<b:\n    <text>]]></code>") == "```python\nif a<b:\n    <text>\n```")
        #expect(DocLangMarkdown.convert("<picture><label value=\"chart\"/><caption>Figure 2</caption><text>Sales</text></picture>") == "Figure 2\n\nSales")
        #expect(DocLangMarkdown.convert("<field_item><key>Name</key><value class=\"fillable\">Ada</value></field_item>") == "Name: Ada")
        #expect(DocLangMarkdown.convert("<text><checkbox class=\"selected\"/>Yes</text>") == "[x] Yes")
    }

    @Test func brokenMarkupLosesNoWords() {
        #expect(DocLangMarkdown.convert("<doclang><text>cut <bold>short") == "cut **short**")
        #expect(DocLangMarkdown.convert("</text>stray <unknown>tag</unknown>") == "stray <unknown>tag</unknown>")
        #expect(DocLangMarkdown.convert("<doclang></doclang>") == "" && DocLangMarkdown.convert("") == "")
    }

    // MARK: Stage, catalog and routing

    private func page() throws -> Media {
        let context = try #require(CGContext(data: nil, width: 20, height: 20, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        return .image(ImageMedia(cgImage: try #require(context.makeImage())))
    }

    @Test func theStageGivesMarkdownAndRefusesAHalfReadPage() async throws {
        let done = GraniteDoclingStage(modelID: "x") { _, _ in .init(markup: "<heading level=\"2\">Hi</heading>", usedFine: false, tokens: 3, reachedLimit: false) }
        guard case .text(let text) = try await done.run(page(), progress: { _ in }) else { return #expect(Bool(false)) }
        #expect(text == "## Hi")
        let cut = GraniteDoclingStage(modelID: "x") { _, _ in .init(markup: "<text>Hi", usedFine: false, tokens: 3, reachedLimit: true) }
        await #expect(throws: GraniteDoclingError.tooLong) { try await cut.run(page(), progress: { _ in }) }
    }

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == GraniteDoclingCheckpoint.family && entry.displayName == GraniteDoclingCheckpoint.display)
        #expect(entry.runnerKind == .ocr && entry.license == "apache-2.0")
        let bytes = GraniteDoclingCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(entry.ramGB == 4.3 && EngineCache.shared.footprint(of: entry) == GraniteDoclingCheckpoint.peakBytes)
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.01)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path)
            == ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"])
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "granite-docling")
        for other in try catalog() where other.hfModelId != GraniteDoclingCheckpoint.repository {
            #expect(GraniteDoclingSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    @Test func theOCRRowOffersItButKeepsItsDefault() throws {
        let catalog = try catalog(), all = Set(catalog.map(\.id))
        #expect(TaskModels.derivedModels(for: "OCR", catalog: catalog, claimableModelIDs: all)
            .contains { $0.modelEntry?.hfModelId == GraniteDoclingCheckpoint.repository })
        #expect(TaskModels.defaultModel(forTask: "OCR", catalog: catalog, claimableModelIDs: all) == "GLM-OCR")
    }

    @Test func chatCanUseItButKeepsItsDefault() throws {
        let catalog = try catalog(), all = Set(catalog.map(\.id)), mine = try entry()
        let spec = try #require(ModelToolSpec.all.first { $0.task == "OCR" })
        let candidates = CapabilityResolver.orderedCandidates(task: "OCR", kinds: spec.kinds, catalog: catalog, claimableModelIDs: all)
        #expect(candidates.contains { $0.id == mine.id })
        #expect(candidates.first.map { TaskModels.displayName(for: $0) } == "GLM-OCR")
        let status = CapabilityResolver.status(for: spec, catalog: catalog, installedModelIDs: [mine.id], claimableModelIDs: all, totalRAMGB: 32)
        #expect(status == .ready(mine))
    }

    @Test func aWorkflowRowNamesItAndFindsItsSettingsFile() throws {
        let row = try #require(try CatParser.parse("mlxflow 0.8\n1. Read Image   page.png\n2. OCR   Granite Docling V2 500M\n").rows.last)
        #expect(row.model == GraniteDoclingCheckpoint.display && (row.settings ?? "").isEmpty)
        let bridge = try #require(CatalogBridge.entry(for: GraniteDoclingCheckpoint.display))
        let manifest = try #require(CuratedManifest.load(manifestFile: bridge.manifestFile))
        #expect(manifest.id == GraniteDoclingCheckpoint.repository && manifest.display == GraniteDoclingCheckpoint.display)
        #expect(manifest.tasks == ["OCR"] && manifest.settings.isEmpty)
        guard case .runnable(let slot, let equivalence, _) = CatalogBridge.resolve(GraniteDoclingCheckpoint.display, catalog: try catalog()) else {
            return #expect(Bool(false), "the row must resolve")
        }
        #expect(slot.modelEntry?.hfModelId == GraniteDoclingCheckpoint.repository && equivalence == .same)
    }
}
