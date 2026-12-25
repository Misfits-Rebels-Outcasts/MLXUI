import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// Unlimited-SVG without its weights: the canvas, what counts as a finished and harmless drawing, the screen's model, and who claims it.
@MainActor
struct SVGTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == SVGCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, alpha: UInt8 = 255) throws -> CGImage {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for at in stride(from: 0, to: bytes.count, by: 4) { (bytes[at], bytes[at + 3]) = (alpha, alpha) }
        return try RealESRGANEngine.picture(Data(bytes), width: width, height: height, clear: alpha < 255)
    }

    // MARK: Tidying up

    /// As the model wrote it for a flowchart, 2026-12-25.
    @Test func aGroupClosedButNeverOpenedIsLeftOut() throws {
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\">\n  </g>\n  <!-- </g> <b> -->\n  <g><path d=\"M0 0H9\"/><text>a &gt; b</text></g>\n</svg>"
        let whole = try SVGEngine.checked(svg)
        #expect(whole == svg.replacingOccurrences(of: "\n  </g>\n  <!--", with: "\n  \n  <!--"))
        #expect(SVGEngine.withoutStrayEnds(whole) == whole)
        #expect(throws: SVGError.unsafe) { try SVGEngine.checked("<svg></g><script>go()</script><rect/></svg>") }
        #expect(throws: SVGError.invalid) { try SVGEngine.checked("<svg></g><g><rect/></svg>") }
    }

    @Test func theDrawingGetsThePicturesShape() {
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1024\" height=\"1024\" viewBox=\"0 0 1024 1024\"><rect width=\"5\" height=\"6\"/></svg>"
        #expect(SVGEngine.cropped(svg, width: 800, height: 400)
            == "<svg width=\"800\" height=\"400\" viewBox=\"0 256 1024 512\" xmlns=\"http://www.w3.org/2000/svg\"><rect width=\"5\" height=\"6\"/></svg>")
        #expect(SVGEngine.cropped(svg, width: 300, height: 300) == svg)
        let other = "<svg viewBox=\"0 0 800 400\"><rect/></svg>"
        #expect(SVGEngine.cropped(other, width: 800, height: 400) == other)
    }

    // MARK: The canvas

    @Test func thePictureSitsOnWhiteInAGreySquare() throws {
        let side = SVGNetwork.side
        func pixel(_ bytes: [UInt8], _ x: Int, _ y: Int) -> [UInt8] { Array(bytes[(y * side + x) * 4 ..< (y * side + x) * 4 + 3]) }
        let wide = try SVGEngine.canvas(picture(width: 40, height: 20))
        #expect(wide.count == side * side * 4)
        #expect(pixel(wide, 1_024, 100) == [127, 127, 127] && pixel(wide, 1_024, 1_940) == [127, 127, 127])
        #expect(pixel(wide, 1_024, 1_024) == [255, 0, 0] && pixel(wide, 5, 600) == [255, 0, 0])
        let clear = try SVGEngine.canvas(picture(width: 20, height: 20, alpha: 0))
        #expect(pixel(clear, 1_024, 1_024) == [255, 255, 255])
    }

    @Test func stretchingKeepsTotals() {
        for (n, count, cubic) in [(16, 32, true), (64, 128, true), (127, 255, false)] {
            let rows = SVGNetwork.resize(from: n, to: count, cubic: cubic)
            #expect(rows.count == n * count)
            for row in 0 ..< count { #expect(abs(rows[row * n ..< (row + 1) * n].reduce(0, +) - 1) < 1e-5) }
        }
        #expect(SVGNetwork.resize(from: 2, to: 4, cubic: false) == [1, 0, 0.75, 0.25, 0.25, 0.75, 0, 1])
    }

    // MARK: What it wrote

    @Test func aFinishedDrawingIsTakenOutOfTheText() throws {
        let svg = #"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><style>.a{fill:url(#g)}</style><rect class="a" width="9" height="9"/><text>A &amp; B</text></svg>"#
        #expect(try SVGEngine.checked("Here it is: \(svg)\nDone.") == svg)
        #expect(try SVGEngine.checked(#"<svg viewBox="0 0 9 9"><path d="M0 0"/></svg>"#) == #"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="M0 0"/></svg>"#)
    }

    @Test(arguments: [
        ("I can't draw that.", SVGError.invalid),
        ("<svg></svg>", .invalid),
        ("<svg><rect></svg>", .invalid),
        (#"<svg><rect width="9"/><path d="M0"#, .unfinished),
        ("<svg><script>alert(1)</script><rect/></svg>", .unsafe),
        (#"<svg><rect onclick="go()"/></svg>"#, .unsafe),
        (#"<svg xmlns:xlink="http://www.w3.org/1999/xlink"><image xlink:href="https://example.com/a.png"/></svg>"#, .unsafe),
        (#"<svg><use href="file:///etc/hosts"/></svg>"#, .unsafe),
        (#"<svg><rect style="fill:url('https://example.com/a')"/></svg>"#, .unsafe),
        ("<svg><style>@import 'https://example.com/a.css';</style><rect/></svg>", .unsafe),
        ("<svg><foreignObject><p>Hi</p></foreignObject><rect/></svg>", .unsafe),
    ])
    func anythingElseIsRefused(text: String, error: SVGError) {
        #expect(throws: error) { try SVGEngine.checked(text) }
    }

    @Test func missingFilesAreSaidPlainly() async throws {
        let photo = try picture(width: 4, height: 4)
        await #expect(throws: SVGError.notInstalled) {
            try await SVGEngine.draw(photo, variety: 0, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Screen

    @Test func chooseRedrawAndSave() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("logo-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 10, height: 10), nil)
        #expect(CGImageDestinationFinalize(target))
        let model = SVGRunModel { variety in
            SVGStage(modelID: "x", variety: variety) { _, variety, _ in
                if variety > 0 { throw SVGError.unfinished }
                return "<svg/>"
            }
        }
        #expect(!model.canRun)
        await model.choose(url)?.value
        await model.start()?.value
        #expect(model.svg == "<svg/>" && model.errorText == nil)
        #expect(model.savedName == url.deletingPathExtension().lastPathComponent)
        model.kind = .photo
        await model.start()?.value
        #expect(model.svg == nil && model.errorText == SVGError.unfinished.errorDescription, "a cut-off drawing isn't shown as a result")
    }

    @Test func thePageRunsAndLoadsNothing() {
        let page = SVGPicture.page("<svg><rect/></svg>")
        #expect(page.contains("default-src 'none'; img-src data:") && !page.contains("<rect"))
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == SVGCheckpoint.family && entry.displayName == SVGCheckpoint.display)
        #expect(entry.runnerKind == .vectorize && entry.license == "mit")
        let bytes = SVGCheckpoint.components.reduce(0) { $0 + Int64($1.bytes) }
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.count == SVGCheckpoint.components.count)
        #expect(EngineCache.shared.footprint(of: entry) == SVGCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(SVGCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "unlimited-svg")
        for other in try catalog() where other.hfModelId != SVGCheckpoint.repository {
            #expect(SVGSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    @Test func noWorkflowRowOffersItYet() throws {
        let catalog = try catalog(), claimable = Set(catalog.map(\.id))
        let own = try #require(catalog.first { $0.hfModelId == SVGCheckpoint.repository })
        for task in ["OCR", "Describe Image", "Ask Image", "Image to Markdown"] {
            let offered = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: claimable)
            #expect(!offered.contains(where: { $0.id == own.id }), "\(task)")
        }
    }
}
