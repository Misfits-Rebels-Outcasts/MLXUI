import Testing
import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
@testable import MLXUIKit

/// FX-9b (SH-Q18, SPEC-Q270): the image tools hand their output on carrying the source photo's name, so `Save Images`' `{name}` is
/// "rot", not the tool's scratch `img-<uuid>`, after Resize, Watermark and the rest. Temporary folders and `FlowCacheStore(root:)` only.
@Suite(.serialized)
struct CatFlowImageToolsCarryNameTests {

    nonisolated static let flow = "f"

    private func scratch() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx9b-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func image(_ type: UTType, red: CGFloat = 1, side: Int = 8) throws -> Data {
        let context = try #require(CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4,
                                             space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(srgbRed: red, green: 0.3, blue: 0.1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: side, height: side))
        let picture = try #require(context.makeImage())
        let data = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, picture, nil)
        try #require(CGImageDestinationFinalize(destination))
        return data as Data
    }

    private func written(_ folder: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
    }

    private func workspace(_ base: URL) throws -> (FlowWorkspace, URL) {
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let directory = workspace.directory(for: Self.flow)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return (workspace, directory)
    }

    private func photos(_ directory: URL) throws {
        let folder = directory.appendingPathComponent("bilder")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try image(.png).write(to: folder.appendingPathComponent("rot.png"))
        try image(.png, red: 0).write(to: folder.appendingPathComponent("blau.png"))
        try image(.png, red: 0.5, side: 2).write(to: directory.appendingPathComponent("logo.png"))
    }

    private func run(_ text: String, base: URL, workspace: FlowWorkspace, store: FlowCacheStore,
                     lines: inout [FlowEvent]) async throws {
        let doc = try CatParser.parse(text)
        let blobs = base.appendingPathComponent("blobs")
        let real = RealExecutor(workspace: workspace, flowID: Self.flow, blobDirectory: blobs,
                                makeModelStage: { _, _ in throw FlowError.unsupportedTask(row: "-", task: "model") },
                                installedModelIDs: [], catalog: [])
        let caching = CachingExecutor(inner: real, store: store, cacheTier: "real", catalog: [], runSeed: 0,
                                      workspace: workspace, flowID: Self.flow)
        let context = FlowRunner.RunContext(flowID: Self.flow, workspace: workspace, blobDirectory: blobs, executor: caching)
        for await event in FlowRunner().run(doc, context: context) { lines.append(event) }
    }

    private func isCacheHit(_ event: FlowEvent) -> Bool { if case .cacheHit = event { return true }; return false }
    private func isFailure(_ event: FlowEvent) -> Bool { if case .failed = event { return true }; return false }

    /// Runs `text` twice over a real cache and returns what `out` holds after each run.
    private func twice(_ text: String, out: String, prepare: (URL) throws -> Void) async throws -> ([String], [String]) {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        try prepare(directory)
        let store = FlowCacheStore(root: base.appendingPathComponent("cache"))
        var first: [FlowEvent] = [], second: [FlowEvent] = []
        try await run(text, base: base, workspace: workspace, store: store, lines: &first)
        let one = written(directory.appendingPathComponent(out))
        try await run(text, base: base, workspace: workspace, store: store, lines: &second)
        let two = written(directory.appendingPathComponent(out))
        #expect((first + second).filter(isFailure).isEmpty, "\((first + second).filter(isFailure))")
        #expect(second.contains(where: isCacheHit), "premise: the second run is served from the cache")
        return (one, two)
    }

    // MARK: - through the real cache

    @Test func resizeAndWatermarkKeepTheNameOnTheFirstRunAndOnACacheHit() async throws {
        let text = """
        mlxflow 0.8
        1. Read Images   bilder/
        2. <each prep; on_error=skip>   [image] -> [image]
             1. Resize      (input:1)   max=4
             2. Watermark               logo.png
        3. Save Images   web/; naming="{name}-web{ext}"
        """
        let (one, two) = try await twice(text, out: "web") { try photos($0) }
        #expect(one == ["blau-web.png", "rot-web.png"])
        #expect(two == ["blau-web.png", "rot-web.png"])
    }

    @Test func aConvertToJpegInTheChainGivesJpg() async throws {
        let text = """
        mlxflow 0.8
        1. Read Images   bilder/
        2. <each prep; on_error=skip>   [image] -> [image]
             1. Resize      (input:1)   max=4
             2. Convert                 format=jpeg
             3. Watermark               logo.png
        3. Save Images   web/; naming="{name}-web{ext}"
        """
        let (one, two) = try await twice(text, out: "web") { try photos($0) }
        // Watermark writes PNG after the Convert; the name follows the written type, so end the chain on the Convert instead.
        #expect(one == two)
        let jpegLast = """
        mlxflow 0.8
        1. Read Images   bilder/
        2. <each prep; on_error=skip>   [image] -> [image]
             1. Watermark   (input:1)   logo.png
             2. Convert                 format=jpeg
        3. Save Images   web/; naming="{name}-web{ext}"
        """
        let (a, b) = try await twice(jpegLast, out: "web") { try photos($0) }
        #expect(a == ["blau-web.jpg", "rot-web.jpg"])
        #expect(b == ["blau-web.jpg", "rot-web.jpg"])
    }

    @Test func aJpegSourceFollowsTheWrittenType() async throws {
        func prepare(_ directory: URL) throws {
            let folder = directory.appendingPathComponent("bilder")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try image(.jpeg).write(to: folder.appendingPathComponent("foto.jpg"))
        }
        let asJpeg = "mlxflow 0.8\n1. Read Images   bilder/\n2. Resize   max=4; format=jpeg\n3. Save Images   web/; naming=\"{name}-web{ext}\"\n"
        let (a, b) = try await twice(asJpeg, out: "web", prepare: prepare)
        #expect(a == ["foto-web.jpg"])
        #expect(b == ["foto-web.jpg"])
        let asPng = "mlxflow 0.8\n1. Read Images   bilder/\n2. Resize   max=4\n3. Save Images   png/; naming=\"{name}-web{ext}\"\n"
        let (c, d) = try await twice(asPng, out: "png", prepare: prepare)
        #expect(c == ["foto-web.png"])
        #expect(d == ["foto-web.png"])
    }

    @Test func gallery21SavesTheStemOfEachPhoto() async throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let text = try String(contentsOf: repository.appendingPathComponent("MLXUI/Resources/Gallery/21-PhotoWebPrep.cat"),
                              encoding: .utf8)
        let (one, two) = try await twice(text, out: "vacation-web") { directory in
            let folder = directory.appendingPathComponent("vacation")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try image(.jpeg).write(to: folder.appendingPathComponent("blau.jpg"))
            try image(.png).write(to: folder.appendingPathComponent("rot.png"))
            try image(.png, red: 0, side: 2).write(to: directory.appendingPathComponent("logo.png"))
        }
        print("GALLERY21B first run \(one); second run \(two)")
        // Watermark writes PNG, so the carried type is `.png` whatever the photo was.
        #expect(one == ["blau-web.png", "rot-web.png"])
        #expect(two == ["blau-web.png", "rot-web.png"])
    }

    // MARK: - the helper and the seven tools

    @Test func theCarriedNameRules() throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        func item(_ file: String, name: String? = nil) -> Item {
            Item(kind: .image, value: nil, path: base.appendingPathComponent(file), sourceText: nil, originalName: name)
        }
        let png = base.appendingPathComponent("img-1.png"), jpeg = base.appendingPathComponent("img-1.jpeg")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "rot.png"), written: png) == "rot.png")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "foto.JPG"), written: jpeg) == "foto.JPG")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "foto.jpeg"), written: jpeg) == "foto.jpeg")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "foto.jpg"), written: png) == "foto.png")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "rot.png"), written: jpeg) == "rot.jpg")
        #expect(ImageTools.carriedName(from: item("x.bin", name: "scan"), written: png) == "scan.png")
        #expect(ImageTools.carriedName(from: item("foto.jpg"), written: png) == "foto.png")
        #expect(ImageTools.carriedName(from: item("x.bin"), written: png) == nil)
        #expect(ImageTools.carriedName(from: nil, written: png) == nil)
        #expect(ImageTools.carriedName(from: Item(kind: .image, value: "t", path: nil, sourceText: nil), written: png) == nil)
    }

    @Test func eachImageToolSetsTheCarriedName() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        try image(.png).write(to: directory.appendingPathComponent("logo.png"))
        let copy = directory.appendingPathComponent("x.bin")
        try image(.png).write(to: copy)
        let input = Asset(items: [Item(kind: .image, value: nil, path: copy, sourceText: nil, originalName: "rot.png")])
        let f = Self.flow
        let tools: [(String, any AssetStage)] = [
            ("Resize", ResizeTool(workspace: workspace, flowID: f, settings: "max=4")),
            ("Crop", CropTool(workspace: workspace, flowID: f, settings: "box=0,0,4,4")),
            ("Convert", ConvertTool(workspace: workspace, flowID: f, settings: "format=png")),
            ("Watermark", WatermarkTool(workspace: workspace, flowID: f, settings: "logo.png")),
            ("Overlay Text", OverlayTextTool(workspace: workspace, flowID: f, settings: "text=Hallo")),
            ("Detect Edges", DetectEdgesTool(workspace: workspace, flowID: f, settings: "method=sobel")),
            ("Detect Pose", DetectPoseTool(workspace: workspace, flowID: f, settings: "")),
        ]
        for (name, tool) in tools {
            do {
                let out = try await tool.run(input) { _ in }
                #expect(out.items.first?.originalName == "rot.png", "\(name)")
                #expect(out.items.first?.path?.lastPathComponent != "rot.png", "\(name): the scratch file keeps its own name")
            } catch {
                // Detect Pose needs a person in the picture; the others must run.
                #expect(name == "Detect Pose", "\(name): \(error)")
                // Vision finds no person in a flat test picture, so Detect Pose is covered by the source scan below.
            }
        }
    }

    /// Detect Pose needs a person Vision can see, which no small generated picture has: check that it, like the other six, builds its
    /// output through the shared helper.
    @Test func everyImageToolBuildsItsOutputThroughTheSharedHelper() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let tools = repository.appendingPathComponent("MLXUI/FlowKit/Tools")
        let image = try String(contentsOf: tools.appendingPathComponent("ImageTools.swift"), encoding: .utf8)
        let vision = try String(contentsOf: tools.appendingPathComponent("VisionTools.swift"), encoding: .utf8)
        #expect(image.components(separatedBy: "ImageTools.outputItem(out, from: input)").count - 1 == 5)
        #expect(vision.components(separatedBy: "ImageTools.outputItem(url, from: input)").count - 1 == 2)
        #expect(!vision.contains("Item(kind: .image, value: nil, path: url, sourceText: nil)"))
    }

    @Test func theCacheKeyDoesNotReadTheCarriedName() throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let file = base.appendingPathComponent("a.bin")
        try image(.png).write(to: file)
        let plain = Asset(items: [Item(kind: .image, value: nil, path: file, sourceText: nil)])
        let named = Asset(items: [Item(kind: .image, value: nil, path: file, sourceText: nil, originalName: "rot.png")])
        let key = { (asset: Asset) in
            try CacheKey.cacheKey(task: "Resize", model: nil, settings: "max=4", inputs: [asset], realism: "real")
        }
        #expect(try key(plain) == key(named))
    }
}
