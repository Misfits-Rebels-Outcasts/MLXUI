import Testing
import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
@testable import MLXUI

/// FX-9 (SM-FX-3; SPEC-Q269): `Save Images` takes `{name}` and `{ext}` from the picture's original file when the run cache handed the
/// row a `<row>.<i>.<kind>.<hash>.bin` copy, instead of saving `bild_1.bin`. Every test works in its own temporary folder, with its own
/// `FlowCacheStore(root:)`; nothing reads or writes the app's data.
@Suite(.serialized)
struct CatFlowSaveImagesOriginalNameTests {

    nonisolated static let flow = "f"

    // MARK: - fixtures

    private func scratch() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-fx9-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func image(_ type: UTType, red: CGFloat = 1) throws -> Data {
        let context = try #require(CGContext(data: nil, width: 4, height: 4, bitsPerComponent: 8, bytesPerRow: 16,
                                             space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(srgbRed: red, green: 0.3, blue: 0.1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 4, height: 4))
        let picture = try #require(context.makeImage())
        let data = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, picture, nil)
        try #require(CGImageDestinationFinalize(destination))
        return data as Data
    }

    private func png(red: CGFloat = 1) throws -> Data { try image(.png, red: red) }
    private func jpeg(red: CGFloat = 1) throws -> Data { try image(.jpeg, red: red) }

    private func save(_ settings: String, _ items: [Item], in workspace: FlowWorkspace) async throws {
        _ = try await SaveImagesTool(workspace: workspace, flowID: Self.flow, settings: settings)
            .run(Asset(items: items)) { _ in }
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

    private func item(_ url: URL, originalName: String? = nil) -> Item {
        Item(kind: .image, value: nil, path: url, sourceText: nil, originalName: originalName)
    }

    // MARK: - the item cases

    @Test func anOriginalNameGivesTheNameAndTheExtension() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let copy = directory.appendingPathComponent("x.bin")
        try png().write(to: copy)

        try await save("folder=aus; naming=\"{name}_{n}{ext}\"", [item(copy, originalName: "foto.jpeg")], in: workspace)

        #expect(written(directory.appendingPathComponent("aus")) == ["foto_1.jpeg"])
    }

    @Test func aCopyWithNoOriginalNameTakesItsExtensionFromTheBytes() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let copy = directory.appendingPathComponent("x.bin")
        try png().write(to: copy)
        let other = directory.appendingPathComponent("y.bin")
        try jpeg().write(to: other)

        try await save("folder=aus; naming=\"{name}{ext}\"", [item(copy)], in: workspace)
        try await save("folder=zwei; naming=\"{name}{ext}\"", [item(other)], in: workspace)

        #expect(written(directory.appendingPathComponent("aus")) == ["x.png"])
        #expect(written(directory.appendingPathComponent("zwei")) == ["y.jpg"])
    }

    @Test func aCopyImageIOCantReadKeepsTheBinExtension() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let copy = directory.appendingPathComponent("x.bin")
        try Data("kein Bild, nur Text".utf8).write(to: copy)

        try await save("folder=aus; naming=\"bild_{n}{ext}\"", [item(copy)], in: workspace)

        #expect(written(directory.appendingPathComponent("aus")) == ["bild_1.bin"])
    }

    @Test func aPlainFileIsNamedAsBefore() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let photo = directory.appendingPathComponent("photo.jpg")
        try png().write(to: photo)  // the bytes say PNG; a real file keeps the name it has
        let bare = directory.appendingPathComponent("scan")
        try png().write(to: bare)

        try await save("folder=aus; naming=\"{name}-web{ext}\"", [item(photo), item(bare)], in: workspace)

        #expect(written(directory.appendingPathComponent("aus")) == ["photo-web.jpg", "scan-web"])
    }

    @Test func anOriginalNameWithNoExtensionTakesTheRealOne() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let copy = directory.appendingPathComponent("x.bin")
        try png().write(to: copy)

        try await save("folder=aus; naming=\"{name}{ext}\"", [item(copy, originalName: "scan")], in: workspace)

        #expect(written(directory.appendingPathComponent("aus")) == ["scan.png"])
    }

    @Test func theRefusalOfANamingThatIsNotAPlainFileNameStillFiresAndWritesNothing() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        let copy = directory.appendingPathComponent("x.bin")
        try png().write(to: copy)

        for naming in ["", "..", "a/{name}{ext}"] {
            await #expect(throws: FlowError.self, "\(naming)") {
                try await save("folder=aus; naming=\"\(naming)\"", [item(copy, originalName: "foto.png")], in: workspace)
            }
        }
        #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("aus").path))
    }

    // MARK: - through the real cache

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

    @Test func readImagesIntoSaveImagesWritesTheRealNamesOnTheFirstRunAndOnACacheHit() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("bilder"), withIntermediateDirectories: true)
        try jpeg().write(to: directory.appendingPathComponent("bilder/blau.jpg"))
        try png().write(to: directory.appendingPathComponent("bilder/rot.png"))
        let store = FlowCacheStore(root: base.appendingPathComponent("cache"))

        for (folder, naming, expected) in [
            ("aus", "bild_{n}{ext}", ["bild_1.jpg", "bild_2.png"]),
            ("web", "{name}-web{ext}", ["blau-web.jpg", "rot-web.png"]),
        ] {
            let text = "mlxflow 0.8\n1. Read Images   bilder/\n2. Save Images   \(folder)/; naming=\"\(naming)\"\n"
            var first: [FlowEvent] = [], second: [FlowEvent] = []
            try await run(text, base: base, workspace: workspace, store: store, lines: &first)
            #expect(!first.contains(where: isFailure), "\(first)")
            #expect(written(directory.appendingPathComponent(folder)) == expected, "first run, \(naming)")

            try await run(text, base: base, workspace: workspace, store: store, lines: &second)
            #expect(!second.contains(where: isFailure), "\(second)")
            #expect(second.contains(where: isCacheHit), "premise: Read Images is served from the saved results (\(naming))")
            #expect(written(directory.appendingPathComponent(folder)) == expected, "cache hit, \(naming)")
            #expect(!written(directory.appendingPathComponent(folder)).contains { $0.hasSuffix(".bin") })
        }
    }

    /// Gallery 21's own rows (Read Images, then Resize and Watermark for each photo, then Save Images) through the real executor and
    /// cache. The image tools write their own scratch files, so `{name}` is that file's `img-<uuid>`, not the photo's name: recorded
    /// in the journal, out of scope here.
    @Test func gallery21RunsThroughTheRealExecutorAndCacheAndWritesWhatTheJournalReports() async throws {
        let base = try scratch()
        defer { try? FileManager.default.removeItem(at: base) }
        let (workspace, directory) = try workspace(base)
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("vacation"), withIntermediateDirectories: true)
        try jpeg().write(to: directory.appendingPathComponent("vacation/blau.jpg"))
        try png().write(to: directory.appendingPathComponent("vacation/rot.png"))
        try png(red: 0).write(to: directory.appendingPathComponent("logo.png"))
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let text = try String(contentsOf: repository.appendingPathComponent("MLXUI/Resources/Gallery/21-PhotoWebPrep.cat"),
                              encoding: .utf8)
        let store = FlowCacheStore(root: base.appendingPathComponent("cache"))

        var first: [FlowEvent] = [], second: [FlowEvent] = []
        try await run(text, base: base, workspace: workspace, store: store, lines: &first)
        let afterFirst = written(directory.appendingPathComponent("vacation-web"))
        try await run(text, base: base, workspace: workspace, store: store, lines: &second)
        let afterSecond = written(directory.appendingPathComponent("vacation-web"))

        let failures = (first + second).filter(isFailure)
        #expect(failures.isEmpty, "\(failures)")
        #expect(second.contains(where: isCacheHit))
        #expect(!afterFirst.isEmpty && !afterSecond.isEmpty, "first \(afterFirst), second \(afterSecond)")
        for name in afterFirst + afterSecond {
            #expect(!name.hasSuffix(".bin"), "\(name)")
        }
        print("GALLERY21 first run \(afterFirst); second run \(afterSecond)")
    }

    // MARK: - bundled flows

    @Test func theOnlyBundledFlowThatSavesImagesStillChecksClean() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        var users: [String] = []
        for folder in ["BasicGallery", "Gallery", "Workspaces"] {
            let directory = repository.appendingPathComponent("MLXUI/Resources/\(folder)")
            for file in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
            where file.hasSuffix(".cat") || file.hasSuffix(".catpipeline") {
                let text = try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
                guard text.contains("Save Images") else { continue }
                users.append(file)
                let issues = FlowValidator.checkFlow(try CatParser.parseForValidation(text),
                                                     registry: CuratedManifest.installedFlowRegistry())
                #expect(issues.map(\.code) == [], "\(file)")
            }
        }
        #expect(users == ["21-PhotoWebPrep.cat"], "\(users)")
    }
}
