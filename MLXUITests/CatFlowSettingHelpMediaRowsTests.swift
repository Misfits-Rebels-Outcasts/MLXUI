import Testing
import Foundation
import AppKit
import AVFoundation
import ImageIO
import SQLite3
@testable import MLXUIKit

/// SH-3 (`RSI/DelegateSettingHelpContracts.md`) — help for the image, video, vision, calc, file, store and index rows,
/// the human rows, `Improvise` and the triggers, and for the keys bundled flows write that no menu offers: the offline
/// readers accept every sample and do what the help says; the 22 defaults that were literals are constants with the
/// same values and behaviour (owner ruling SH-Q10, Boo, 2026-11-30); and each behaviour the help states holds. The
/// coverage, shape, citation, markdown, *Use* and no-secret rules are `CatFlowSettingHelpTests`'. Samples are German
/// or French. No model loads and nothing touches the network.
///
/// Checked by the validator alone, or by reading the cited line, because no reader runs offline here: `Improvise`'s
/// three keys (the runner is in AI Browser Pro only), `On Schedule` `at`'s misreadings (the date is private to the
/// timer), and the claims that something closes the app, which a test can't run: for those, the test shows the SQLite
/// statement the code force-tries is refused.
@MainActor
@Suite(.serialized)
struct CatFlowSettingHelpMediaRowsTests {

    static let pairs: [(task: String, key: String)] = [
        ("Resize", "max"), ("Resize", "format"), ("Crop", "box"), ("Convert", "format"),
        ("Watermark", "asset"), ("Watermark", "position"), ("Overlay Text", "text"), ("Overlay Text", "position"),
        ("Contact Sheet", "cols"), ("Contact Sheet", "size"), ("Extract Frame", "at"), ("Trim", "in"), ("Trim", "out"),
        ("Detect Edges", "method"), ("Detect Edges", "low"), ("Detect Edges", "high"), ("Range", "step"),
        ("Chart", "kind"), ("Chart", "x"), ("Chart", "y"),
        ("Read Images", "pattern"), ("Read Files", "pattern"), ("Read Files", "recursive"),
        ("Save Images", "folder"), ("Save Images", "naming"),
        ("Store Index", "name"), ("Store Index", "embedder"), ("Store Index", "normalization"),
        ("Retrieve", "top_k"), ("Retrieve", "min_score"), ("Keyword Search", "top_k"),
        ("Store Read", "path"), ("Store Read", "table"),
        ("Store Query", "path"), ("Store Query", "table"), ("Store Query", "filter"),
        ("Store Write", "path"), ("Store Write", "table"), ("Store Write", "mode"), ("Store Write", "key"),
        ("Ask Human", "wait"), ("Ask Human", "timeout"), ("Ask Human", "default"),
        ("Human Input", "wait"), ("Human Input", "timeout"), ("Human Input", "default"),
        ("Improvise", "max_actions"), ("Improvise", "timeout"), ("Improvise", "workdir"),
        ("On File", "path"), ("On File", "pattern"), ("On File", "settle"), ("On File", "max_runs"),
        ("On Schedule", "at"), ("On Schedule", "max_runs"), ("On Flow", "max_runs"),
    ]

    private static let flow = "f"

    private func catalog() throws -> [ModelEntry] { try CatFlowModelRowSettingKeysTests.catalog() }

    private func help(_ task: String, _ key: String) throws -> SettingHelp {
        try #require(SettingHelpCatalog.help(for: Row(task: task), key: key, catalog: try catalog()),
                     "\(task) / \(key)")
    }

    /// A workspace in a temporary folder, with the flow's own folder made.
    private func workspace() throws -> (FlowWorkspace, URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("catflow-sh3-\(UUID().uuidString)")
        let workspace = FlowWorkspace(root: root.appendingPathComponent("flows"))
        let directory = workspace.directory(for: Self.flow)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return (workspace, directory)
    }

    @discardableResult
    private func put(_ name: String, _ contents: String = "x", in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: url)
        return url
    }

    private func tree(_ directory: URL) -> [String] {
        ((FileManager.default.enumerator(atPath: directory.path)?.allObjects as? [String]) ?? []).sorted()
    }

    private func text(_ values: [String]) -> Asset {
        Asset(items: values.map { Item(kind: .text, value: $0, path: nil, sourceText: nil) })
    }

    private func file(_ kind: Kind, _ url: URL) -> Asset {
        Asset(items: [Item(kind: kind, value: nil, path: url, sourceText: nil)])
    }

    private func outputPath(_ asset: Asset) throws -> URL { try #require(asset.items.first?.path) }

    private func message(_ error: (any Error)?) -> String { error.map { String(describing: $0) } ?? "no error" }

    // MARK: - pictures

    private typealias Colour = (r: UInt8, g: UInt8, b: UInt8)

    private static let red: Colour = (255, 0, 0)
    private static let green: Colour = (0, 255, 0)
    private static let blue: Colour = (0, 0, 255)
    private static let white: Colour = (255, 255, 255)
    private static let black: Colour = (0, 0, 0)
    private static let grey: Colour = (128, 128, 128)

    /// A picture whose pixel (x, y), counted from the top left, is `colour(x, y)`.
    private func picture(_ width: Int, _ height: Int, _ colour: (Int, Int) -> Colour) throws -> CGImage {
        var data = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let c = colour(x, y)
                let i = (y * width + x) * 4
                data[i] = c.r
                data[i + 1] = c.g
                data[i + 2] = c.b
            }
        }
        let provider = try #require(CGDataProvider(data: Data(data) as CFData))
        return try #require(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                    bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                    provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func saved(_ image: CGImage, as format: String? = nil, in directory: URL) throws -> URL {
        try ImageTools.save(image, format: format, blobDirectory: directory, row: "test")
    }

    private struct Pixels: Equatable {
        let width: Int
        let height: Int
        let data: [UInt8]

        func at(_ x: Int, _ y: Int) -> [Int] {
            let i = (y * width + x) * 4
            return [Int(data[i]), Int(data[i + 1]), Int(data[i + 2])]
        }

        /// Whether the pixel is within the colour management's wobble of the colour.
        func isNear(_ x: Int, _ y: Int, _ colour: (r: UInt8, g: UInt8, b: UInt8)) -> Bool {
            let got = at(x, y)
            return zip(got, [Int(colour.r), Int(colour.g), Int(colour.b)]).allSatisfy { abs($0 - $1) < 70 }
        }

        func points(where test: ([Int]) -> Bool) -> [(x: Int, y: Int)] {
            var out: [(x: Int, y: Int)] = []
            for y in 0..<height {
                for x in 0..<width where test(at(x, y)) { out.append((x, y)) }
            }
            return out
        }

        /// The box around the pixels that pass, as left, top, right, bottom.
        func box(where test: ([Int]) -> Bool) -> [Int] {
            let found = points(where: test)
            guard let left = found.map(\.x).min(), let top = found.map(\.y).min(),
                  let right = found.map(\.x).max(), let bottom = found.map(\.y).max() else { return [] }
            return [left, top, right, bottom]
        }
    }

    private func pixels(_ image: CGImage) throws -> Pixels {
        let width = image.width, height = image.height
        var data = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = data.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        #expect(drawn)
        return Pixels(width: width, height: height, data: data)
    }

    private func pixels(_ url: URL) throws -> Pixels { try pixels(try ImageTools.load(url)) }

    private func size(_ url: URL) throws -> [Int] {
        let image = try ImageTools.load(url)
        return [image.width, image.height]
    }

    private func type(_ url: URL) throws -> String {
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil))
        return try #require(CGImageSourceGetType(source)) as String
    }

    /// 100 by 60: red top left, green top right, blue bottom left, white bottom right.
    private func quarters() throws -> CGImage {
        try picture(100, 60) { x, y in
            y < 30 ? (x < 50 ? Self.red : Self.green) : (x < 50 ? Self.blue : Self.white)
        }
    }

    private func one(_ tool: any AssetStage, _ input: Asset) async throws -> URL {
        try outputPath(try await tool.run(input) { _ in })
    }

    private func resize(_ settings: String, format: String? = nil) async throws -> URL {
        let (ws, dir) = try workspace()
        let input = file(.image, try saved(try quarters(), as: format, in: dir))
        return try await one(ResizeTool(workspace: ws, flowID: Self.flow, settings: settings), input)
    }

    private func crop(_ settings: String) async throws -> URL {
        let (ws, dir) = try workspace()
        let input = file(.image, try saved(try quarters(), as: "jpeg", in: dir))
        return try await one(CropTool(workspace: ws, flowID: Self.flow, settings: settings), input)
    }

    private func convert(_ settings: String) async throws -> URL {
        let (ws, dir) = try workspace()
        let input = file(.image, try saved(try quarters(), in: dir))
        return try await one(ConvertTool(workspace: ws, flowID: Self.flow, settings: settings), input)
    }

    /// A 10 by 6 red stamp at `name` on a 100 by 60 grey picture.
    private func watermark(_ settings: String, name: String = "logo.png") async throws -> URL {
        let (ws, dir) = try workspace()
        let stamp = try saved(try picture(10, 6) { _, _ in Self.red }, in: dir)
        let target = dir.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: stamp, to: target)
        let input = file(.image, try saved(try picture(100, 60) { _, _ in Self.grey }, in: dir))
        return try await one(WatermarkTool(workspace: ws, flowID: Self.flow, settings: settings), input)
    }

    private func stampBox(_ url: URL) throws -> [Int] {
        try pixels(url).box { $0[0] > 200 && $0[1] < 80 }
    }

    private func overlay(_ settings: String) async throws -> (before: Pixels, after: URL) {
        let (ws, dir) = try workspace()
        let input = try saved(try picture(200, 80) { _, _ in Self.grey }, in: dir)
        let out = try await one(OverlayTextTool(workspace: ws, flowID: Self.flow, settings: settings),
                                file(.image, input))
        return (try pixels(input), out)
    }

    /// `count` pictures of 40 by 20, red, green and blue in turn, and the labels when given.
    private func sheet(_ settings: String, count: Int = 3, labels: [String] = []) async throws -> Pixels {
        let (ws, dir) = try workspace()
        let colours = [Self.red, Self.green, Self.blue]
        let items = try (0..<count).map { index in
            Item(kind: .image, value: nil,
                 path: try saved(try picture(40, 20) { _, _ in colours[index % 3] }, in: dir), sourceText: nil)
        }
        let tool = ContactSheetTool(workspace: ws, flowID: Self.flow, settings: settings)
        let out = try await tool.run(inputs: [Asset(items: items)] + (labels.isEmpty ? [] : [text(labels)]))
        return try pixels(try outputPath(out))
    }

    /// Black left half, white right half.
    private func edges(_ settings: String) async throws -> Pixels {
        let (ws, dir) = try workspace()
        let image = try picture(40, 40) { x, y in
            x < 20 ? Self.black : (y < 20 ? Self.white : (r: 60, g: 60, b: 60))
        }
        let out = try await one(DetectEdgesTool(workspace: ws, flowID: Self.flow, settings: settings),
                                file(.image, try saved(image, in: dir)))
        return try pixels(out)
    }

    private func lit(_ pixels: Pixels) -> Int { pixels.points { $0[0] > 127 }.count }

    private func chartTable(_ columns: [String], _ rows: [[Any?]], in directory: URL) throws -> Asset {
        Asset(items: [try TableTool.tableItem(columns: columns, rows: rows, in: directory)])
    }

    private func chart(_ settings: String, columns: [String] = ["monat", "stadt", "umsatz", "betrag"],
                       rows: [[Any?]] = [["Jan", "Köln", 10, 4], ["Feb", "Bonn", 100, 3],
                                         ["Mär", "Trier", 50, 2], ["Apr", "Mainz", 70, 1]]) async throws -> Data {
        let (ws, dir) = try workspace()
        let out = try await one(ChartTool(workspace: ws, flowID: Self.flow, settings: settings),
                                try chartTable(columns, rows, in: dir))
        return try Data(contentsOf: out)
    }

    private func image(_ data: Data) throws -> Pixels {
        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        return try pixels(try #require(CGImageSourceCreateImageAtIndex(source, 0, nil)))
    }

    private static func isBar(_ c: [Int]) -> Bool { c[2] > 150 && c[0] < 120 }
    private static func isLine(_ c: [Int]) -> Bool { c[0] > 170 && c[1] < 130 && c[2] < 130 }

    // MARK: - video

    /// `seconds` of 64 by 64 video at `rate` frames a second, each frame a lighter grey than the one before.
    private func video(seconds: Int = 3, rate: Int32 = 10) async throws -> (FlowWorkspace, URL) {
        let (ws, dir) = try workspace()
        let url = dir.appendingPathComponent("film.mp4")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 64,
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
            kCVPixelBufferWidthKey as String: 64, kCVPixelBufferHeightKey as String: 64,
        ])
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        let frames = seconds * Int(rate)
        for index in 0..<frames {
            var attempts = 0
            while !input.isReadyForMoreMediaData && attempts < 400 {
                attempts += 1
                try await Task.sleep(for: .milliseconds(5))
            }
            let pool = try #require(adaptor.pixelBufferPool)
            var made: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &made)
            let buffer = try #require(made)
            CVPixelBufferLockBaseAddress(buffer, [])
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                memset(base, Int32(20 + index * 220 / frames), CVPixelBufferGetDataSize(buffer))
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            #expect(adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(index), timescale: rate)))
        }
        writer.endSession(atSourceTime: CMTime(value: CMTimeValue(frames), timescale: rate))
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed)
        return (ws, url)
    }

    private func brightness(_ ws: FlowWorkspace, _ film: URL, _ settings: String) async throws -> Int {
        let out = try await one(ExtractFrameTool(workspace: ws, flowID: Self.flow, settings: settings),
                                file(.video, film))
        return try pixels(out).at(32, 32)[0]
    }

    private func trimmedLength(_ ws: FlowWorkspace, _ film: URL, _ settings: String) async throws -> Double {
        let out = try await one(TrimTool(workspace: ws, flowID: Self.flow, settings: settings), file(.video, film))
        let asset = AVURLAsset(url: out)
        // An empty export has no duration to load.
        return (try? await asset.load(.duration).seconds) ?? 0
    }

    // MARK: - indexes and stores

    /// An index made by `Store Index` from the texts and their vectors.
    private func index(_ chunks: [String], _ vectors: [[Float]], _ settings: String,
                       in ws: FlowWorkspace, sidecar: String? = nil) async throws -> Asset {
        let blobs = ws.directory(for: Self.flow).appendingPathComponent(".vectors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        if let sidecar { try put("embedder.json", "{\"embedder\": \"\(sidecar)\"}", in: blobs) }
        let items = try vectors.enumerated().map { offset, vector in
            let url = blobs.appendingPathComponent("v\(offset).npy")
            try NpyCodec.save(vector, to: url)
            return Item(kind: .vector, value: nil, path: url, sourceText: nil)
        }
        return try await StoreIndexTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(inputs: [text(chunks), Asset(items: items)])
    }

    private func manifest(_ asset: Asset) throws -> String {
        try String(contentsOf: try outputPath(asset).appendingPathComponent("manifest.json"), encoding: .utf8)
    }

    /// Chunks at falling similarity to the query `[1, 0]`: 1, 0.9, 0.8, 0.6, 0.4, 0.2, 0.
    private func retrieve(_ settings: String) async throws -> [String] {
        let (ws, dir) = try workspace()
        let vectors: [[Float]] = [[0, 1], [1, 0], [0.9, 0.4359], [0.8, 0.6], [0.6, 0.8], [0.4, 0.9165], [0.2, 0.9798]]
        let built = try await index(["g", "a", "b", "c", "d", "e", "f"], vectors, "wissen.index", in: ws)
        let query = dir.appendingPathComponent("q.npy")
        try NpyCodec.save([1, 0], to: query)
        let out = try await RetrieveTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(inputs: [built, file(.vector, query)])
        return out.items.map { $0.value ?? "" }
    }

    private func search(_ query: String, _ settings: String) async throws -> [String] {
        let (ws, _) = try workspace()
        let chunks = ["Katze eins", "Katze zwei", "Katze drei", "Katze vier", "Katze fünf", "Katze sechs", "Maus"]
        let built = try await index(chunks, Array(repeating: [1, 0], count: chunks.count), "wissen.index", in: ws)
        let out = try await KeywordSearchTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(inputs: [built, text([query])])
        return out.items.map { $0.value ?? "" }
    }

    private static let stock = """
    {"bestand": [{"id": 1, "stadt": "Köln", "menge": 3, "notiz": "alt"},
                 {"id": 2, "stadt": "Bonn", "menge": 12, "notiz": "neu"},
                 {"id": 3, "stadt": "Trier", "menge": 20, "notiz": "leer"}]}
    """

    private struct Table: Equatable {
        var columns: [String]
        var rows: [[String]]

        func column(_ name: String) -> [String] {
            guard let index = columns.firstIndex(of: name) else { return [] }
            return rows.map { $0[index] }
        }
    }

    private func table(_ asset: Asset) throws -> Table {
        let (columns, rows) = try TableTool.readTable(from: try outputPath(asset))
        return Table(columns: columns, rows: rows.map { $0.map { TableTool.cellText($0) } })
    }

    private func sql(_ path: URL, _ statement: String) throws {
        var db: OpaquePointer?
        #expect(sqlite3_open(path.path, &db) == SQLITE_OK)
        defer { sqlite3_close(db) }
        #expect(sqlite3_exec(db, statement, nil, nil, nil) == SQLITE_OK, "\(statement)")
    }

    /// Whether SQLite refuses to prepare the statement on the file.
    private func refused(_ path: URL, _ statement: String) -> Bool {
        var db: OpaquePointer?
        guard sqlite3_open(path.path, &db) == SQLITE_OK else { return true }
        defer { sqlite3_close(db) }
        var prepared: OpaquePointer?
        let result = sqlite3_prepare_v2(db, statement, -1, &prepared, nil)
        sqlite3_finalize(prepared)
        return result != SQLITE_OK
    }

    private func sqliteStock(_ directory: URL) throws -> URL {
        let url = directory.appendingPathComponent("lager.db")
        try sql(url, "CREATE TABLE bestand(id INTEGER, stadt TEXT, menge INTEGER, notiz TEXT);"
            + "INSERT INTO bestand VALUES (1,'Köln',3,'alt'),(2,'Bonn',12,'neu'),(3,'Trier',20,NULL)")
        return url
    }

    private func read(_ settings: String, in ws: FlowWorkspace, inputs: [Asset] = []) throws -> Table {
        try table(try StoreTool.storeRead(inputs: inputs, settings: settings, workspace: ws, flowID: Self.flow))
    }

    private func query(_ settings: String, in ws: FlowWorkspace) throws -> Table {
        try table(try StoreTool.storeQuery(inputs: [], settings: settings, workspace: ws, flowID: Self.flow))
    }

    @discardableResult
    private func write(_ columns: [String], _ rows: [[Any?]], _ settings: String, in ws: FlowWorkspace,
                       more: [Asset] = []) throws -> Asset {
        let input = try chartTable(columns, rows, in: ws.directory(for: Self.flow))
        return try StoreTool.storeWrite(inputs: [input] + more, settings: settings, workspace: ws, flowID: Self.flow)
    }

    private func failure(_ body: () throws -> Void) -> String {
        do {
            try body()
            return "no error"
        } catch {
            return String(describing: error)
        }
    }

    private func failure(_ body: () async throws -> Void) async -> String {
        do {
            try await body()
            return "no error"
        } catch {
            return String(describing: error)
        }
    }

    // MARK: - flows for the check, the run and Use

    private func codes(_ rows: [String], header: String = "mlxflow 0.8") throws -> [String] {
        let source = ([header] + rows.enumerated().map { "\($0.offset + 1). \($0.element)" })
            .joined(separator: "\n") + "\n"
        return FlowValidator.checkFlow(try CatParser.parseForValidation(source),
                                       registry: CuratedManifest.installedFlowRegistry()).map(\.code)
    }

    private func askCodes(_ settings: String, tags: String = "approve, reject") throws -> [String] {
        try codes(["Template \"x\"", "Ask Human \"Ok?\"; \(settings); tags: \(tags)"])
    }

    private func inputCodes(_ settings: String) throws -> [String] {
        try codes(["Template \"x\"", "Human Input \"Ok?\"; \(settings)"])
    }

    private func improviseCodes(_ settings: String) throws -> [String] {
        try codes(["Improvise \"ls\"; \(settings)"], header: "mlxflow 0.8; improvise")
    }

    private func editor(_ rows: [Row]) throws -> FlowEditorModel {
        FlowEditorModel(name: "SH3",
                        document: FlowDocument(version: "0.8", headerKeyword: "mlxflow", rows: rows),
                        workspace: try workspace().0, sampleSourceDir: nil)
    }

    /// The settings the row holds after *Use* writes `example`, beside `companion`.
    private func used(_ task: String, _ key: String, _ example: String, with companion: String? = nil) throws -> String {
        let target = Row(task: task, settings: companion)
        let model = try editor([target])
        model.selectedRowID = target.id
        model.useSettingSample(key, text: example, for: target.id)
        return try #require(model.row(withID: target.id)?.settings, "\(task) / \(key) / \(example)")
    }

    // MARK: - what is written

    @Test func exactlyTheseFiftySixPairsWereAdded() throws {
        #expect(Self.pairs.count == 56)
        #expect(Set(Self.pairs.map { "\($0.task) / \($0.key)" }).count == 56)
        for (task, key) in Self.pairs {
            _ = try help(task, key)
            #expect(!SettingHelpCatalog.todo.contains(SettingHelpTodo(task: task, key: key)), "\(task) / \(key)")
        }
        #expect(SettingHelpCatalog.todo.count == 0)
    }

    @Test func theRowsWithAFactAboutTheWholeRowHaveANote() throws {
        let catalog = try catalog()
        let notes = [
            "Ask Human": "The check asks for either `wait=forever`, or both `timeout` and `default`.",
            "Human Input": "The check asks for either `wait=forever`, or both `timeout` and `default`.",
            "Improvise": "Only AI Browser Pro runs this row.",
            "On Flow": "Arming `On Flow` has no effect: the app never tells it that another flow has finished.",
        ]
        for task in Set(Self.pairs.map(\.task)) {
            #expect(SettingHelpCatalog.rowNote(for: Row(task: task), catalog: catalog) == notes[task], "\(task)")
        }
    }

    @Test func theTypedEscapeBugIsStatedOnEveryFreeTextValue() throws {
        for (task, key) in [("Overlay Text", "text"), ("Save Images", "naming"), ("Store Query", "filter"),
                            ("Ask Human", "default"), ("Human Input", "default")] {
            #expect(try help(task, key).knownIssues.contains { $0.hasPrefix("A `\\n` or `\\t` typed") },
                    "\(task) / \(key)")
            let target = Row(task: task)
            let model = try editor([target])
            model.selectedRowID = target.id
            model.typeSettingField(key, text: "a\\nb", for: target.id)
            let read = FlowSettings(model.row(withID: target.id)?.settings).value(for: key)
            #expect(read == "a\\\nb", "\(task) / \(key): \(String(describing: read))")
        }
    }

    // MARK: - 1: every sample, accepted by the real reader and doing what it should

    @Test func everyImageAndVideoSampleDoesWhatItsReaderSays() async throws {
        let (ws, film) = try await video()
        for (task, key) in Self.pairs {
            for example in try help(task, key).examples {
                let name = "\(task) / \(key) / \(example)"
                switch (task, key) {
                case ("Resize", "max"):
                    let out = try await resize(try used(task, key, example))
                    #expect(try size(out).max() == min(Int(example) ?? 0, 100), "\(name)")
                case ("Resize", "format"):
                    let out = try await resize(try used(task, key, example))
                    #expect(try type(out) == "public.\(example)", "\(name)")
                case ("Convert", "format"):
                    let out = try await convert(try used(task, key, example))
                    #expect(try type(out) == "public.\(example)", "\(name)")
                case ("Crop", "box"):
                    let numbers = example.split(separator: ",").compactMap {
                        Int($0.trimmingCharacters(in: .whitespaces))
                    }
                    #expect(numbers.count == 4, "\(name)")
                    // Cut from a picture large enough to hold the whole box.
                    let (ws, dir) = try workspace()
                    let input = file(.image, try saved(try picture(900, 700) { _, _ in Self.grey }, in: dir))
                    let tool = CropTool(workspace: ws, flowID: Self.flow, settings: try used(task, key, example))
                    let out = try await one(tool, input)
                    #expect(try size(out) == [numbers[2] - numbers[0], numbers[3] - numbers[1]], "\(name)")
                case ("Watermark", "asset"):
                    let out = try await watermark(try used(task, key, example), name: example)
                    #expect(try !stampBox(out).isEmpty, "\(name)")
                case ("Watermark", "position"):
                    let out = try await watermark(try used(task, key, example, with: "logo.png"))
                    #expect(try stampBox(out) == (example == "center" ? [45, 27, 54, 32] : [10, 10, 19, 15]),
                            "\(name)")
                case ("Overlay Text", "text"):
                    let result = try await overlay(try used(task, key, example))
                    #expect(try pixels(result.after) == result.before, "\(name)")
                case ("Overlay Text", "position"):
                    let result = try await overlay(try used(task, key, example, with: "text=Entwurf"))
                    #expect(try pixels(result.after) == result.before, "\(name)")
                case ("Contact Sheet", "cols"):
                    let made = try await sheet(try used(task, key, example))
                    #expect(made.width == 40 * (Int(example) ?? 0), "\(name)")
                case ("Contact Sheet", "size"):
                    let made = try await sheet(try used(task, key, example))
                    #expect(made.width == 4 * min(Int(example) ?? 0, 40), "\(name)")
                case ("Extract Frame", "at"):
                    let level = try await brightness(ws, film, try used(task, key, example))
                    #expect(level > 40, "\(name): \(level)")
                case ("Trim", "in"):
                    let length = try await trimmedLength(ws, film, try used(task, key, example))
                    #expect(abs(length - max(3 - (VideoTools.parseTime(example) ?? 0), 0)) < 0.35, "\(name): \(length)")
                case ("Trim", "out"):
                    let length = try await trimmedLength(ws, film, try used(task, key, example))
                    #expect(abs(length - 3) < 0.35, "\(name): both samples are past this 3 s film's end, \(length)")
                case ("Detect Edges", "method"), ("Detect Edges", "low"), ("Detect Edges", "high"):
                    #expect(lit(try await edges(try used(task, key, example))) > 0, "\(name)")
                case ("Range", "step"):
                    let bounds = try RangeTool.parseBounds(try used(task, key, example, with: "0..20"))
                    #expect(bounds.step == Int(example), "\(name)")
                    #expect(try FlowRangeBounds.parse("0..20; step=\(example)").step == Int(example), "\(name)")
                case ("Chart", _):
                    let data = try await chart(try used(task, key, example))
                    #expect(try image(data).width > 0, "\(name)")
                default:
                    break
                }
            }
        }
    }

    @Test func everyFileIndexAndStoreSampleDoesWhatItsReaderSays() async throws {
        for (task, key) in Self.pairs {
            for example in try help(task, key).examples {
                let name = "\(task) / \(key) / \(example)"
                switch (task, key) {
                case ("Read Images", "pattern"):
                    let found = try await readImages(["a.png", "scan-1.jpg", "n.txt"],
                                                     try used(task, key, example, with: "fotos"))
                    #expect(found == [example == "*.png" ? "a.png" : "scan-1.jpg"], "\(name)")
                case ("Read Files", "pattern"):
                    let found = try await readFiles(["a.md", "rechnung-7.pdf", "n.txt"],
                                                    try used(task, key, example, with: "path=docs"))
                    #expect(found == [example == "*.md" ? "a.md" : "rechnung-7.pdf"], "\(name)")
                case ("Read Files", "recursive"):
                    let found = try await readFiles(["a.md", "sub/c.md"],
                                                    try used(task, key, example, with: "path=docs"))
                    #expect(found == (example == "true" ? ["a.md", "c.md"] : ["a.md"]), "\(name)")
                case ("Save Images", "folder"):
                    let written = try await saveImages(try used(task, key, example))
                    #expect(written.contains("\(example)/item_1.png"), "\(name): \(written)")
                case ("Save Images", "naming"):
                    let written = try await saveImages(try used(task, key, example))
                    let expected = example.replacingOccurrences(of: "{n}", with: "2")
                        .replacingOccurrences(of: "{ext}", with: ".png")
                    #expect(written.contains(expected), "\(name): \(written)")
                case ("Store Index", "name"):
                    let (ws, dir) = try workspace()
                    let built = try await index(["a"], [[1, 0]], try used(task, key, example), in: ws)
                    #expect(try outputPath(built).path.hasSuffix(dir.lastPathComponent + "/" + example), "\(name)")
                case ("Store Index", "embedder"), ("Store Index", "normalization"):
                    let (ws, _) = try workspace()
                    let built = try await index(["a"], [[1, 0]],
                                                try used(task, key, example, with: "name=wissen.index"), in: ws)
                    #expect(try manifest(built).contains("\"\(key)\": \"\(example)\""), "\(name)")
                case ("Retrieve", "top_k"):
                    #expect(try await retrieve(try used(task, key, example)).count == min(Int(example) ?? 0, 7),
                            "\(name)")
                case ("Retrieve", "min_score"):
                    let found = try await retrieve(try used(task, key, example))
                    #expect(found == (example == "0.35" ? ["a", "b", "c", "d", "e"] : ["a", "b", "c", "d"]),
                            "\(name): \(found)")
                case ("Keyword Search", "top_k"):
                    #expect(try await search("Katze", try used(task, key, example)).count
                            == min(Int(example) ?? 0, 6), "\(name)")
                case ("Store Read", "path"), ("Store Query", "path"), ("Store Write", "path"):
                    let (ws, dir) = try workspace()
                    if example.hasSuffix(".json") {
                        try put(example, Self.stock, in: dir)
                    } else {
                        try FileManager.default.moveItem(at: try sqliteStock(dir), to: dir.appendingPathComponent(example))
                    }
                    let settings = try used(task, key, example,
                                            with: task == "Store Write" ? "table=bestand; key=id" : "table=bestand")
                    if task == "Store Write" {
                        try write(["id", "stadt"], [[9, "Ulm"]], settings, in: ws)
                        #expect(try read("path=\(example); table=bestand", in: ws).rows.count == 4, "\(name)")
                    } else if task == "Store Read" {
                        #expect(try read(settings, in: ws).rows.count == 3, "\(name)")
                    } else {
                        #expect(try query(settings, in: ws).rows.count == 3, "\(name)")
                    }
                case ("Store Read", "table"), ("Store Query", "table"), ("Store Write", "table"):
                    let (ws, dir) = try workspace()
                    try put("lager.json", "{\"\(example)\": [{\"id\": 1}]}", in: dir)
                    let settings = try used(task, key, example,
                                            with: task == "Store Write" ? "path=lager.json; key=id" : "path=lager.json")
                    if task == "Store Write" {
                        try write(["id"], [[9]], settings, in: ws)
                        #expect(try read("path=lager.json; table=\(example)", in: ws).rows.count == 2, "\(name)")
                    } else if task == "Store Read" {
                        #expect(try read(settings, in: ws).rows == [["1"]], "\(name)")
                    } else {
                        #expect(try query(settings, in: ws).rows == [["1"]], "\(name)")
                    }
                case ("Store Query", "filter"):
                    let (ws, dir) = try workspace()
                    try put("lager.json", Self.stock.replacingOccurrences(of: "menge", with: "bestand"), in: dir)
                    let found = try query(try used(task, key, example, with: "path=lager.json; table=bestand"), in: ws)
                    #expect(found.column("id") == ["1"], "\(name): \(found)")
                case ("Store Write", "mode"):
                    let (ws, dir) = try workspace()
                    try put("lager.json", Self.stock, in: dir)
                    try write(["id", "stadt"], [[2, "Ulm"]],
                              try used(task, key, example, with: "path=lager.json; table=bestand; key=id"), in: ws)
                    #expect(try read("path=lager.json; table=bestand", in: ws).rows.count
                            == (example == "insert" ? 4 : 3), "\(name)")
                case ("Store Write", "key"):
                    let (ws, dir) = try workspace()
                    try put("lager.json", "{\"bestand\": [{\"\(example)\": 1, \"stadt\": \"Köln\"}]}", in: dir)
                    try write([example, "stadt"], [[1, "Ulm"]],
                              try used(task, key, example, with: "path=lager.json; table=bestand"), in: ws)
                    #expect(try read("path=lager.json; table=bestand", in: ws).column("stadt") == ["Ulm"], "\(name)")
                default:
                    break
                }
            }
        }
    }

    @Test func everyHumanAndTriggerSampleDoesWhatItsReaderSays() throws {
        for (task, key) in Self.pairs {
            for example in try help(task, key).examples {
                let name = "\(task) / \(key) / \(example)"
                switch (task, key) {
                case ("Ask Human", "wait"), ("Human Input", "wait"):
                    let settings = try used(task, key, example)
                    #expect(FlowInterpreter.waitsForever(Row(task: task, settings: settings)), "\(name)")
                case ("Ask Human", "timeout"), ("Human Input", "timeout"):
                    #expect((FlowSettingsEditor.parseDuration(example) ?? 0) > 0, "\(name)")
                    let settings = try used(task, key, example, with: "default=approve")
                    #expect(FlowInterpreter.hasTimeout(Row(task: task, settings: settings)), "\(name)")
                case ("Ask Human", "default"):
                    #expect(try askCodes("timeout=2h; default=\(example)") == [], "\(name)")
                case ("Human Input", "default"):
                    #expect(try inputCodes("timeout=2h; default=\(example)") == [], "\(name)")
                case ("Improvise", "timeout"):
                    #expect((FlowSettingsEditor.parseDuration(example) ?? 0) > 0, "\(name)")
                case ("Improvise", "max_actions"):
                    #expect((Int(example) ?? 0) > 0, "\(name)")
                    #expect(try improviseCodes("max_actions=\(example); timeout=90s; workdir=arbeit")
                        .allSatisfy { $0 != "E110" }, "\(name)")
                case ("Improvise", "workdir"):
                    let (ws, dir) = try workspace()
                    #expect(try ws.resolve(example, flowID: Self.flow).path.hasSuffix(example), "\(name): \(dir)")
                default:
                    break
                }
            }
        }
    }

    // MARK: - 2: the 22 defaults that were literals inside a reader (SH-Q10)

    @Test func theExtractedDefaultsKeepTheirValuesAndTypes() {
        let pattern: String = ReadFilesTool.defaultPattern
        let recursive: String = ReadFilesTool.defaultRecursive
        let folder: String = SaveImagesTool.defaultFolder
        let naming: String = SaveImagesTool.defaultNaming
        let format: String = ImageTools.defaultFormat
        let position: String = WatermarkTool.defaultPosition
        let cols: Int = ContactSheetTool.defaultCols
        let size: Int = ContactSheetTool.defaultSize
        let at: String = ExtractFrameTool.defaultAt
        let method: String = DetectEdgesTool.defaultMethod
        let low: Int = DetectEdgesTool.defaultLow
        let high: Int = DetectEdgesTool.defaultHigh
        let step: String = RangeTool.defaultStep
        let kind: String = ChartTool.defaultKind
        let embedder: String = StoreIndexTool.fallbackEmbedder
        let normalization: String = StoreIndexTool.defaultNormalization
        let retrieveTopK: Int = RetrieveTool.defaultTopK
        let keywordTopK: Int = KeywordSearchTool.defaultTopK
        let mode: String = StoreTool.defaultWriteMode
        let settle: TimeInterval = FlowArmSession.defaultSettleSeconds
        let files: String = FlowArmSession.defaultFilePattern
        let texts: [String] = [pattern, recursive, folder, naming, format, position]
        let numbers: [Int] = [cols, size, low, high, retrieveTopK, keywordTopK]
        let words: [String] = [at, method, step, kind, embedder, normalization, mode]
        #expect(texts == ["*", "false", ".", "item_{n}{ext}", "png", "bottom-right"] as [String])
        #expect(numbers == [4, 256, 80, 200, 5, 5] as [Int])
        #expect(words == ["0", "canny", "1", "bar", "unknown", "none", "upsert"] as [String])
        #expect(settle == 0)
        #expect(files == "*")
    }

    nonisolated static let extractedDefaultLines: [(String, Int, String)] = [
        ("FlowKit/Tools/ReadTools.swift", 215,
         "let pattern = s.value(for: \"pattern\") ?? s.firstBare() ?? Self.defaultPattern"),
        ("FlowKit/Tools/ReadTools.swift", 216,
         "let recursive = (s.value(for: \"recursive\", default: Self.defaultRecursive) ?? Self.defaultRecursive)"),
        ("FlowKit/Tools/SaveImageTools.swift", 112,
         "let folderRaw = s.value(for: \"folder\") ?? s.firstBare() ?? Self.defaultFolder"),
        ("FlowKit/Tools/SaveImageTools.swift", 113, "let naming = s.value(for: \"naming\") ?? Self.defaultNaming"),
        ("FlowKit/Tools/ImageTools.swift", 41, "let ext = (format ?? Self.defaultFormat).lowercased() == \"jpeg\" || (format ?? \"\").lowercased() == \"jpg\" ? \"jpeg\" : \"png\""),
        ("FlowKit/Tools/ImageTools.swift", 205, "let position = s.value(for: \"position\") ?? Self.defaultPosition"),
        ("FlowKit/Tools/ImageTools.swift", 260,
         "let position = s.value(for: \"position\") ?? WatermarkTool.defaultPosition"),
        ("FlowKit/Tools/ImageTools.swift", 305,
         "let cols = max(1, Int(s.value(for: \"cols\") ?? String(Self.defaultCols)) ?? Self.defaultCols)"),
        ("FlowKit/Tools/ImageTools.swift", 306,
         "let size = max(1, Int(s.value(for: \"size\") ?? String(Self.defaultSize)) ?? Self.defaultSize)"),
        ("FlowKit/Tools/VideoTools.swift", 82, "let at = FlowSettings(settings).value(for: \"at\") ?? FlowSettings(settings).firstBare() ?? Self.defaultAt"),
        ("FlowKit/Tools/VisionTools.swift", 28, "let method = s.value(for: \"method\") ?? Self.defaultMethod"),
        ("FlowKit/Tools/VisionTools.swift", 29,
         "let low = Double(Int(s.value(for: \"low\") ?? String(Self.defaultLow)) ?? Self.defaultLow)"),
        ("FlowKit/Tools/VisionTools.swift", 30,
         "let high = Double(Int(s.value(for: \"high\") ?? String(Self.defaultHigh)) ?? Self.defaultHigh)"),
        ("FlowKit/Tools/CalcTools.swift", 329, "let stepRaw = s.value(for: \"step\") ?? Self.defaultStep"),
        ("FlowKit/FlowValidator.swift", 2153, "let stepRaw = s.get(\"step\") ?? RangeTool.defaultStep"),
        ("FlowKit/Tools/CalcTools.swift", 423, "let kind = s.value(for: \"kind\") ?? Self.defaultKind"),
        ("FlowKit/Tools/IndexStoreTools.swift", 241, "let embedder = s.value(for: \"embedder\") ?? Self.autoEmbedder(inputs[1].items) ?? Self.fallbackEmbedder"),
        ("FlowKit/Tools/IndexStoreTools.swift", 242,
         "let normalization = s.value(for: \"normalization\") ?? Self.defaultNormalization"),
        ("FlowKit/Tools/IndexStoreTools.swift", 327, "topK = Self.defaultTopK"),
        ("FlowKit/Tools/IndexStoreTools.swift", 401, "topK = Self.defaultTopK"),
        ("FlowKit/Tools/StoreTools.swift", 195,
         "let mode = s.value(for: \"mode\", default: Self.defaultWriteMode) ?? Self.defaultWriteMode"),
        ("Views/Flows/FlowArmSession.swift", 242, "let settle = settings.value(for: \"settle\").flatMap { durationSeconds($0) } ?? Self.defaultSettleSeconds"),
        ("Views/Flows/FlowArmSession.swift", 278, "let pattern = filePattern ?? Self.defaultFilePattern"),
    ]

    /// The whole line, so the constant is on the same path and the literal is gone. `RangeTool.defaultStep` has two
    /// readers, which is why there are 23 lines.
    @Test(arguments: CatFlowSettingHelpMediaRowsTests.extractedDefaultLines)
    func eachExtractedDefaultIsReadFromItsConstant(file: String, line: Int, expected: String) throws {
        let lines = try source(file).components(separatedBy: "\n")
        let found = try #require(lines.indices.contains(line - 1) ? lines[line - 1] : nil)
        #expect(found.trimmingCharacters(in: .whitespaces) == expected)
    }

    @Test func theRefusalsNextToTheExtractedDefaultsReadAsBefore() async throws {
        let box = await failure { _ = try await crop("box=1,2,3") }
        #expect(box == "Crop's box setting is malformed — needs 4 comma-separated integers, then run again.")
        let method = await failure { _ = try await edges("method=prewitt") }
        #expect(method == "Detect Edges's method setting is malformed — use `canny` or `sobel`, then run again.")
        let step = failure { _ = try RangeTool.parseBounds("0..9; step=0") }
        #expect(step == "Range's step setting is malformed — must be a positive integer, then run again.")
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        let mode = failure { try write(["id"], [[1]], "path=lager.json; table=bestand; mode=merge; key=id", in: ws) }
        #expect(mode == "Row Store Write failed: mode='merge' isn't one of upsert, insert, replace")
    }

    private func appDirectory() -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MLXUI")
    }

    private func source(_ path: String) throws -> String {
        try String(contentsOf: appDirectory().appendingPathComponent(path), encoding: .utf8)
    }

    // MARK: - 3: what the help claims — image, video, calc

    @Test(arguments: ["max=500", "max=0", "max=-3", "max=50%", "max=800px", "max=50.5", ""])
    func resizeLeavesTheSizeAloneForAnythingButASmallerWholeNumber(settings: String) async throws {
        #expect(try size(try await resize(settings)) == [100, 60])
    }

    @Test func resizeShrinksKeepingTheShapeAndReadsABareNumber() async throws {
        #expect(try size(try await resize("max=50")) == [50, 30])
        #expect(try size(try await resize("50")) == [50, 30])
    }

    @Test(arguments: [("", "public.png"), ("format=JPG", "public.jpeg"), ("format=Jpeg", "public.jpeg"),
                      ("format=PNG", "public.png"), ("format=webp", "public.png"), ("format=tiff", "public.png")])
    func resizeSavesOnlyJPEGOrPNGAndPNGByDefaultEvenFromAJPEG(settings: String, expected: String) async throws {
        #expect(try type(try await resize(settings, format: "jpeg")) == expected)
    }

    @Test func cropCountsFromTheTopLeftCutsOffSwapsAndFailsOutside() async throws {
        let topLeft = try pixels(try await crop("box=0,0,10,10"))
        #expect(topLeft.isNear(5, 5, Self.red))
        let bottomRight = try pixels(try await crop("box=90,50,100,60"))
        #expect(bottomRight.isNear(5, 5, Self.white))
        #expect(try size(try await crop("box=90,0,200,10")) == [10, 10])
        #expect(try size(try await crop("box=-5,-5,5,5")) == [5, 5])
        #expect(try size(try await crop("box=10,10,0,0")) == [10, 10])
        #expect(try size(try await crop("0,0,20,10")) == [20, 10])
        #expect(try size(try await crop("box=\"0, 0, 20, 10\"")) == [20, 10])
        #expect(try type(try await crop("box=0,0,20,10")) == "public.png")
        for settings in ["box=200,200,300,300", "box=5,0,5,10"] {
            let outside = await failure { _ = try await crop(settings) }
            #expect(outside == "Row Crop failed: box is outside the image", "\(settings)")
        }
        for settings in ["", "box=0, 0, 20, 10"] {
            let bad = await failure { _ = try await crop(settings) }
            #expect(bad.hasPrefix("Crop's box setting is malformed"), "\(settings): \(bad)")
        }
    }

    @Test func convertNeedsAFormatReadsABareOneAndGivesPNGForOthers() async throws {
        #expect(try type(try await convert("jpg")) == "public.jpeg")
        #expect(try type(try await convert("format=tiff")) == "public.png")
        #expect(try type(try await convert("format=webp")) == "public.png")
        let missing = await failure { _ = try await convert("") }
        #expect(missing.hasPrefix("Convert is missing its file content"), "\(missing)")
    }

    @Test(arguments: [("", [80, 10, 89, 15]), ("position=bottom-right", [80, 10, 89, 15]),
                      ("position=top-right", [80, 44, 89, 49]), ("position=top-left", [10, 44, 19, 49]),
                      ("position=bottom-left", [10, 10, 19, 15]), ("position=center", [45, 27, 54, 32]),
                      ("position=Top-Left", [80, 10, 89, 15]), ("position=mitte", [80, 10, 89, 15])])
    func watermarkSwapsTopAndBottomTenPixelsIn(position: String, box: [Int]) async throws {
        let out = try await watermark("asset=logo.png; \(position)")
        #expect(try stampBox(out) == box)
        #expect(try size(out) == [100, 60])
        #expect(try type(out) == "public.png")
    }

    @Test func watermarkReadsABarePathAndRefusesOneOutsideTheFlow() async throws {
        #expect(try !stampBox(try await watermark("logo.png")).isEmpty)
        await #expect(throws: FlowWorkspaceError.escapesFlow("../logo.png")) {
            _ = try await watermark("asset=../logo.png")
        }
        await #expect(throws: FlowError.self) { _ = try await watermark("") }
    }

    @Test(arguments: ["Entwurf", "text=Vertraulich; position=center", "text=\"Nur zur Ansicht\"; position=top-left"])
    func overlayTextDrawsNothingAndSavesAPNG(settings: String) async throws {
        let result = try await overlay(settings)
        #expect(try pixels(result.after) == result.before)
        #expect(try type(result.after) == "public.png")
    }

    @Test func overlayTextWithoutTextRefusesWithoutNamingTheSetting() async {
        let missing = await failure { _ = try await overlay("") }
        #expect(missing.hasPrefix("Overlay Text is missing its text content"), "\(missing)")
    }

    @Test func theSheetIsAlwaysColsWideAndFillsFromTheBottom() async throws {
        let two = try await sheet("cols=2")
        #expect([two.width, two.height] == [80, 40] as [Int])
        #expect(two.isNear(20, 30, Self.red), "the first picture is at the bottom left")
        #expect(two.isNear(60, 30, Self.green))
        #expect(two.isNear(20, 10, Self.blue), "the third is at the top left")
        #expect(try await sheet("", count: 1).width == 160)
        #expect(try await sheet("cols=x", count: 1).width == 160)
        #expect(try await sheet("2", count: 1).width == 160, "a bare value is ignored")
        #expect(try await sheet("cols=0", count: 1).width == 40)
        #expect(try await sheet("cols=-4", count: 1).width == 40)
    }

    @Test func theSheetsSizeOnlyShrinks() async throws {
        #expect(try await sheet("size=10; cols=1", count: 1).width == 10)
        #expect(try await sheet("size=1000; cols=1", count: 1).width == 40)
        #expect(try await sheet("size=0; cols=1", count: 1).width == 1)
        #expect(try await sheet("size=-8; cols=1", count: 1).width == 1)
        #expect(try await sheet("size=abc; cols=1", count: 1).width == 40)
    }

    @Test func everyCellIsAsLargeAsTheWidestAndTallestPictureAfterShrinking() async throws {
        let (ws, dir) = try workspace()
        let items = try [(40, 20), (20, 40)].map { width, height in
            Item(kind: .image, value: nil,
                 path: try saved(try picture(width, height) { _, _ in Self.red }, in: dir), sourceText: nil)
        }
        func made(_ settings: String, _ count: Int) async throws -> [Int] {
            let tool = ContactSheetTool(workspace: ws, flowID: Self.flow, settings: settings)
            let out = try await tool.run(inputs: [Asset(items: Array(items.prefix(count)))])
            return try size(try outputPath(out))
        }
        #expect(try await made("cols=2", 2) == [80, 40])
        #expect(try await made("cols=2; size=10", 2) == [20, 10])
        #expect(try await made("cols=1; size=10", 1) == [10, 5], "the shape is kept")
    }

    @Test func theSheetLeavesAStripForLabelsAndDrawsNone() async throws {
        let plain = try await sheet("cols=3")
        let labelled = try await sheet("cols=3", labels: ["Eins", "Zwei", "Drei"])
        #expect(labelled.height == plain.height + 18)
        let background = labelled.at(0, 0)
        let notBackgroundOrPicture = labelled.points { colour in
            colour != background && colour.filter { $0 > 200 }.count != 1
        }
        #expect(notBackgroundOrPicture.isEmpty, "\(notBackgroundOrPicture.prefix(3))")
        #expect(labelled.points { $0 == background }.count == 18 * 120, "only the strip is background")
    }

    @Test func extractFrameTakesTheTime() async throws {
        let (ws, film) = try await video()
        let first = try await brightness(ws, film, "")
        #expect(try await brightness(ws, film, "at=0") == first)
        #expect(try await brightness(ws, film, "at=-1") == first)
        let middle = try await brightness(ws, film, "at=1.5")
        #expect(middle > first + 40)
        #expect(try await brightness(ws, film, "1.5") == middle)
        #expect(try await brightness(ws, film, "at=00:00:02") == brightness(ws, film, "at=0:02"))
        #expect(try await brightness(ws, film, "at=3") > middle + 40)
        for settings in ["at=30s", "at=abc"] {
            let bad = await failure { _ = try await brightness(ws, film, settings) }
            #expect(bad == "Extract Frame's at setting is malformed — isn't a time, then run again.", "\(settings)")
        }
        #expect(VideoTools.parseTime("1::30") == 90)
    }

    /// The same three seconds at two frame rates: asked for a time past the end, one fails and one gives the last frame.
    @Test func pastTheEndSomeVideosFailAndOthersGiveTheLastFrame() async throws {
        let (slow, tenFrames) = try await video(rate: 10)
        let last = try await brightness(slow, tenFrames, "at=3")
        #expect(try await brightness(slow, tenFrames, "at=99") == last)
        let (ws, film) = try await video(rate: 20)
        let past = await failure { _ = try await brightness(ws, film, "at=99") }
        #expect(past.hasPrefix("Row Extract Frame failed: couldn't grab a frame"), "\(past)")
    }

    @Test(arguments: [("in=1", 2.0), ("out=1", 1.0), ("in=1; out=2", 1.0), ("in=99", 0.0), ("out=99", 3.0),
                      ("in=2; out=1", 3.0), ("in=1; out=1", 3.0), ("out=0", 3.0), ("in=1s", 3.0), ("in=-1", 3.0),
                      ("out=abc", 3.0)])
    func trimKeepsWhatItsHelpSays(settings: String, seconds: Double) async throws {
        let (ws, film) = try await video()
        let length = try await trimmedLength(ws, film, settings)
        #expect(abs(length - seconds) < 0.35, "\(settings): \(length)")
    }

    @Test func trimKeepsPartOfAudioToo() async throws {
        let (ws, dir) = try workspace()
        let url = dir.appendingPathComponent("rede.wav")
        try Self.writeSilence(seconds: 3, to: url)
        let tool = TrimTool(workspace: ws, flowID: Self.flow, settings: "in=1; out=2")
        let out = try outputPath(try await tool.run(file(.audio, url)) { _ in })
        let length = try await AVURLAsset(url: out).load(.duration).seconds
        #expect(abs(length - 1) < 0.35, "\(length)")
    }

    /// Closing the file, which happens when this returns, finishes it.
    private static func writeSilence(seconds: Int, to url: URL) throws {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        let frames = AVAudioFrameCount(16_000 * seconds)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
    }

    @Test func trimNeedsInOrOutAndIgnoresABareValue() async throws {
        let (ws, film) = try await video(seconds: 1)
        for settings in ["", "1"] {
            let none = await failure { _ = try await trimmedLength(ws, film, settings) }
            #expect(none == "Row Trim failed: needs at least one of `in=`/`out=`", "\(settings)")
        }
    }

    @Test func detectEdgesReadsItsThresholdsOnlyForCanny() async throws {
        let usual = try await edges("")
        #expect(lit(usual) > 0 && lit(usual) < 400, "thin lines on black: \(lit(usual))")
        #expect(try await edges("method=canny; low=80; high=200") == usual)
        #expect(try await edges("sobel") == usual, "a bare value is ignored")
        #expect(try await edges("low=1.5; high=abc") == usual)
        #expect(lit(try await edges("high=2000")) == 0)
        #expect(lit(try await edges("low=0; high=0")) == 1600)
        _ = try await edges("low=300; high=100")
        let sobel = try await edges("method=sobel")
        #expect(try await edges("method=sobel; low=0; high=2000") == sobel)
        let refused = await failure { _ = try await edges("method=Canny") }
        #expect(refused.hasPrefix("Detect Edges's method setting is malformed"), "\(refused)")
    }

    /// A white block above a dark grey one, both away from the border: a strong edge and a weak one, black between.
    @Test func cannyKeepsAWeakEdgeOnlyAboveHighAndSobelShadesByStrength() async throws {
        let (ws, dir) = try workspace()
        let input = try saved(try picture(40, 40) { x, y in
            guard (10..<30).contains(x) else { return Self.black }
            if (4..<12).contains(y) { return Self.white }
            return (28..<36).contains(y) ? (r: 30, g: 30, b: 30) : Self.black
        }, in: dir)
        func found(_ settings: String) async throws -> Pixels {
            let tool = DetectEdgesTool(workspace: ws, flowID: Self.flow, settings: settings)
            return try pixels(try await one(tool, file(.image, input)))
        }
        func below(_ pixels: Pixels) -> Int { pixels.points { $0[0] > 127 }.filter { $0.y >= 22 }.count }
        func above(_ pixels: Pixels) -> Int { pixels.points { $0[0] > 127 }.filter { $0.y <= 18 }.count }

        let strict = try await found("low=10; high=300")
        #expect(above(strict) > 0)
        #expect(below(strict) == 0, "the weak edge reaches low but touches no point that reaches high")
        let loose = try await found("low=10; high=60")
        #expect(above(loose) > 0 && below(loose) > 0)
        #expect(lit(loose) >= lit(strict), "smaller values keep at least as many")
        // A sharp black-to-white edge scores about 1020: four times the difference in brightness.
        #expect(above(try await found("low=900; high=950")) > 0)
        #expect(lit(try await found("low=1200; high=1200")) == 0)

        let shaded = try await found("method=sobel")
        /// The brightest point on the blocks' left edge at that height.
        func brightest(_ y: Int) -> Int { (7...12).map { shaded.at($0, y)[0] }.max() ?? 0 }
        #expect(brightest(31) > 0 && brightest(31) < 250, "\(brightest(31))")
        #expect(brightest(7) == 255)
    }

    @Test(arguments: ["method=canny", "method=sobel"])
    func theBorderOfABrightPictureIsMarkedAsAnEdge(settings: String) async throws {
        let (ws, dir) = try workspace()
        let input = try saved(try picture(40, 40) { _, _ in Self.white }, in: dir)
        let tool = DetectEdgesTool(workspace: ws, flowID: Self.flow, settings: settings)
        let found = try pixels(try await one(tool, file(.image, input)))
        let marked = found.points { $0[0] > 127 }
        #expect(!marked.isEmpty)
        #expect(marked.allSatisfy { $0.x == 0 || $0.x == 39 || $0.y == 0 || $0.y == 39 }, "\(marked.prefix(4))")
    }

    @Test func rangeCountsUpInStepsAndRefusesOtherSteps() throws {
        let bounds = try RangeTool.parseBounds("0..9; step=5")
        #expect([bounds.start, bounds.stop, bounds.step] == [0, 9, 5] as [Int])
        #expect(try RangeTool.parseBounds("0..9").step == 1)
        for step in ["0", "-1", "+2", "x"] {
            #expect(throws: FlowError.self) { try RangeTool.parseBounds("0..9; step=\(step)") }
            #expect(try codes(["Range 0..9; step=\(step)"]) == ["E311"], "\(step)")
        }
    }

    @Test func rangesLastNumberAppearsOnlyOnAStep() async throws {
        let (ws, _) = try workspace()
        let out = try await RangeTool(workspace: ws, flowID: Self.flow, settings: "0..9; step=5").run(text([])) { _ in }
        #expect(out.items.map { $0.value ?? "" } == ["0", "5"])
    }

    @Test func theChartsBarsStandUpAndOtherKindsDrawBars() async throws {
        let rows: [[Any?]] = [["Jan", 10], ["Feb", 100]]
        let bars = try await chart("", columns: ["monat", "umsatz"], rows: rows)
        let drawn = try image(bars)
        let found = drawn.points(where: Self.isBar)
        let middle = drawn.width / 2
        let small = found.filter { $0.x < middle }
        let large = found.filter { $0.x >= middle }
        let smallTop = try #require(small.map(\.y).min()), largeTop = try #require(large.map(\.y).min())
        let smallBottom = try #require(small.map(\.y).max()), largeBottom = try #require(large.map(\.y).max())
        #expect(abs(smallBottom - largeBottom) <= 1, "both stand on the same line: \(smallBottom) \(largeBottom)")
        #expect(smallBottom > drawn.height * 3 / 4)
        #expect(largeTop < smallTop - 50, "the larger value reaches higher")
        #expect(try await chart("kind=Line", columns: ["monat", "umsatz"], rows: rows) == bars)
        #expect(try await chart("kind=pie", columns: ["monat", "umsatz"], rows: rows) == bars)
        #expect(try await chart("kind=bar", columns: ["monat", "umsatz"], rows: rows) == bars)
    }

    @Test func theLineChartJoinsEveryPointAndScatterDrawsDots() async throws {
        let line = try image(try await chart("kind=line"))
        let columns = Set(line.points(where: Self.isLine).map(\.x))
        let left = try #require(columns.min()), right = try #require(columns.max())
        let missing = (left...right).filter { !columns.contains($0) }.count
        #expect(missing == 0, "\(missing) of \(right - left) columns have no line")
        let dots = try image(try await chart("kind=scatter")).points(where: Self.isLine)
        #expect(!dots.isEmpty && dots.count < 200, "\(dots.count)")
    }

    @Test func theChartWritesTheNamesAndXChoosesThem() async throws {
        let usual = try await chart("x=monat; y=umsatz")
        #expect(try await chart("x=stadt; y=umsatz") != usual)
        #expect(try await chart("x=monat; y=betrag") != usual)
        let short = try await chart("", columns: ["a", "b"], rows: [["x", 1], ["y", 2]])
        #expect(try await chart("", columns: ["ein langer Name", "b"], rows: [["x", 1], ["y", 2]]) != short, "x's name")
        #expect(try await chart("", columns: ["a", "noch ein Name"], rows: [["x", 1], ["y", 2]]) != short, "y's name")
        #expect(try await chart("", columns: ["a", "b"], rows: [["Januar", 1], ["y", 2]]) != short, "a row's name")
        #expect(try await chart("", columns: ["a", "b"], rows: [["x", "viel"], ["y", 2]])
                == chart("", columns: ["a", "b"], rows: [["x", 0], ["y", 2]]))
    }

    @Test func theChartsColumnsDefaultToTheFirstTwoAndMustExist() async throws {
        #expect(try await chart("") == chart("x=monat; y=stadt"))
        #expect(try await chart("", columns: ["umsatz"], rows: [[1], [2]])
                == chart("y=umsatz", columns: ["umsatz"], rows: [[1], [2]]))
        for settings in ["x=Monat", "y=Umsatz"] {
            let unknown = await failure { _ = try await chart(settings) }
            #expect(unknown.contains("not in"), "\(settings): \(unknown)")
        }
    }

    // MARK: - 3: what the help claims — files

    private func readImages(_ names: [String], _ settings: String) async throws -> [String] {
        let (ws, dir) = try workspace()
        for name in names { try put("fotos/" + name, in: dir) }
        let out = try await ReadImagesTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(Asset(items: [])) { _ in }
        return out.items.compactMap { $0.path?.lastPathComponent }
    }

    private func readFiles(_ names: [String], _ settings: String) async throws -> [String] {
        let (ws, dir) = try workspace()
        for name in names { try put("docs/" + name, in: dir) }
        let out = try await ReadFilesTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(Asset(items: [])) { _ in }
        return out.items.compactMap { $0.path?.lastPathComponent }
    }

    @Test func readImagesFiltersByEndingUnlessAPatternIsGiven() async throws {
        let names = ["a.png", "b.JPG", "c.heic", "d.tif", "e.txt", ".h.png", "sub/f.png"]
        #expect(try await readImages(names, "fotos") == ["a.png", "b.JPG"])
        #expect(try await readImages(names, "fotos; pattern=*")
                == ["a.png", "b.JPG", "c.heic", "d.tif", "e.txt"])
        #expect(try await readImages(names, "fotos; pattern=*.heic") == ["c.heic"])
        #expect(try await readImages(["a.jpg", "b.jpeg", "c.gif", "d.bmp", "e.webp", "f.tiff"], "fotos").count == 6)
        for settings in ["fotos; pattern=*.jpg", "fotos; pattern=sub/*"] {
            let none = await failure { _ = try await readImages(names, settings) }
            #expect(none != "no error", "\(settings)")
        }
    }

    @Test func readFilesTakesABareFolderForThePatternWhenThereIsNone() async throws {
        let names = ["a.md", "B.MD", ".h.md", "sub/c.md"]
        #expect(try await readFiles(names, "path=docs") == ["B.MD", "a.md"])
        for settings in ["docs", "docs/", "path=docs; pattern=sub/*", "path=docs; pattern=*.pdf"] {
            let none = await failure { _ = try await readFiles(names, settings) }
            #expect(none.hasPrefix("Read Files found nothing to read"), "\(settings): \(none)")
        }
        #expect(try await readFiles(names, "docs/; pattern=*") == ["B.MD", "a.md"])
        #expect(try await readFiles(names, "path=docs; pattern=*.md") == ["a.md"])
        #expect(try await readFiles(names, "path=docs; pattern=?.MD") == ["B.MD"])
    }

    @Test func recursiveIsTrueInAnyCaseOnly() async throws {
        let names = ["a.md", "sub/c.md", ".trash/old.md"]
        for value in ["true", "TRUE", "True"] {
            #expect(try await readFiles(names, "path=docs; recursive=\(value)") == ["a.md", "c.md"], "\(value)")
        }
        for value in ["false", "yes", "1"] {
            #expect(try await readFiles(names, "path=docs; recursive=\(value)") == ["a.md"], "\(value)")
        }
    }

    /// Saves two pictures with the settings and lists the flow's folder.
    private func saveImages(_ settings: String) async throws -> [String] {
        let (ws, dir) = try workspace()
        try await saveImages(settings, in: ws)
        return tree(dir)
    }

    private func saveImages(_ settings: String, in ws: FlowWorkspace) async throws {
        let blobs = ws.root.deletingLastPathComponent().appendingPathComponent("quelle")
        let items = try ["eins.png", "zwei.png"].map {
            Item(kind: .image, value: nil, path: try put($0, $0, in: blobs), sourceText: nil)
        }
        _ = try await SaveImagesTool(workspace: ws, flowID: Self.flow, settings: settings)
            .run(Asset(items: items)) { _ in }
    }

    @Test func saveImagesReadsFolderOrABareValueAndIgnoresPath() async throws {
        #expect(try await saveImages("") == ["item_1.png", "item_2.png"])
        #expect(try await saveImages("aus").contains("aus/item_1.png"))
        #expect(try await saveImages("bare; folder=aus").contains("aus/item_1.png"))
        #expect(try await saveImages("path=aus") == ["item_1.png", "item_2.png"])
        #expect(try await saveImages("a/b").contains("a/b/item_2.png"))
        for folder in ["../x", "/tmp/x"] {
            await #expect(throws: FlowWorkspaceError.escapesFlow(folder)) {
                _ = try await saveImages("folder=\(folder)")
            }
        }
    }

    /// What the Folder box writes (`setPath`) against what the row reads.
    @Test func theFolderBoxDoesNotChangeFolderAndWritesAPathTheRowIgnores() throws {
        func box(_ settings: String?) -> FlowSettings {
            FlowSettings(FlowSettingsEditor.replacePath("neu", in: settings))
        }
        func rowReads(_ s: FlowSettings) -> String {
            s.value(for: "folder") ?? s.firstBare() ?? SaveImagesTool.defaultFolder
        }
        #expect(rowReads(box(nil)) == "neu")
        #expect(rowReads(box("images/")) == "neu")
        #expect(rowReads(box("folder=alt")) == "alt")
        #expect(box("folder=alt").firstBare() == "neu")
        #expect(box("path=alt").value(for: "path") == "neu")
        #expect(rowReads(box("path=alt")) == ".")
    }

    @Test func namingFillsThePlaceholdersAndWithoutThemTheLastPictureStays() async throws {
        #expect(try await saveImages("naming={name}-{n}{ext}") == ["eins-1.png", "zwei-2.png"])
        #expect(try await saveImages("naming={N}-{n}") == ["{N}-1", "{N}-2"])
        let (ws, dir) = try workspace()
        try await saveImages("naming=bild.png", in: ws)
        #expect(try String(contentsOf: dir.appendingPathComponent("bild.png"), encoding: .utf8) == "zwei.png")
        let trash = tree(dir).filter { $0.hasPrefix(".trash/bild.png") }
        #expect(trash.count == 1, "\(tree(dir))")
    }

    @Test(arguments: ["a/{n}{ext}", "../bild.png", "sub/../bild.png"])
    func aSlashInsideTheNameFails(naming: String) async {
        let refused = await failure { _ = try await saveImages("naming=\(naming)") }
        #expect(refused != "no error")
    }

    // FX-1 (SH-F19, SH-F20): the three probes below pinned what a name that isn't a plain file name did; the row now
    // refuses it. `CatFlowSaveImagesNamingTests` covers the refusal in full.

    @Test(arguments: ["/bild{n}.png", "./bild{n}.png"])
    func aSlashAtTheStartIsRefused(naming: String) async throws {
        let (ws, dir) = try workspace()
        let refused = await failure { try await saveImages("aus; naming=\(naming)", in: ws) }
        #expect(refused.contains("naming setting is malformed"), "\(refused)")
        #expect(tree(dir).isEmpty, "\(tree(dir))")
    }

    /// The workspace is a temporary folder, so "outside the flow's folder" is the temporary flows folder.
    @Test(arguments: ["/../anderer-flow-{n}", "./../anderer-flow-{n}"])
    func aNameStartingWithDotsIsRefusedAndMovesNothing(naming: String) async throws {
        let (ws, _) = try workspace()
        try put("anderer-flow-1/flow.cat", "behalten", in: ws.root)
        let before = tree(ws.root)
        let refused = await failure { try await saveImages("naming=\(naming)", in: ws) }
        #expect(refused.contains("naming setting is malformed"), "\(refused)")
        #expect(tree(ws.root) == before, "\(tree(ws.root))")
        let outside = ws.root.appendingPathComponent("anderer-flow-1/flow.cat")
        #expect(try String(contentsOf: outside, encoding: .utf8) == "behalten")
    }

    @Test func anEmptyNameIsRefusedAndMovesNothing() async throws {
        let (ws, dir) = try workspace()
        try put("bilder/behalten.png", in: dir)
        try put("flow.cat", in: dir)
        let before = tree(ws.root)
        for settings in ["bilder; naming=\"\"", "naming=\"\""] {
            let refused = await failure { try await saveImages(settings, in: ws) }
            #expect(refused.contains("naming setting is malformed"), "\(settings): \(refused)")
            #expect(tree(ws.root) == before, "\(settings): \(tree(ws.root))")
        }
    }

    // MARK: - 3: what the help claims — indexes

    // FX-2 (SH-F21): the two probes below pinned that any folder at `name` was moved into `.trash`; the row now refuses
    // a folder that isn't an index. `CatFlowStoreIndexReplaceTests` covers the refusal in full.

    @Test func storeIndexRefusesADocumentsFolderReplacesAnIndexAndReadsABareName() async throws {
        let (ws, dir) = try workspace()
        try put("docs/brief.txt", in: dir)
        let refused = await failure { _ = try await index(["a"], [[1, 0]], "docs", in: ws) }
        #expect(refused.contains("name setting is malformed"), "\(refused)")
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("docs/brief.txt").path))
        _ = try await index(["a"], [[1, 0]], "wissen", in: ws)
        _ = try await index(["b"], [[1, 0]], "wissen", in: ws)
        #expect(tree(dir).contains { $0.hasPrefix(".trash/wissen.") && $0.hasSuffix("/manifest.json") }, "\(tree(dir))")
        let none = await failure { _ = try await index(["a"], [[1, 0]], "", in: ws) }
        #expect(none != "no error")
    }

    @Test func theNameDotIsRefusedAndTheFlowsOwnFolderStays() async throws {
        let (ws, dir) = try workspace()
        try put("flow.cat", "behalten", in: dir)
        let refused = await failure { _ = try await index(["a"], [[1, 0]], ".", in: ws) }
        #expect(refused.contains("name setting is malformed"), "\(refused)")
        #expect(try String(contentsOf: dir.appendingPathComponent("flow.cat"), encoding: .utf8) == "behalten")
        #expect(!tree(ws.root).contains { $0.contains(".trash") }, "\(tree(ws.root))")
    }

    @Test func theEmbedderLabelDefaultsToTheSidecarThenUnknownAndRetrieveIgnoresIt() async throws {
        let (ws, dir) = try workspace()
        let unnamed = try await index(["a"], [[1, 0]], "eins.index", in: ws)
        #expect(try manifest(unnamed).contains("\"embedder\": \"unknown\""))
        #expect(try manifest(unnamed).contains("\"normalization\": \"none\""))
        let sidecar = try await index(["a"], [[1, 0]], "zwei.index", in: ws, sidecar: "BGE-M3")
        #expect(try manifest(sidecar).contains("\"embedder\": \"BGE-M3\""))
        let labelled = try await index(["a"], [[3, 0]], "drei.index; embedder=anders; normalization=l2", in: ws,
                                       sidecar: "BGE-M3")
        #expect(try manifest(labelled).contains("\"embedder\": \"anders\""))
        let stored = try Data(contentsOf: try outputPath(labelled).appendingPathComponent("vectors.bin"))
        let plain = try await index(["a"], [[3, 0]], "vier.index", in: ws)
        #expect(try Data(contentsOf: try outputPath(plain).appendingPathComponent("vectors.bin")) == stored)
        let query = dir.appendingPathComponent("q.npy")
        try NpyCodec.save([1, 0], to: query)
        let found = try await RetrieveTool(workspace: ws, flowID: Self.flow, settings: "")
            .run(inputs: [labelled, file(.vector, query)])
        #expect(found.items.map(\.value) == ["a"])
    }

    @Test(arguments: ["embedder", "normalization"])
    func aQuoteInALabelMakesTheIndexUnreadable(key: String) async throws {
        let (ws, _) = try workspace()
        let built = try await index(["a"], [[1, 0]], "name=x.index; \(key)=\"a\\\"b\"", in: ws)
        let unreadable = await failure {
            _ = try await ReadIndexTool(workspace: ws, flowID: Self.flow, settings: "x.index")
                .run(file(.index, try outputPath(built))) { _ in }
        }
        let written = try manifest(built)
        #expect(unreadable != "no error", "\(written)")
    }

    @Test func retrieveRanksByCloseness() async throws {
        #expect(try await retrieve("") == ["a", "b", "c", "d", "e"])
        #expect(try await retrieve("top_k=2") == ["a", "b"])
        #expect(try await retrieve("2") == ["a", "b", "c", "d", "e"])
        for value in ["0", "-4"] {
            #expect(try await retrieve("top_k=\(value)") == ["a"], "\(value)")
        }
        let bad = await failure { _ = try await retrieve("top_k=2.5") }
        #expect(bad == "Retrieve's top_k setting is malformed — isn't an integer, then run again.")
    }

    @Test func retrieveRefusesAQueryOfAnotherLength() async throws {
        let (ws, dir) = try workspace()
        let built = try await index(["a"], [[1, 0]], "wissen.index", in: ws)
        let query = dir.appendingPathComponent("q.npy")
        try NpyCodec.save([1, 0, 0], to: query)
        let refused = await failure {
            _ = try await RetrieveTool(workspace: ws, flowID: Self.flow, settings: "")
                .run(inputs: [built, file(.vector, query)])
        }
        #expect(refused != "no error")
    }

    @Test func minScoreDropsTheLessSimilar() async throws {
        #expect(try await retrieve("min_score=0.95") == ["a"])
        #expect(try await retrieve("min_score=0.7; top_k=2") == ["a", "b"])
        #expect(try await retrieve("min_score=-1; top_k=99").count == 7)
        #expect(try await retrieve("min_score=2") == [])
        let bad = await failure { _ = try await retrieve("min_score=hoch") }
        #expect(bad == "Retrieve's min_score setting is malformed — isn't a number, then run again.")
    }

    /// A negative `top_k` is refused since FX-4 (`CatFlowNegativeTopKTests`); before that `prefix` trapped on it.
    @Test func keywordSearchGivesOnlyPassagesThatShareAWord() async throws {
        #expect(try await search("Katze", "").count == 5)
        #expect(try await search("Maus", "") == ["Maus"])
        #expect(try await search("Hund", "") == [])
        #expect(try await search("Katze", "top_k=0") == [])
        #expect(try await search("Katze", "top_k=99").count == 6)
        let bad = await failure { _ = try await search("Katze", "top_k=viele") }
        #expect(bad == "Keyword Search's top_k setting is malformed — isn't an integer, then run again.")
    }

    // MARK: - 3: what the help claims — stores

    @Test func anUpstreamFileBeatsPathAndABareValue() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        let other = try put("anderes.json", "{\"bestand\": [{\"id\": 7}]}", in: dir)
        #expect(try read("table=bestand; path=lager.json", in: ws, inputs: [file(.file, other)]).rows == [["7"]])
        #expect(try read("table=bestand; lager.json", in: ws).rows.count == 3)
        #expect(try read("table=bestand; fehlt.json; path=lager.json", in: ws).rows.count == 3)
        let none = failure { _ = try read("table=bestand", in: ws) }
        #expect(none == "Row Store failed: no store file given — pass one via an upstream file input or a "
            + "`path=`/bare setting")
    }

    @Test func onlyAJSONEndingIsReadAsJSON() throws {
        let (ws, dir) = try workspace()
        try put("lager.JSON", Self.stock, in: dir)
        try put("lager.txt", Self.stock, in: dir)
        #expect(try read("table=bestand; lager.JSON", in: ws).rows.count == 3)
        let sqlite = failure { _ = try read("table=bestand; lager.txt", in: ws) }
        #expect(sqlite == "Row Store Read failed: couldn't inspect the store file")
        #expect(try read("table=bestand; \(try sqliteStock(dir).lastPathComponent)", in: ws).rows.count == 3)
    }

    @Test(arguments: ["wären", "1bestand", "be-stand"])
    func aTableNameOutsideTheRuleIsRefused(name: String) throws {
        let (ws, dir) = try workspace()
        try put("lager.json", "{\"\(name)\": []}", in: dir)
        let refused = failure { _ = try read("lager.json; table=\(name)", in: ws) }
        #expect(refused == "Row Store Read failed: `\(name)` isn't a valid table name")
    }

    @Test func aTableNamedLikeAnSQLWordCannotBeReadOrInsertedInto() throws {
        let (ws, dir) = try workspace()
        let db = dir.appendingPathComponent("wort.db")
        try sql(db, "CREATE TABLE \"order\"(id INTEGER)")
        let unread = failure { _ = try read("wort.db; table=order", in: ws) }
        #expect(unread == "Row Store Read failed: couldn't read table 'order'")
        // A write whose INSERT is refused here now fails the row (FX-3); `CatFlowStoreWriteFailureTests` runs it.
        #expect(refused(db, "INSERT INTO order (id) VALUES (?)"))
    }

    @Test func theStatementsBehindTheOtherClosingFaultsAreRefused() throws {
        let (_, dir) = try workspace()
        let db = try sqliteStock(dir)
        #expect(refused(db, "INSERT INTO bestand (id, zusatz) VALUES (?, ?)"), "a column the table lacks")
        #expect(refused(db, "UPDATE bestand SET  WHERE id = ?"), "an upsert with only the key column")
        let text = try put("notiz.txt", "kein Datenbankfile, nur Text, und zwar genug davon.", in: dir)
        #expect(refused(text, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?"), "not a database")
    }

    @Test func storeQueryFiltersAfterReading() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        _ = try sqliteStock(dir)
        for store in ["lager.json", "lager.db"] {
            let base = "\(store); table=bestand"
            #expect(try query(base, in: ws).rows.count == 3)
            #expect(try query("\(base); filter=menge>=12", in: ws).column("id") == ["2", "3"])
            #expect(try query("\(base); filter=\"stadt = Köln\"", in: ws).column("id") == ["1"])
            #expect(try query("\(base); filter=stadt>A", in: ws).rows == [])
        }
        #expect(try query("lager.db; table=bestand; filter=notiz!=x", in: ws).column("id") == ["1", "2"])
        let unknown = failure { _ = try query("lager.json; table=bestand; filter=preis>1", in: ws) }
        #expect(unknown != "no error")
    }

    @Test func aFilterIsOneConditionOnAColumnNamedInOneWord() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", """
        {"bestand": [{"id": 1, "Gesamt Betrag": 9, "betrag": 3, "notiz": null},
                     {"id": 2, "Gesamt Betrag": 9, "betrag": 4, "notiz": "neu"},
                     {"id": 3, "Gesamt Betrag": 9, "betrag": 5}]}
        """, in: dir)
        let base = "lager.json; table=bestand"
        let spaced = failure { _ = try query("\(base); filter=\"Gesamt Betrag>5\"", in: ws) }
        #expect(spaced.contains("Betrag") && !spaced.contains("Gesamt Betrag"), "\(spaced)")
        #expect(try query("\(base); filter=\"betrag>1 and betrag<5\"", in: ws).rows == [])
        // A JSON `null` is compared as the text `<null>`; a record without the key meets nothing.
        #expect(try query("\(base); filter=notiz!=x", in: ws).column("id") == ["1", "2"])
        #expect(try query("\(base); filter=notiz=<null>", in: ws).column("id") == ["1"])
        #expect(try query("\(base); filter=notiz=neu", in: ws).column("id") == ["2"])
    }

    @Test func writingNeedsTheTableToBeThereInSQLiteToo() throws {
        let (ws, dir) = try workspace()
        _ = try sqliteStock(dir)
        let missing = failure { try write(["id"], [[9]], "table=nix; mode=insert; lager.db", in: ws) }
        #expect(missing == "Row Store Write failed: no table named 'nix' in lager.db")
    }

    @Test func storeWriteTakesItsFileFromTheSettingsAndKeepsACopy() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        let other = try put("anderes.json", Self.stock, in: dir)
        try write(["id"], [[9]], "table=bestand; mode=insert; lager.json", in: ws, more: [file(.file, other)])
        #expect(try read("lager.json; table=bestand", in: ws).rows.count == 4)
        #expect(try String(contentsOf: other, encoding: .utf8) == Self.stock)
        let trash = tree(dir).filter { $0.hasPrefix(".trash/lager.json.") }
        #expect(trash.count == 1)
        let missing = failure { try write(["id"], [[9]], "table=bestand; mode=insert; fehlt.json", in: ws) }
        #expect(missing == "Row Store Write failed: no such store file: fehlt.json")
        let noTable = failure { try write(["id"], [[9]], "table=nix; mode=insert; lager.json", in: ws) }
        #expect(noTable == "Row Store Write failed: no table named 'nix' in lager.json")
    }

    @Test(arguments: ["lager.json", "lager.db"])
    func upsertKeepsTheOtherColumnsAndInsertAdds(store: String) throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        _ = try sqliteStock(dir)
        try write(["id", "stadt"], [[1, "Ulm"], [9, "Jena"]], "\(store); table=bestand; key=id", in: ws)
        let upserted = try read("\(store); table=bestand", in: ws)
        #expect(upserted.column("id") == ["1", "2", "3", "9"])
        #expect(upserted.column("stadt") == ["Ulm", "Bonn", "Trier", "Jena"])
        #expect(upserted.column("menge").first == "3")
        try write(["id", "stadt"], [[1, "Kiel"]], "\(store); table=bestand; mode=insert", in: ws)
        #expect(try read("\(store); table=bestand", in: ws).column("id") == ["1", "2", "3", "9", "1"])
    }

    // FX-3 (SH-F22): this pinned `replace` writing over the record after the match; the new record now goes at the end.
    // `CatFlowStoreWriteFailureTests` covers the first, a middle and the last record.
    @Test func replaceInAJSONFileMovesTheRecordToTheEnd() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        try write(["id", "stadt"], [[1, "Ulm"]], "lager.json; table=bestand; mode=replace; key=id", in: ws)
        let after = try read("lager.json; table=bestand", in: ws)
        #expect(after.column("id") == ["2", "3", "1"], "record 1 is gone from the front: \(after)")
        #expect(after.column("stadt") == ["Bonn", "Trier", "Ulm"])
        #expect(after.column("menge").prefix(2) == ["12", "20"], "the others keep their values")
    }

    @Test func replaceInASQLiteFileSwapsTheWholeRow() throws {
        let (ws, dir) = try workspace()
        _ = try sqliteStock(dir)
        try write(["id", "stadt"], [[1, "Ulm"]], "lager.db; table=bestand; mode=replace; key=id", in: ws)
        let after = try read("lager.db; table=bestand", in: ws)
        #expect(after.column("id").sorted() == ["1", "2", "3"])
        let row = try #require(after.rows.first { $0[0] == "1" })
        #expect(row[1] == "Ulm" && row[2].isEmpty && row[3].isEmpty, "\(row)")
    }

    @Test func modeAndKeyAreRefusedAsTheirHelpSays() throws {
        let (ws, dir) = try workspace()
        try put("lager.json", Self.stock, in: dir)
        let base = "lager.json; table=bestand"
        #expect(failure { try write(["id"], [[1]], "\(base); mode=Upsert; key=id", in: ws) }
                == "Row Store Write failed: mode='Upsert' isn't one of upsert, insert, replace")
        for mode in ["upsert", "replace"] {
            #expect(failure { try write(["id"], [[1]], "\(base); mode=\(mode)", in: ws) }
                    == "Row Store Write failed: mode=\(mode) needs a `key=` setting naming the row-identity column")
        }
        #expect(failure { try write(["id"], [[1]], base, in: ws) }
                == "Row Store Write failed: mode=upsert needs a `key=` setting naming the row-identity column")
        #expect(failure { try write(["id"], [[1]], "\(base); mode=insert; key=zzz", in: ws) }
                == "Row Store Write failed: key column 'zzz' isn't in the input table")
    }

    // MARK: - 3: what the help claims — human rows

    @Test func theCheckAsksForForeverOrBothTimeoutAndDefault() throws {
        for codes in [askCodes, { settings, _ in try inputCodes(settings) }] as [(String, String) throws -> [String]] {
            #expect(try codes("wait=forever", "approve") == [])
            #expect(try codes("timeout=30; default=approve", "approve") == [])
            #expect(try codes("wait=später; timeout=2h; default=approve", "approve") == [])
            for settings in ["timeout=2h", "default=approve", "wait=Forever", "wait=\"forever\"", "wait=immer"] {
                #expect(try codes(settings, "approve") == ["E501"], "\(settings)")
            }
        }
    }

    @Test func onlyAskHumansDefaultMustBeATag() throws {
        for value in ["nein", "Approve", "\"approve\""] {
            #expect(try askCodes("timeout=2h; default=\(value)") == ["E502"], "\(value)")
            #expect(try inputCodes("timeout=2h; default=\(value)") == [], "\(value)")
        }
    }

    @Test func aTagWithASpaceCannotBeTypedAsTheDefault() throws {
        let target = Row(task: "Ask Human", settings: "timeout=2h", tags: ["approve", "needs work"])
        let model = try editor([Row(task: "Template", settings: "\"x\""), target])
        model.selectedRowID = target.id
        model.typeSettingField("default", text: "needs work", for: target.id)
        #expect(model.row(withID: target.id)?.settings == "timeout=2h; default=\"needs work\"")
        let found = FlowValidator.checkFlow(try CatParser.parseForValidation(model.catText),
                                            registry: CuratedManifest.installedFlowRegistry()).map(\.code)
        #expect(found == ["E502"], "\(model.catText)")
        model.typeSettingField("default", text: "needs;work", for: target.id)
        #expect(model.row(withID: target.id)?.settings == "timeout=2h; default=\"needs;work\"")
    }

    @Test(arguments: ["500ms", "30s", "10m", "2h", "1h30m", "1.5h"])
    func aTimeWithAUnitRunsOut(value: String) {
        #expect((FlowSettingsEditor.parseDuration(value) ?? 0) > 0)
    }

    @Test(arguments: ["30", "1d", "10M", "2h 5m", ""])
    func aTimeWithoutAUnitNeverRunsOut(value: String) {
        #expect(FlowSettingsEditor.parseDuration(value) == nil)
    }

    private func parkedRun(_ flow: String, answer: Bool) async throws -> [FlowInterpreter.PathEvent] {
        let (_, dir) = try workspace()
        let executor = MockExecutor(blobDirectory: dir.appendingPathComponent("blobs"))
        return try await FlowInterpreter.run(
            try CatParser.parse(flow), executor: executor,
            answers: answer ? ["2": FlowInterpreter.HumanAnswer(tag: nil, text: nil, isTimeoutDefault: true)] : [:],
            parkOnTimeout: true)
    }

    @Test func waitForeverPausesTheRunAtTheRow() async throws {
        let events = try await parkedRun(
            "mlxflow 0.8\n1. Template \"x\"\n2. Human Input \"Ok?\"; wait=forever\n", answer: false)
        #expect(events.contains { $0.kind == .runParked })
        #expect(!events.contains { $0.kind == .runCompleted })
    }

    @Test func aTimeLimitStillAppliesBesideWaitForever() async throws {
        let events = try await parkedRun(
            "mlxflow 0.8\n1. Template \"x\"\n2. Human Input \"Ok?\"; wait=forever; timeout=5s\n", answer: false)
        #expect(events.first { $0.kind == .runParked }?.parkPolicy == "timeout=5s")
    }

    @Test func aTimedOutAskHumanTakesTheDefaultTagAndIsFlagged() async throws {
        let events = try await parkedRun(
            "mlxflow 0.8\n1. Template \"x\"\n"
                + "2. Ask Human \"Ok?\"; timeout=2h; default=reject; tags: approve, reject\n"
                + "   -> { approve: 3 | reject: 3 }\n3. Template \"{1}\"\n", answer: true)
        #expect(events.first { $0.kind == .flagRaised }?.message
                == "Nobody answered by 2h — proceeded as `reject`, unreviewed.")
        #expect(events.last?.kind == .runCompleted)
    }

    @Test func aTimedOutHumanInputPassesItsInputOnWhateverDefaultSays() async throws {
        let (ws, dir) = try workspace()
        let executor = RealExecutor(workspace: ws, flowID: Self.flow,
                                    blobDirectory: dir.appendingPathComponent(".blobs"),
                                    makeModelStage: { _, _ in
                                        throw StageError.unsupportedModel(id: "unused", kind: .llm)
                                    },
                                    installedModelIDs: [], catalog: [])
        let flow = "mlxflow 0.8\n1. Template \"Grüße\"\n2. Human Input \"Ok?\"; timeout=2h; default=anders\n"
            + "3. Save Text antwort.txt\n"
        let events = try await FlowInterpreter.run(
            try CatParser.parse(flow), executor: executor,
            answers: ["2": FlowInterpreter.HumanAnswer(tag: nil, text: nil, isTimeoutDefault: true)],
            parkOnTimeout: true)
        #expect(events.last?.kind == .runCompleted, "\(events.map(\.kind))")
        #expect(try String(contentsOf: dir.appendingPathComponent("antwort.txt"), encoding: .utf8) == "Grüße")
        #expect(events.first { $0.kind == .flagRaised }?.message
                == "Nobody answered by 2h — proceeded as `unchanged`, unreviewed.")
    }

    // MARK: - 3: what the help claims — Improvise and triggers

    /// The runner is compiled into AI Browser Pro only, so the help's other claims about it are held by citation.
    @Test func theCheckAsksImproviseForItsThreeBoundsAndAcceptsAnyStepCount() throws {
        #expect(CapabilityGate.appStoreRefusedFlags.contains("improvise"))
        let whole = try improviseCodes("max_actions=5; timeout=90s; workdir=arbeit")
        #expect(try improviseCodes("max_actions=viele; timeout=60; workdir=arbeit") == whole)
        #expect(try improviseCodes("timeout=90s; workdir=arbeit").contains("E110"))
        #expect(try improviseCodes("max_actions=5; workdir=arbeit").contains("E110"))
        #expect(try improviseCodes("max_actions=5; timeout=90s").contains("E111"))
        #expect(FlowSettingsEditor.parseDuration("60") == nil)
        // The row, not the check, refuses `0`.
        #expect(try improviseCodes("max_actions=0; timeout=90s; workdir=arbeit") == whole)
    }

    private final class Fired: @unchecked Sendable {
        private let lock = NSLock()
        private var names: [String] = []
        func add(_ name: String) { lock.withLock { names.append(name) } }
        var all: [String] { lock.withLock { names } }
    }

    /// Give the dispatch source time to start before writing the first file.
    private func armed(_ settings: String, task: String = "On File") async throws
        -> (FlowArmSession, Fired, URL, Bool) {
        let (ws, dir) = try workspace()
        let session = FlowArmSession()
        let fired = Fired()
        let document = FlowDocument(version: "0.8", headerKeyword: "mlxflow",
                                    rows: [Row(task: task, settings: settings)])
        let isArmed = session.arm(flowID: Self.flow, doc: document, workspace: ws) {
            #expect(Thread.isMainThread)
            fired.add($0.path?.lastPathComponent ?? "-")
        }
        try await settle(500)
        return (session, fired, dir, isArmed)
    }

    private func settle(_ milliseconds: Int = 600) async throws {
        try await Task.sleep(for: .milliseconds(milliseconds))
    }

    /// Writes the file straight into the folder, as one change.
    private func drop(_ name: String, into folder: URL) throws {
        #expect(FileManager.default.createFile(atPath: folder.appendingPathComponent(name).path,
                                               contents: Data("x".utf8)))
    }

    @Test func onFileWatchesItsFolderAndEveryChangeRunsTheNewestMatch() async throws {
        let (session, fired, dir, isArmed) = try await armed("eingang; pattern=*.pdf")
        defer { session.disarm() }
        #expect(isArmed)
        let folder = dir.appendingPathComponent("eingang")
        #expect(FileManager.default.fileExists(atPath: folder.path), "created when missing")
        try drop("notiz.txt", into: folder)
        try await settle()
        #expect(fired.all.isEmpty, "nothing matches yet")
        try drop("RECHNUNG.PDF", into: folder)
        try await settle()
        #expect(fired.all.isEmpty, "case-sensitive")
        try drop("a.pdf", into: folder)
        try await settle()
        #expect(Set(fired.all) == ["a.pdf"], "\(fired.all)")
        let before = fired.all.count
        try drop("zweite.txt", into: folder)
        try await settle()
        #expect(fired.all.count > before && fired.all.last == "a.pdf", "\(fired.all)")
    }

    @Test func onFileWithoutAFolderInsideTheFlowIsNotArmed() async throws {
        for settings in ["pattern=*.pdf", "path=../x", "/tmp"] {
            let (session, _, _, isArmed) = try await armed(settings)
            defer { session.disarm() }
                #expect(!isArmed, "\(settings)")
        }
    }

    @Test(arguments: ["settle=1h", "settle=1500ms", "settle=bald"])
    func anUnreadableSettleMeansNoWait(setting: String) async throws {
        let (session, fired, dir, _) = try await armed("eingang; \(setting)")
        defer { session.disarm() }
        try drop("a.pdf", into: dir.appendingPathComponent("eingang"))
        // No settle time means no wait; the allowance is for the folder event itself.
        for _ in 0..<40 where fired.all.isEmpty {
            try await settle(100)
        }
        #expect(!fired.all.isEmpty)
    }

    @Test(arguments: ["settle=2", "settle=2s"])
    func eachChangeWaitsAndStartsItsOwnRun(setting: String) async throws {
        let (session, fired, dir, _) = try await armed("eingang; \(setting)")
        defer { session.disarm() }
        let folder = dir.appendingPathComponent("eingang")
        try drop("a.pdf", into: folder)
        try await settle(800)
        try drop("b.pdf", into: folder)
        try await settle(500)
        #expect(fired.all.isEmpty, "still waiting")
        for _ in 0..<80 where fired.all.count < 2 {
            try await settle(100)
        }
        #expect(fired.all.count >= 2 && Set(fired.all) == ["b.pdf"], "\(fired.all)")
    }

    @Test func settlingFileChangeIsDiscardedWhenSessionRearms() async throws {
        let (session, original, dir, isArmed) = try await armed("eingang; settle=2")
        defer { session.disarm() }
        try #require(isArmed)
        try drop("old.pdf", into: dir.appendingPathComponent("eingang"))
        try await settle(500)

        let replacement = dir.appendingPathComponent("replacement")
        try FileManager.default.createDirectory(at: replacement, withIntermediateDirectories: true)
        try drop("new.pdf", into: replacement)
        let document = FlowDocument(version: "0.8", headerKeyword: "mlxflow",
                                    rows: [Row(task: "On File", settings: "replacement")])
        let fired = Fired()
        try #require(session.arm(flowID: Self.flow, doc: document, workspace: FlowWorkspace(root: dir.deletingLastPathComponent())) {
            fired.add($0.path?.lastPathComponent ?? "-")
        })
        try await settle(2000)
        #expect(original.all.isEmpty)
        #expect(fired.all.isEmpty)
    }

    @Test func onScheduleNeedsAtAndEveryOnlyWordsItsSentence() async throws {
        let without = try await armed("every=hour", task: "On Schedule")
        defer { without.0.disarm() }
        #expect(!without.3)
        for (every, sentence) in [("day", "Run every morning at 06:30 (trigger)"),
                                  ("hour", "Run every hour (trigger)"),
                                  ("week", "Run week at 06:30 (trigger)")] {
            let (session, _, _, isArmed) = try await armed("every=\(every); at=06:30", task: "On Schedule")
            defer { session.disarm() }
            #expect(isArmed)
            #expect(session.armedDescription == sentence)
        }
    }

    /// `notifyFlowCompleted` and `fireNow` are the only ways an armed `On Flow` could run.
    @Test func nothingInTheAppTellsOnFlowThatAFlowFinished() throws {
        let files = try #require(FileManager.default.enumerator(at: appDirectory(), includingPropertiesForKeys: nil))
        var callers: [String] = []
        for case let url as URL in files where url.pathExtension == "swift" && url.lastPathComponent != "SettingHelp.swift" {
            for line in try String(contentsOf: url, encoding: .utf8).components(separatedBy: "\n") {
                let code = line.trimmingCharacters(in: .whitespaces)
                guard !code.hasPrefix("//"), !code.contains("func ") else { continue }
                if code.contains("notifyFlowCompleted(") || code.contains(".fireNow(") { callers.append(code) }
            }
        }
        #expect(callers.isEmpty, "\(callers)")
    }

    @Test(arguments: ["On File eingang", "On Schedule at=06:30", "On Flow Ingest.cat"])
    func anyMaxRunsAnswersTheCheck(trigger: String) throws {
        func found(_ settings: String) throws -> [String] {
            try codes([trigger + settings, "Template \"https://example.com/\"", "Web Fetch"],
                      header: "mlxflow 0.8; events; network; offdevice")
        }
        #expect(try found("") == ["E605"])
        for value in ["10/hour", "4/day", "irgendwas", "0"] {
            #expect(try found("; max_runs=\(value)") == [], "\(value)")
        }
    }

    @Test func aLargeModelRowCostsSomethingTooAndAFreeFlowNeedsNoLimit() throws {
        let staged = try #require(TaskCatalog.allTasks().map(\.name).sorted()
            .first { TaskCatalog.get($0)?.taskClass == .staged })
        func found(_ last: String) throws -> [String] {
            try codes(["On File eingang", "Template \"x\"", last], header: "mlxflow 0.8; events")
        }
        #expect(try found(staged).contains("E605"), "\(staged)")
        #expect(try !found("Save Text aus.txt").contains("E605"))
    }

    // MARK: - 5: keys a bundled flow writes that the row's menu doesn't offer

    private func bundledRows() throws -> [(file: String, row: Row)] {
        var out: [(String, Row)] = []
        for folder in ["Gallery", "Workspaces"] {
            let directory = appDirectory().appendingPathComponent("Resources/\(folder)")
            let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            for url in files.sorted(by: { $0.path < $1.path }) where url.pathExtension == "cat" {
                let document = try CatParser.parse(try String(contentsOf: url, encoding: .utf8))
                let rows = FlowRunSession.flattenedRows(document.rows)
                    + document.definitions.values.flatMap { FlowRunSession.flattenedRows($0.rows) }
                out += rows.map { (url.lastPathComponent, $0) }
            }
        }
        return out
    }

    @Test func theUnofferedEntriesAreExactlyWhatTheBundledFlowsWrite() throws {
        let catalog = try catalog()
        let rows = try bundledRows()
        #expect(rows.count > 300, "the scan looks too small: \(rows.count)")
        var written: Set<SettingHelpTodo> = []
        CatFlowModelRowSettingKeysTests().withAppleReady {
            for (_, row) in rows {
                guard let task = row.task else { continue }
                let offered = Set(RowSettingKeys.menu(for: row, catalog: catalog))
                for key in FlowSettings(row.settings).orderedKeys where !offered.contains(key) {
                    written.insert(SettingHelpTodo(task: task, key: key))
                }
            }
        }
        let entries = Set(SettingHelpCatalog.unoffered.keys)
        #expect(written.subtracting(entries).isEmpty, "no entry for \(written.subtracting(entries))")
        #expect(entries.subtracting(written).isEmpty, "no bundled flow writes \(entries.subtracting(written))")
        #expect(entries.count == 7)
    }

    @Test func anUnofferedEntryReplacesTheNotOfferedSentenceAndHasNoUse() throws {
        let catalog = try catalog()
        for (pair, entry) in SettingHelpCatalog.unoffered {
            let row = Row(task: pair.task)
            #expect(SettingHelpCatalog.help(for: row, key: pair.key, catalog: catalog) == nil, "\(pair)")
            #expect(SettingHelpCatalog.missingSentence(for: row, key: pair.key) == entry.text)
            #expect(SettingHelpCatalog.unofferedHelp(for: row, key: pair.key) == entry)
            #expect(entry.text.hasSuffix("."), "\(pair)")
            #expect(String(SettingHelpText.markdown(entry.text).characters)
                    == entry.text.replacingOccurrences(of: "`", with: ""), "\(pair)")
            #expect(!entry.readAt.isEmpty, "\(pair)")
            for site in entry.readAt {
                let lines = try source(site.file).components(separatedBy: "\n")
                let found = try #require(lines.indices.contains(site.line - 1) ? lines[site.line - 1] : nil)
                #expect(found.contains(site.token), "\(pair): \(site.file):\(site.line) has no \(site.token)")
            }
        }
        #expect(SettingHelpCatalog.unofferedHelp(for: Row(task: "HTTP Get"), key: "every") == nil)
        #expect(SettingHelpCatalog.unofferedHelp(for: Row(), key: "every") == nil)
    }

    /// Runs the flow with the real executor and tool rows only, and reads `antwort.txt`.
    private func saved(_ flow: String, beside used: [String: String] = [:]) async throws -> String {
        let (ws, dir) = try workspace()
        for (name, source) in used { try put(name, source, in: dir) }
        let document = try CatParser.parse(flow)
        let executor = RealExecutor(workspace: ws, flowID: Self.flow,
                                    blobDirectory: dir.appendingPathComponent(".blobs"),
                                    makeModelStage: { _, _ in
                                        throw StageError.unsupportedModel(id: "unused", kind: .llm)
                                    },
                                    installedModelIDs: [], catalog: [])
        _ = try await FlowInterpreter.run(
            document, executor: executor, definitions: document.definitions,
            usesGraph: UsesResolver.resolve(document, workspace: ws, flowID: Self.flow))
        return try String(contentsOf: dir.appendingPathComponent("antwort.txt"), encoding: .utf8)
    }

    @Test(arguments: [("", "k=5"), ("top_k=2", "k=2")])
    func aCalledFlowsParameterIsFilledByItsKeyOrKeepsItsDefault(settings: String, expected: String) async throws {
        let sub = "mlxflow 0.8\nparams: top_k = 5\n1. Template \"k={top_k}\"\n"
        let flow = "mlxflow 0.8\n1. RagQuery \(settings)\n2. Save Text antwort.txt\n\nuses:\n  RagQuery = ./RagQuery.cat\n"
        #expect(try await saved(flow, beside: ["RagQuery.cat": sub]) == expected)
    }

    @Test(arguments: [("\"m={model}\"", "m=zwei"), ("\"fest\"", "fest")])
    func aBlocksModelParameterChangesOnlyWhatUsesIt(template: String, expected: String) async throws {
        let flow = "mlxflow 0.8\n1. RunSuite model=zwei\n2. Save Text antwort.txt\n\ndefinitions:\n"
            + "  composite RunSuite   text -> text\n  params: model = eins\n     1. Template \(template)\n"
        #expect(try await saved(flow) == expected)
    }

    @Test(arguments: ["layout", "timestamps"])
    func noReaderAsksForTheKey(key: String) throws {
        let folder = appDirectory().appendingPathComponent("FlowKit")
        let names = try FileManager.default.subpathsOfDirectory(atPath: folder.path)
            .filter { $0.hasSuffix(".swift") && $0 != "SettingHelp.swift" }
        #expect(names.count > 60)
        for name in names {
            #expect(try !source("FlowKit/" + name).contains("\"\(key)\""), "\(name)")
        }
    }

    @Test func onFlowTakesOnlyTheOtherFlowsName() async throws {
        let (session, _, _, isArmed) = try await armed("Ingest.cat; status=ok", task: "On Flow")
        #expect(isArmed)
        #expect(session.armedDescription == "Run after Ingest.cat finishes (trigger)")
    }

    @Test func editImageIsServed() {
        #expect(TaskModels.isServedByExecutor("Edit Image"))
    }

    @Test func setFieldWritesAnyKeyAsAColumn() throws {
        let (_, dir) = try workspace()
        let item = try TableTool.tableItem(columns: ["id"], rows: [[1], [2]], in: dir)
        let out = try table(try TableTool.setField(settings: "status=escalated", from: item))
        #expect(out == Table(columns: ["id", "status"], rows: [["1", "escalated"], ["2", "escalated"]]))
        let again = try table(try TableTool.setField(settings: "id=9", from: item))
        #expect(again == Table(columns: ["id"], rows: [["9"], ["9"]]))
    }
}
