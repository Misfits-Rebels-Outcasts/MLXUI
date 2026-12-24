import Testing
import Foundation
import CoreGraphics
@testable import MLXUIKit

/// BV-4 (`RSI/DelegateBasicEverydayBacklog.md`): Basic flows 21-25 run end to end through the real interpreter, `RealExecutor`
/// and file tools, with only the models replaced by stubs (the `BasicExpansionRunTests` pattern). The saved files are real.
struct BasicEverydayRunTests {

    private nonisolated struct Stub: PipelineStage {
        let id = "bv4.stub"
        let name = "BV4 stub"
        let accepts: MediaKind
        let produces: MediaKind
        let body: @Sendable (Media) async throws -> Media
        func run(_ input: Media, progress: @Sendable @escaping (Double) -> Void) async throws -> Media {
            try require(input, accepts)
            progress(1.0)
            return try await body(input)
        }
    }

    private final class Log<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [T] = []
        func add(_ x: T) { lock.withLock { items.append(x) } }
        var values: [T] { lock.withLock { items } }
    }

    private nonisolated static func solidImage(_ width: Int, _ height: Int) throws -> CGImage {
        let ctx = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                         space: CGColorSpaceCreateDeviceRGB(),
                                         bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(CGColor(red: 0.2, green: 0.4, blue: 0.8, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return try #require(ctx.makeImage())
    }

    /// Runs one flow in a temporary folder and hands that folder to `check`.
    @MainActor private func run(_ flowID: String,
                                stages: @escaping @Sendable (ModelEntry, StageConfig) async throws -> any PipelineStage,
                                forecast: (@Sendable (String, ForecastRequest) async throws -> Chronos2Forecast)? = nil,
                                check: (URL) throws -> Void) async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("bv4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let ws = try #require(FlowWorkspace(root: base.appendingPathComponent("flows")))
        try ws.prepare(flowID: flowID, sourceDir: GalleryLoader.resourcesDirectory,
                       bundledAssets: GalleryLoader.bundledAssets(flowID: flowID))
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let catalog = try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: repo.appendingPathComponent("MLXUI/Resources/browser.json")))
            .domains.flatMap { $0.allModels }
        var executor = RealExecutor(workspace: ws, flowID: flowID, blobDirectory: base.appendingPathComponent("blobs"),
                                    makeModelStage: stages, installedModelIDs: Set(catalog.map(\.id)), catalog: catalog)
        if let forecast { executor.forecast = forecast }
        let events = try await FlowInterpreter.run(try GalleryLoader.loadDocument(flowID: flowID), executor: executor)
        let failed = events.filter { $0.kind == .rowFailed }
        #expect(failed.isEmpty, "rows failed: \(failed.map { "\($0.path): \($0.message ?? "")" })")
        try check(ws.directory(for: flowID))
    }

    // MARK: 21

    @Test @MainActor func flow21EditsRowOnesPhotoWithRowTwosWords() async throws {
        let prompts = Log<String>(), photos = Log<String>(), models = Log<String>()
        try await run("21-EditAPhoto", stages: { entry, _ in
            models.add(entry.displayName)
            return Stub(accepts: .text, produces: .image) { input in
                if case .text(let t) = input { prompts.add(t) }
                if let photo = Flux2KleinEditPhoto.current { photos.add("\(photo.cgImage.width)x\(photo.cgImage.height)") }
                return .image(ImageMedia(cgImage: try Self.solidImage(64, 48)))
            }
        }) { dir in
            let png = try Data(contentsOf: dir.appendingPathComponent("photo-edited.png"))
            #expect(png.prefix(4) == Data([0x89, 0x50, 0x4E, 0x47]))
        }
        #expect(models.values == ["FLUX.2 Klein 4B"])
        #expect(photos.values == ["740x503"], "the stage gets the kitten photo: \(photos.values)")
        #expect(prompts.values == ["Give the kitten a small blue bow tie. Keep everything else the same."])
    }

    // MARK: 22

    @Test @MainActor func flow22SavesTheCleanedRecording() async throws {
        let seen = Log<Double>()
        try await run("22-CleanUpRecording", stages: { _, _ in
            Stub(accepts: .audio, produces: .audio) { input in
                if case .audio(let a) = input { seen.add(Double(a.samples.count) / Double(a.sampleRate)) }
                return .audio(AudioBuffer(samples: [Float](repeating: 0.1, count: 4800), sampleRate: 48000))
            }
        }) { dir in
            let wav = try Data(contentsOf: dir.appendingPathComponent("clean-memo.wav"))
            #expect(wav.prefix(4) == Data("RIFF".utf8))
            #expect(wav != (try Data(contentsOf: dir.appendingPathComponent("noisy-memo.wav"))))
        }
        #expect(seen.values.count == 1 && abs((seen.values.first ?? 0) - 11.13) < 0.05, "the whole memo is cleaned: \(seen.values)")
    }

    // MARK: 23

    /// The scorer ranks two sections that are third and fourth in the handbook, best first, so file order can't pass by luck.
    @Test @MainActor func flow23SavesTheTwoBestPassagesInTheScorersOrder() async throws {
        let scored = Log<String>()
        try await run("23-FindThePassage", stages: { entry, _ in
            #expect(entry.runnerKind == .rerank)
            return Stub(accepts: .text, produces: .text) { input in
                guard case .text(let t) = input else { return .text("0") }
                scored.add(t)
                if t.contains("Season ticket loan") { return .text("0.6") }
                if t.contains("Travel and expenses") { return .text("0.4") }
                return .text("0.1")
            }
        }) { dir in
            let saved = try String(contentsOf: dir.appendingPathComponent("best-passages.md"), encoding: .utf8)
            let parts = saved.components(separatedBy: "\n\n---\n\n")
            #expect(parts.count == 2, "\(saved)")
            #expect(parts.first?.contains("borrow the price of a yearly travel pass") == true)
            #expect(parts.last?.contains("the full cost is reimbursed") == true)
        }
        #expect(scored.values.count == 7, "one score per heading")
        #expect(scored.values.allSatisfy { $0.hasPrefix("How do I get my money back for a train ticket?\n") })
    }

    // MARK: 24

    @Test @MainActor func flow24PutsTheSpeakerTableAboveTheTranscript() async throws {
        let transcript = "Good morning. Let's start with the shop opening."
        let kinds = Log<String>()
        try await run("24-WhoSpokeWhen", stages: { entry, _ in
            kinds.add("\(entry.runnerKind)")
            let isASR = entry.runnerKind == .asr
            return Stub(accepts: .audio, produces: .text) { _ in
                .text(isASR ? transcript : "speaker,start,end\n1,0.300,5.100\n2,5.500,13.000\n")
            }
        }) { dir in
            let saved = try String(contentsOf: dir.appendingPathComponent("meeting-record.md"), encoding: .utf8)
            let table = try #require(saved.range(of: "| Speaker 2 |"), "\(saved)")
            let words = try #require(saved.range(of: transcript), "\(saved)")
            #expect(table.upperBound < words.lowerBound)
            #expect(saved.hasPrefix("WHO SPOKE WHEN (times in seconds)\n\n|") && saved.contains("WHAT WAS SAID\n\n\(transcript)"), "\(saved)")
        }
        #expect(kinds.values.count == 2 && kinds.values.last == "asr", "\(kinds.values)")
    }

    // MARK: 25

    @Test @MainActor func flow25SavesTheNextSixMonths() async throws {
        let seen = Log<[Double?]>()
        try await run("25-ForecastSales", stages: { entry, _ in
            throw StageError.unsupportedModel(id: entry.id, kind: entry.runnerKind)
        }, forecast: { _, request in
            seen.add(request.values)
            let quantiles = (0..<request.horizon).map { step in
                ForecastRequest.modelQuantileLevels.indices.map { 5000 + Double(step) * 100 + Double($0) }
            }
            return Chronos2Forecast(history: request.values, quantiles: quantiles, horizon: request.horizon,
                                    quantileLevels: request.quantileLevels, droppedPointCount: request.droppedPointCount)
        }) { dir in
            let saved = try String(contentsOf: dir.appendingPathComponent("sales-forecast.csv"), encoding: .utf8)
            let lines = saved.split(whereSeparator: \.isNewline).map(String.init)
            #expect(lines.first == "month,p10,p50,p90", "\(saved)")
            #expect(lines.dropFirst().map { String($0.prefix(7)) } == ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"], "\(saved)")
        }
        #expect(seen.values.count == 1 && seen.values.first?.count == 36 && seen.values.first?.last == 7515)
    }
}
