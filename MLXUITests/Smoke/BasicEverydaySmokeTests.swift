import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import MLXUIKit

/// BV-5 (`RSI/DelegateBasicEverydayBacklog.md`): Basic flows 21-25 with the **real** models, end to end, with peak memory recorded.
///
/// A flow's test runs only when `MLXUI_BASIC_EVERYDAY_SMOKE=1` reaches the test process (`TEST_RUNNER_…` from the command line) and
/// every model its rows resolve to is installed in `ModelStore.shared` (the Direct edition's store on an unsandboxed host).
/// A skipped test never counts as a pass. Output lines follow `ModelSmoke`.
nonisolated enum BasicEverydayRealLoad {
    static func ready(_ flowID: String) -> Bool {
        guard ProcessInfo.processInfo.environment["MLXUI_BASIC_EVERYDAY_SMOKE"] == "1",
              let doc = try? GalleryLoader.loadDocument(flowID: flowID) else { return false }
        let catalog = BasicShowcaseRealLoad.catalog()
        let result = FlowPreflight.run(doc, catalog: catalog, installedModelIDs: BasicExpansionRealLoad.installedIDs(catalog),
                                       totalRAMGB: 19, claimableModelIDs: Set(catalog.map(\.id)))
        return !result.needs.isEmpty && !result.isBlocked && result.toDownload.isEmpty
    }
}

@Suite(.serialized)
@MainActor
struct BasicEverydaySmokeTests {
    static let row = "BV5"

    private final class RegistryBox: @unchecked Sendable {
        let registry: ModelRegistry
        @MainActor init() {
            registry = ModelRegistry()
            for module in installedModules { module.register(into: registry) }
        }
    }

    /// Runs one flow in a temporary folder and hands that folder and the peak footprint to `check`.
    private func run(_ flowID: String, check: (URL, Double) async throws -> Void) async throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("bv5-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let ws = try #require(FlowWorkspace(root: base.appendingPathComponent("flows")))
        try ws.prepare(flowID: flowID, sourceDir: GalleryLoader.resourcesDirectory,
                       bundledAssets: GalleryLoader.bundledAssets(flowID: flowID))
        let catalog = BasicShowcaseRealLoad.catalog()
        let box = RegistryBox()
        let executor = RealExecutor(workspace: ws, flowID: flowID, blobDirectory: base.appendingPathComponent("blobs"),
                                    makeModelStage: { model, config in
                                        try await MainActor.run {
                                            guard let resolved = box.registry.bestModule(for: model) else {
                                                throw StageError.unsupportedModel(id: model.id, kind: model.runnerKind)
                                            }
                                            return try resolved.sdk.makeStage(for: model, config: config)
                                        }
                                    },
                                    installedModelIDs: BasicExpansionRealLoad.installedIDs(catalog), catalog: catalog)
        let doc = try GalleryLoader.loadDocument(flowID: flowID)
        let sampler = ModelSmoke.PeakSampler()
        let watcher = Task.detached {
            while !Task.isCancelled {
                sampler.note(ModelSmoke.physMiB())
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        defer { watcher.cancel() }
        let events = try await ModelSmoke.measure(flowID) { try await FlowInterpreter.run(doc, executor: executor) }
        let failed = events.filter { $0.kind == .rowFailed }
        ModelSmoke.check(Self.row, "\(flowID).no-row-failed", failed.isEmpty, failed.map { "\($0.path): \($0.message ?? "")" }.joined(separator: "; "))
        try await check(ws.directory(for: flowID), sampler.peak)
    }

    private nonisolated func text(_ url: URL) throws -> String { try String(contentsOf: url, encoding: .utf8) }

    private nonisolated func image(_ url: URL) throws -> CGImage {
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil))
        return try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
    }

    private nonisolated func samples(_ url: URL) throws -> (values: [Float], rate: Double) {
        let file = try AVAudioFile(forReading: url)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let channel = try #require(buffer.floatChannelData)
        return (Array(UnsafeBufferPointer(start: channel[0], count: Int(buffer.frameLength))), file.processingFormat.sampleRate)
    }

    /// Mean absolute difference per channel, 0 to 255, after drawing both pictures at 64x64.
    private nonisolated func difference(_ a: CGImage, _ b: CGImage) -> Double {
        func bytes(_ image: CGImage) -> [UInt8] {
            var out = [UInt8](repeating: 0, count: 64 * 64 * 4)
            out.withUnsafeMutableBytes { raw in
                CGContext(data: raw.baseAddress, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 256,
                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?
                    .draw(image, in: CGRect(x: 0, y: 0, width: 64, height: 64))
            }
            return out
        }
        let x = bytes(a), y = bytes(b)
        return zip(x, y).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(x.count)
    }

    @Test(.enabled(if: BasicEverydayRealLoad.ready("21-EditAPhoto"), "needs MLXUI_BASIC_EVERYDAY_SMOKE=1 and FLUX.2 Klein 4B installed"))
    func flow21_theEditedPhotoKeepsItsShapeAndChanges() async throws {
        try await run("21-EditAPhoto") { dir, peak in
            let before = try image(dir.appendingPathComponent("photo.jpg")), url = dir.appendingPathComponent("photo-edited.png")
            let after = try image(url)
            let shape = abs(Double(before.width) / Double(before.height) - Double(after.width) / Double(after.height))
            ModelSmoke.check(Self.row, "21.same-shape", shape < 0.03, "\(before.width)x\(before.height) -> \(after.width)x\(after.height)")
            let changed = difference(before, after)
            ModelSmoke.check(Self.row, "21.pixels-changed", changed > 0.5, String(format: "mean difference %.2f", changed))
            ModelSmoke.check(Self.row, "21.peak-under-7.5-GB", peak * 1_048_576 < 7.5e9, String(format: "%.0f MiB", peak))
            if ModelSmoke.out != nil { try ModelSmoke.artifact("BV5-21", "photo-edited.png", copying: url, judge: "The same kitten with a small blue bow tie.") }
        }
    }

    /// The first 0.75 s of the memo is fan noise only. The words are checked with Whisper Small when it is installed.
    @Test(.enabled(if: BasicEverydayRealLoad.ready("22-CleanUpRecording"), "needs MLXUI_BASIC_EVERYDAY_SMOKE=1 and DeepFilterNet 3 installed"))
    func flow22_theNoiseDropsAndTheWordsSurvive() async throws {
        try await run("22-CleanUpRecording") { dir, _ in
            func pause(_ name: String) throws -> Float {
                let s = try samples(dir.appendingPathComponent(name))
                return ModelSmoke.levels(Array(s.values[Int(0.15 * s.rate)..<Int(0.6 * s.rate)])).rms
            }
            let before = try pause("noisy-memo.wav"), after = try pause("clean-memo.wav")
            let drop = 20 * log10(before / max(after, 1e-7))
            ModelSmoke.check(Self.row, "22.pause-noise-drops-10-dB", drop >= 10, String(format: "%.1f dB", drop))
            let clean = dir.appendingPathComponent("clean-memo.wav")
            if ModelSmoke.out != nil { try ModelSmoke.artifact("BV5-22", "clean-memo.wav", copying: clean, judge: "The voice is clear and the fan is gone.") }

            let catalog = BasicShowcaseRealLoad.catalog()
            guard let whisper = catalog.first(where: { $0.hfModelId == "mlx-community/whisper-small-asr-fp16" }),
                  BasicExpansionRealLoad.installedIDs(catalog).contains(whisper.id) else {
                return ModelSmoke.info(Self.row, "22.words", "NOT CHECKED: Whisper Small isn't installed")
            }
            let module = try #require(RegistryBox().registry.bestModule(for: whisper))
            let audio = try samples(clean)
            let heard = try await module.sdk.makeStage(for: whisper, config: .default)
                .run(.audio(AudioBuffer(samples: audio.values, sampleRate: Int(audio.rate)))) { _ in }
            guard case .text(let words) = heard else {
                ModelSmoke.check(Self.row, "22.words", false, "no text back")
                return
            }
            let lower = words.lowercased()
            ModelSmoke.check(Self.row, "22.words", (lower.contains("half past nine") || lower.contains("half past 9"))
                             && (lower.contains("twelve boxes") || lower.contains("12 boxes")), words)
        }
    }

    @Test(.enabled(if: BasicEverydayRealLoad.ready("23-FindThePassage"), "needs MLXUI_BASIC_EVERYDAY_SMOKE=1 and Qwen3-VL Reranker 2B installed"))
    func flow23_theReimbursementPassageComesFirst() async throws {
        try await run("23-FindThePassage") { dir, _ in
            let saved = try text(dir.appendingPathComponent("best-passages.md"))
            print("RAW|BV5-23|\(saved)")
            let parts = saved.components(separatedBy: "\n\n---\n\n")
            ModelSmoke.check(Self.row, "23.two-passages", parts.count == 2, "\(parts.count)")
            ModelSmoke.check(Self.row, "23.travel-and-expenses-first", parts.first?.contains("the full cost is reimbursed") == true, saved)
        }
    }

    /// The recording's turns, from how it was made: A 0.30-5.09, B 5.49-13.01, A 13.41-17.05, B 17.46-20.86.
    @Test(.enabled(if: BasicEverydayRealLoad.ready("24-WhoSpokeWhen"), "needs MLXUI_BASIC_EVERYDAY_SMOKE=1, Sortformer 4spk v2.1 and Whisper Small installed"))
    func flow24_twoSpeakersTakeFourTurns() async throws {
        try await run("24-WhoSpokeWhen") { dir, _ in
            let saved = try text(dir.appendingPathComponent("meeting-record.md"))
            print("RAW|BV5-24|\(saved)")
            // The model starts a new row at each pause, so rows in a run by one speaker are one turn (ten rows, 2026-12-24).
            var turns: [(speaker: String, start: Double, end: Double)] = []
            for line in saved.split(separator: "\n") where line.hasPrefix("| Speaker ") {
                let cells = line.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
                let start = try #require(cells.dropFirst().first.flatMap(Double.init)), end = try #require(cells.dropFirst(2).first.flatMap(Double.init))
                if let last = turns.last, last.speaker == cells[0] { turns[turns.count - 1].end = end } else { turns.append((cells[0], start, end)) }
            }
            ModelSmoke.check(Self.row, "24.order-1-2-1-2", turns.map(\.speaker) == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"], saved)
            let expected = [(0.30, 5.09), (5.49, 13.01), (13.41, 17.05), (17.46, 20.86)]
            let near = turns.count == 4 && zip(turns, expected).allSatisfy { abs($0.start - $1.0) <= 1 && abs($0.end - $1.1) <= 1 }
            ModelSmoke.check(Self.row, "24.turns-within-1-s", near, "\(turns)")
            let lower = saved.lowercased()
            ModelSmoke.check(Self.row, "24.transcript-has-sign-maker", lower.contains("sign maker") || lower.contains("signmaker"), saved)
        }
    }

    @Test(.enabled(if: BasicEverydayRealLoad.ready("25-ForecastSales"), "needs MLXUI_BASIC_EVERYDAY_SMOKE=1 and Chronos-2 installed"))
    func flow25_sixMonthsInARealisticRange() async throws {
        try await run("25-ForecastSales") { dir, _ in
            let saved = try text(dir.appendingPathComponent("sales-forecast.csv"))
            print("RAW|BV5-25|\(saved)")
            let rows = saved.split(whereSeparator: \.isNewline).dropFirst().map { $0.split(separator: ",").map(String.init) }
            ModelSmoke.check(Self.row, "25.six-months", rows.map { String(($0.first ?? "").prefix(7)) } == (1...6).map { "2026-0\($0)" }, saved)
            let numbers = rows.map { $0.dropFirst().compactMap(Double.init) }
            ModelSmoke.check(Self.row, "25.low-middle-high-in-order",
                             numbers.count == 6 && numbers.allSatisfy { $0.count == 3 && $0.allSatisfy(\.isFinite) && $0[0] <= $0[1] && $0[1] <= $0[2] }, saved)
            let middle = numbers.compactMap { $0.count == 3 ? $0[1] : nil }
            ModelSmoke.check(Self.row, "25.middle-between-4500-and-8000", middle.count == 6 && middle.allSatisfy { (4500...8000).contains($0) }, saved)
            ModelSmoke.check(Self.row, "25.february-is-lowest", middle.count == 6 && middle.min() == middle[1], saved)
        }
    }
}
