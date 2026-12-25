import AppKit
import AVFoundation
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// HTDemucs on the real file, through the Run screen's own model and leasing stage. The songs come from `MLXUI_SMOKE_SONGS`, a folder with
/// `sung.wav` and `instrumental.wav`; without it only the reference and the made-up signal run. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/htdemucs-ft-vocals-mlx --suite DemucsSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(DemucsCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct DemucsSmokeTests {
    private static let row = "HD-1"
    private static let hfID = DemucsCheckpoint.repository
    private static var songs: URL? { ProcessInfo.processInfo.environment["MLXUI_SMOKE_SONGS"].map { URL(fileURLWithPath: $0, isDirectory: true) } }

    private func finished(_ name: String, _ song: URL, dir: URL) async throws -> DemucsRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let stage = LeasingStage(model: entry, config: StageConfig(), probe: DemucsStage(modelID: entry.id) { song, tracks, progress in
            try await DemucsEngine.split(song, into: tracks, modelDirectory: dir, progress: progress)
        }, perRun: true)
        let model = DemucsRunModel()
        model.choose(song)
        try await ModelSmoke.measure(name) { await model.start(stage: stage)?.value }
        return model
    }

    private func decibels(_ url: URL) throws -> Double {
        let file = try AVAudioFile(forReading: url)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let data = try #require(buffer.floatChannelData)
        var sum = 0.0
        for c in 0 ..< Int(file.processingFormat.channelCount) { for n in 0 ..< Int(buffer.frameLength) { sum += Double(data[c][n] * data[c][n]) } }
        return 10 * log10(max(sum / Double(file.length) / Double(file.processingFormat.channelCount), 1e-12))
    }

    /// Meta's own network with the same weights in PyTorch (2026-12-25), on tones, a sweep and clicks.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = DemucsNetwork(weights: try loadArrays(url: dir.appendingPathComponent(DemucsCheckpoint.weights)))
        let length = DemucsNetwork.length
        var mix: [Float] = []
        mix.reserveCapacity(length * 2)
        for n in 0 ..< length {
            let t = Double(n) / 44_100
            mix.append(Float(0.3 * sin(2 * Double.pi * 220 * t) + 0.2 * sin(2 * Double.pi * (300 + 40 * t) * t)))
            mix.append(Float(0.25 * sin(2 * Double.pi * 330 * t) + (n % 11_025 < 20 ? 0.1 : 0)))
        }
        let output = try MLXErrorGuard.read(network(MLXArray(mix, [length, 2])).reshaped(-1), as: Float.self)
        let at = [0, 1_000, 50_000, 172_000, 300_000, length - 1]
        let left: [Float] = [0.000708, -0.000101, 3.9e-05, 3.3e-05, 1.8e-05, 0.000244]
        let right: [Float] = [-0.000417, -0.000194, 5.9e-05, 6e-05, 3.5e-05, 0.000323]
        var worst: Float = 0
        for (i, n) in at.enumerated() { worst = max(worst, abs(output[n * 2] - left[i]), abs(output[n * 2 + 1] - right[i])) }
        var sums = [0.0, 0.0]
        for n in 0 ..< length { for c in 0 ..< 2 { sums[c] += Double(output[n * 2 + c] * output[n * 2 + c]) } }
        let levels = sums.map { ($0 / Double(length)).squareRoot() }
        let close = abs(levels[0] / 6.2562e-05 - 1) < 0.05 && abs(levels[1] / 8.6080e-05 - 1) < 0.05
        ModelSmoke.check(Self.row, "reference", worst < 2e-5 && close, "worst \(worst), levels \(levels)")
    }

    @Test func b_songs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let songs = try #require(Self.songs, "set MLXUI_SMOKE_SONGS")
        // What Meta's own network makes of the singing in the same two whole songs (2026-12-25).
        for (name, original) in [("sung", -22.9), ("instrumental", -43.4)] {
            let song = songs.appendingPathComponent(name + ".wav")
            let model = try await finished(name, song, dir: dir)
            let tracks = try #require(model.tracks, "\(model.errorText ?? "")")
            let levels = try [song, tracks.vocals, tracks.instrumental].map(decibels)
            let detail = String(format: "song %.1f dB, vocals %.1f, instrumental %.1f", levels[0], levels[1], levels[2])
            ModelSmoke.check(Self.row, "\(name).split", abs(levels[1] - original) < 1, detail)
            for (file, judge) in [(tracks.vocals, "Only the singing?"), (tracks.instrumental, "Only the music?")] {
                try ModelSmoke.artifact(Self.row, "\(name)-\(file.lastPathComponent)", data: Data(contentsOf: file), judge: judge)
            }
            model.close()
        }
    }

    /// Ten minutes must take no more memory than thirty seconds, and Stop must be quick and leave nothing behind.
    @Test func c_aLongSongAndStop() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("long-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try autoreleasepool {
            let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2))
            let second = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44_100)), data = try #require(second.floatChannelData)
            second.frameLength = 44_100
            for c in 0 ..< 2 { for n in 0 ..< 44_100 { data[c][n] = Float(0.3 * sin(2 * Double.pi * Double(220 * (c + 1)) * Double(n) / 44_100)) } }
            let file = try AVAudioFile(forWriting: url, settings: format.settings)
            for _ in 0 ..< 600 { try file.write(from: second) }
        }
        let model = try await finished("ten-minutes", url, dir: dir)
        ModelSmoke.check(Self.row, "ten-minutes", model.tracks != nil, model.errorText ?? "")
        model.close()

        let tracks = DemucsTracks.temporary()
        defer { try? FileManager.default.removeItem(at: tracks.folder) }
        let task = Task { try await DemucsEngine.split(url, into: tracks, modelDirectory: dir) }
        try await Task.sleep(for: .seconds(6))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(4), "\(waited)")
        try await Task.sleep(for: .seconds(20))
        // Not the process's own size: after a large picture or file macOS leaves freed blocks with the app and takes them back only when
        // another app needs them (`vmmap` calls them "Malloc Large (empty)").
        // Nor macOS's own cache of drawn pictures, which it empties by itself.
        var pictures = malloc_statistics_t()
        malloc_zone_statistics(malloc_default_purgeable_zone(), &pictures)
        let used = (Int(mstats().bytes_used) - Int(pictures.size_in_use)) >> 20
        ModelSmoke.check(Self.row, "memory.comes-back", used < 400 && Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(used) MiB in use, \(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func d_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let song = try #require(Self.songs, "set MLXUI_SMOKE_SONGS").appendingPathComponent("sung.wav")
        let model = try await finished("screen", song, dir: dir)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let view = NSHostingView(rootView: DemucsRunView(entry: entry, stage: DemucsStage(modelID: entry.id), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 600, height: 440)
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(300))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try ModelSmoke.artifact(Self.row, "screen.png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is it clear how to listen and save?")
        window.contentView = nil
        window.close()
    }

    /// Read Audio, `Isolate Vocals`, Save Audio, through the executor, against what the Run screen makes of the same song.
    @Test func e_theIsolateVocalsRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let songs = try #require(Self.songs, "set MLXUI_SMOKE_SONGS"), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("isolate-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), blobs = base.appendingPathComponent("blobs")
        let flow = workspace.directory(for: "song")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: songs.appendingPathComponent("sung.wav"), to: flow.appendingPathComponent("song.wav"))
        let real = RealExecutor(workspace: workspace, flowID: "song", blobDirectory: blobs, makeModelStage: { model, _ in
            DemucsStage(modelID: model.id) { try await DemucsEngine.split($0, into: $1, modelDirectory: dir, progress: $2) }
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Audio   song.wav\n2. Isolate Vocals   HTDemucs v4 Vocals\n3. Save Audio   vocals.wav\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let files = try FileManager.default.contentsOfDirectory(at: blobs, includingPropertiesForKeys: nil).filter { $0.pathExtension == "wav" }
        let made = try #require(files.first), format = try AVAudioFile(forReading: made).fileFormat
        ModelSmoke.check(Self.row, "row.stereo", files.count == 1 && format.channelCount == 2 && format.sampleRate == 44_100, "\(files.count) files, \(format)")
        let level = try decibels(made)
        ModelSmoke.check(Self.row, "row.level", abs(level + 22.9) < 1, String(format: "%.1f dB", level))
        let saved = flow.appendingPathComponent("vocals.wav"), quiet = try decibels(saved)
        ModelSmoke.check(Self.row, "row.saved", quiet > -30 && quiet < -20, String(format: "%.1f dB", quiet))
        try ModelSmoke.artifact(Self.row, "row-vocals.wav", data: Data(contentsOf: saved), judge: "Only the singing?")
    }
}
