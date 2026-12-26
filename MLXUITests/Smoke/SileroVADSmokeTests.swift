import AppKit
import AVFoundation
import Foundation
import MLX
import MLXAudioVAD
import SwiftUI
import Testing
@testable import MLXUIKit

private typealias AudioBuffer = MLXUIKit.AudioBuffer

/// Silero VAD on the real files, through the Run screen's own model and leasing stage. The recordings are made with the Mac's
/// voices between known gaps, so where the speech is, is known. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/silero-vad-v6 --suite SileroVADSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(SileroVADCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct SileroVADSmokeTests {
    private static let row = "SV6-1"
    private static let hfID = SileroVADCheckpoint.repository
    private static let rate = SpeechActivity.sampleRate

    private static let sentences = [
        ("Samantha", "Good morning everyone. I want to start with the schedule for the release."),
        ("Anna", "Haben Sie die Unterlagen für das Treffen am Donnerstag schon bekommen?"),
        ("Thomas", "Je les ai lus hier soir et j'ai seulement deux petites questions."),
        ("Daniel", "Almost. Two pages are left, and I will send them to you before the end of the day."),
    ]

    /// The sentences with `gap` seconds between them, over a background made by `noise`.
    private func recording(_ name: String, gap: Double, noise: (Int) -> Float) throws -> (AudioBuffer, [SpeechStretch]) {
        var samples = [Float](repeating: 0, count: Int(gap * Double(Self.rate)))
        var spoken: [SpeechStretch] = []
        for (index, (voice, text)) in Self.sentences.enumerated() {
            let clip = try AudioResampler.resample(
                AudioFileReader.read(ModelSmoke.say(text, voice: voice, name: "silero-\(name)-\(index)")), to: Self.rate).samples
            let first = clip.firstIndex { abs($0) > 0.01 } ?? 0, last = clip.lastIndex { abs($0) > 0.01 } ?? clip.count - 1
            let start = Double(samples.count) / Double(Self.rate)
            samples += clip[first ... last]
            spoken.append(SpeechStretch(start: start, end: Double(samples.count) / Double(Self.rate)))
            samples += [Float](repeating: 0, count: Int(gap * Double(Self.rate)))
        }
        for index in samples.indices { samples[index] += noise(index) }
        return (AudioBuffer(samples: samples, sampleRate: Self.rate), spoken)
    }

    private func finished(_ name: String, _ audio: AudioBuffer, copies: Int = 1, dir: URL) async throws -> SileroVADRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("silero-smoke", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("\(name).wav")
        try write(audio, copies: copies, to: url)
        let probe = SileroVADStage(modelID: entry.id) { samples, progress in
            try await SileroVADEngine.detect(samples, modelDirectory: dir, progress: progress)
        }
        let model = SileroVADRunModel()
        model.choose(url)
        try await ModelSmoke.measure(name) {
            await model.start(stage: LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true))?.value
        }
        return model
    }

    /// Written piece by piece, so the test's own memory doesn't hide what the app uses.
    private func write(_ audio: AudioBuffer, copies: Int, to url: URL) throws {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: Double(Self.rate), channels: 1))
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.samples.count)))
        buffer.frameLength = buffer.frameCapacity
        for index in audio.samples.indices { buffer.floatChannelData?[0][index] = audio.samples[index] }
        for _ in 0 ..< copies { try file.write(from: buffer) }
    }

    /// The share of the spoken time that was found, and the share of what was found that was really speech.
    private func check(_ name: String, _ model: SileroVADRunModel, _ spoken: [SpeechStretch], found: Double, right: Double) {
        let overlap = spoken.reduce(0) { sum, part in
            sum + model.stretches.reduce(0) { $0 + max(0, min($1.end, part.end) - max($1.start, part.start)) }
        }
        let recall = overlap / spoken.reduce(0) { $0 + $1.duration }, precision = overlap / max(model.speechSeconds, 0.001)
        ModelSmoke.check(Self.row, "\(name).found", recall >= found, String(format: "%.1f %%", recall * 100))
        ModelSmoke.check(Self.row, "\(name).right", precision >= right, String(format: "%.1f %%", precision * 100))
        ModelSmoke.check(Self.row, "\(name).parts", model.stretches.count == spoken.count, "\(model.stretches.count) of \(spoken.count)")
    }

    @Test func a_installs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for component in SileroVADCheckpoint.components {
            let path = dir.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
    }

    @Test func b_findsSpeechInThreeLanguages() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (quiet, spoken) = try recording("quiet", gap: 3) { _ in 0 }
        let model = try await finished("quiet", quiet, dir: dir)
        model.minSilence = 1
        check("quiet", model, spoken, found: 0.95, right: 0.93)
        await model.prepareSpeechOnly()?.value
        let saved = try #require(model.savedSpeech)
        let seconds = Double(try AVAudioFile(forReading: saved).length) / Double(Self.rate)
        ModelSmoke.check(Self.row, "saved.length", abs(seconds - model.speechSeconds) < 0.05, "\(seconds) s")
        try ModelSmoke.artifact(Self.row, "speech-only.wav", copying: saved, judge: "Are all four sentences complete, with the long pauses gone?")
        model.close()

        var generator = SystemRandomNumberGenerator()
        let (noisy, noisySpoken) = try recording("noisy", gap: 3) { _ in Float.random(in: -0.02 ... 0.02, using: &generator) }
        let second = try await finished("noisy", noisy, dir: dir)
        second.minSilence = 1
        check("noisy", second, noisySpoken, found: 0.9, right: 0.9)
        second.close()
    }

    private static func chord(at time: Double) -> Float {
        let note = Int(time * 2)
        let steps: [Double] = [0, 5, 7, 3]
        let root = 220 * pow(2, steps[note % 4] / 12)
        var sum = 0.0
        for ratio in [1, 1.26, 1.5] { sum += sin(2 * Double.pi * root * ratio * time) }
        return Float(0.1 * exp(-3 * (time * 2 - Double(note))) * sum)
    }

    @Test func c_soundsThatAreNotSpeech() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let seconds = 20
        let hiss = (0 ..< Self.rate * seconds).map { _ in Float.random(in: -0.1 ... 0.1) }
        // Three-note chords that change every half second, with a decay.
        let music = (0 ..< Self.rate * seconds).map { Self.chord(at: Double($0) / Double(Self.rate)) }
        for (name, samples) in [("silence", [Float](repeating: 0, count: Self.rate * seconds)), ("hiss", hiss), ("music", music)] {
            let model = try await finished(name, AudioBuffer(samples: samples, sampleRate: Self.rate), dir: dir)
            ModelSmoke.check(Self.row, "\(name).no-speech", model.activity != nil && model.speechSeconds < 1,
                             "\(model.speechSeconds) s \(model.errorText ?? "")")
            model.close()
        }
    }

    /// The package's own whole-recording call gives the reference; then ten minutes in lanes against the same in one go.
    @Test func d_matchesThePackageAndIsRepeatable() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, _) = try recording("parity", gap: 1) { _ in 0 }
        let samples = audio.samples
        let reference = try await MLXErrorGuard.guardedRun {
            try SileroVADEngine.load(dir).predictProba(MLXArray(samples)).asArray(Float.self)
        }
        let once = try await SileroVADEngine.detect(samples, modelDirectory: dir)
        let again = try await SileroVADEngine.detect(samples, modelDirectory: dir)
        let worst = zip(reference, once.probabilities).map { abs($0 - $1) }.max() ?? 1
        ModelSmoke.check(Self.row, "parity", reference.count == once.probabilities.count && worst < 0.001, "worst difference \(worst)")
        ModelSmoke.check(Self.row, "repeat.same-answer", once == again)

        let long = Array(repeatElement(samples, count: 600 * Self.rate / samples.count).joined())
        let clock = ContinuousClock()
        var whole = once, lanes = once
        let wholeTime = try await clock.measure { whole = try await SileroVADEngine.detect(long, modelDirectory: dir, maxLanes: 1) }
        let laneTime = try await clock.measure { lanes = try await SileroVADEngine.detect(long, modelDirectory: dir) }
        let differences = zip(whole.probabilities, lanes.probabilities).map { abs($0 - $1) }
        ModelSmoke.info(Self.row, "lanes.time", "ten minutes: \(wholeTime) in one go, \(laneTime) in lanes")
        ModelSmoke.info(Self.row, "lanes.difference", "worst \(differences.max() ?? 1), over 0.05: \(differences.filter { $0 > 0.05 }.count) of \(differences.count)")
        // A lane starts with ten seconds of memory, not all of it, so an edge may move by a step or two of 32 ms.
        let one = whole.stretches(minSilence: 0.5), many = lanes.stretches(minSilence: 0.5)
        let moved = zip(one, many).map { max(abs($0.start - $1.start), abs($0.end - $1.end)) }.max() ?? 1
        ModelSmoke.check(Self.row, "lanes.same-parts", one.count == many.count && moved < 0.1,
                         "\(one.count) and \(many.count) parts, edges moved by at most \(moved) s")
    }

    /// Freed memory may stay with the process for reuse; samples that are never freed would add 220 MiB every time.
    @Test func h_memoryDoesNotGrow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        var after: [Double] = []
        for _ in 0 ..< 4 {
            _ = try await SileroVADEngine.detect([Float](repeating: 0.01, count: Self.rate * 3_600), modelDirectory: dir)
            after.append(ModelSmoke.physMiB())
        }
        ModelSmoke.check(Self.row, "memory.no-growth", after[3] - after[0] < 100, after.map { "\(Int($0))" }.joined(separator: ", ") + " MiB")
    }

    /// The longest recording it takes. Memory and time are what this is for.
    @Test func e_threeHours() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, spoken) = try recording("long", gap: 3) { _ in 0 }
        let copies = SileroVADEngine.maxSeconds * Self.rate / audio.samples.count
        let model = try await finished("three-hours", audio, copies: copies, dir: dir)
        model.minSilence = 1
        ModelSmoke.check(Self.row, "three-hours.parts", abs(model.stretches.count - copies * spoken.count) <= copies / 10,
                         "\(model.stretches.count) of \(copies * spoken.count) \(model.errorText ?? "")")
        let file = model.audioURL
        model.close()
        if let file { try? FileManager.default.removeItem(at: file) }   // 0.7 GB
    }

    @Test func f_stopsWhenAsked() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let samples = [Float](repeating: 0.01, count: Self.rate * 3_600)
        let task = Task { try await SileroVADEngine.detect(samples, modelDirectory: dir) }
        try await Task.sleep(for: .seconds(1))
        let asked = ContinuousClock.now
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - asked
        ModelSmoke.check(Self.row, "stop", (try? result.get()) == nil && waited < .seconds(1), "\(waited)")
    }

    @Test func g_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, _) = try recording("screen", gap: 2) { _ in 0 }
        let model = try await finished("screen", audio, dir: dir)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let view = NSHostingView(rootView: SileroVADRunView(entry: entry, stage: SileroVADStage(modelID: entry.id), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 640, height: 700)
        // A table only makes its rows inside a window.
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        defer { window.close() }
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(300))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try ModelSmoke.artifact(Self.row, "screen.png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is it clear where the speech is?")
    }

    /// Read Audio, `Remove Silence`, Save Audio, through the executor, against what the Run screen finds in the same recording.
    @Test func i_theRemoveSilenceRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("silence-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        let (talk, spoken) = try recording("row", gap: 3) { _ in 0 }
        let quiet = AudioBuffer(samples: [Float](repeating: 0, count: Self.rate * 10), sampleRate: Self.rate)
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Audio   talk.wav\n2. Remove Silence   Silero VAD v6\n3. Save Audio   speech.wav\n")
        for (name, audio) in [("row", talk), ("row-silence", quiet)] {
            let flow = workspace.directory(for: name)
            try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
            try write(audio, copies: 1, to: flow.appendingPathComponent("talk.wav"))
            let real = RealExecutor(workspace: workspace, flowID: name, blobDirectory: base.appendingPathComponent("blobs-\(name)"),
                                    makeModelStage: { model, _ in
                SileroVADStage(modelID: model.id) { try await SileroVADEngine.detect($0, modelDirectory: dir, progress: $1) }
            }, installedModelIDs: [entry.id], catalog: [entry])
            let events = try await ModelSmoke.measure(name) { try await FlowInterpreter.run(doc, executor: real) }
            let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
            let saved = flow.appendingPathComponent("speech.wav")
            if name == "row-silence" {
                ModelSmoke.check(Self.row, "row-silence.says-so", failures.contains { $0.contains("No speech was found") }
                                 && !FileManager.default.fileExists(atPath: saved.path), "\(failures)")
                continue
            }
            ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
            let seconds = Double(try AVAudioFile(forReading: saved).length) / Double(Self.rate)
            let screen = try await finished("row-screen", audio, dir: dir)
            ModelSmoke.check(Self.row, "row.same-as-screen", abs(seconds - screen.speechSeconds) < 0.05, "\(seconds) s and \(screen.speechSeconds) s")
            screen.close()
            let talking = spoken.reduce(0) { $0 + $1.duration }, whole = Double(audio.samples.count) / Double(Self.rate)
            ModelSmoke.check(Self.row, "row.length", seconds > talking * 0.95 && seconds < talking * 1.1,
                             String(format: "%.1f s kept of %.1f s, %.1f s of it speech", seconds, whole, talking))
            try ModelSmoke.artifact(Self.row, "row-speech.wav", data: Data(contentsOf: saved), judge: "Are all four sentences complete, with the long pauses gone?")
        }
    }
}
