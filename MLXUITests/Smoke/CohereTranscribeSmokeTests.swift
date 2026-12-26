import AppKit
import Foundation
import SwiftUI
import Testing
@testable import MLXUIKit

/// Cohere Transcribe 2 Nano on the real files, through the Run screen's own model and leasing stage. The recordings are made
/// with the Mac's voices, so the words and the start of each sentence are known. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/cohere-transcribe-2.0-nano-8bit --suite CohereTranscribeSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(CohereTranscribeCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct CohereTranscribeSmokeTests {
    private static let row = "CT-1"
    private static let hfID = CohereTranscribeCheckpoint.repository
    private static let rate = CohereTranscribeEngine.sampleRate

    private struct Sentence { let text: String, start: Double, end: Double }

    private static let texts: [(code: String, voice: String, sentences: [String])] = [
        ("en", "Samantha", [
            "Good morning everyone, thanks for joining the call today.",
            "The build is nearly ready, but the last tests are still running.",
            "Two pages are left, and I will send them to you for review before the end of the day.",
        ]),
        ("de", "Anna", [
            "Guten Morgen, haben Sie die Unterlagen für das Treffen am Donnerstag schon bekommen?",
            "Ich habe sie gestern Abend gelesen und nur zwei kleine Fragen dazu.",
            "Dann besprechen wir die Fragen am besten gleich zu Beginn des Treffens.",
        ]),
        ("fr", "Thomas", [
            "Bonjour, est-ce que vous avez reçu les documents pour la réunion de jeudi ?",
            "Je les ai lus hier soir et j'ai seulement deux petites questions.",
            "Nous pouvons en parler au début de la réunion.",
        ]),
    ]

    /// The sentences, one after another with a second between them.
    private func recording(_ code: String) throws -> (audio: AudioBuffer, sentences: [Sentence]) {
        let source = try #require(Self.texts.first { $0.code == code })
        var samples = [Float](repeating: 0, count: Self.rate)
        var sentences: [Sentence] = []
        for (index, text) in source.sentences.enumerated() {
            let clip = try AudioResampler.resample(
                AudioFileReader.read(ModelSmoke.say(text, voice: source.voice, name: "cohere-\(code)-\(index)")), to: Self.rate).samples
            let first = clip.firstIndex { abs($0) > 0.01 } ?? 0, last = clip.lastIndex { abs($0) > 0.01 } ?? clip.count - 1
            let start = Double(samples.count) / Double(Self.rate)
            samples += clip[first ... last]
            sentences.append(Sentence(text: text, start: start, end: Double(samples.count) / Double(Self.rate)))
            samples += [Float](repeating: 0, count: Self.rate)
        }
        return (AudioBuffer(samples: samples, sampleRate: Self.rate), sentences)
    }

    private func stage(_ dir: URL, language: String?) throws -> any PipelineStage {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let probe = CohereTranscribeStage(modelID: entry.id, language: language, timesWords: true, directory: dir)
        return LeasingStage(model: entry, config: StageConfig(language: language), probe: probe, perRun: true)
    }

    private func finished(_ name: String, _ audio: AudioBuffer, language: String? = nil, dir: URL) async throws -> CohereTranscribeRunModel {
        let url = try ModelSmoke.artifact(Self.row, "\(name).wav", data: AudioWriter.wavData(audio))
        let model = CohereTranscribeRunModel()
        let stage = try stage(dir, language: language)
        try await ModelSmoke.measure(name) { await model.start(audioURL: url, stage: stage)?.value }
        if let transcript = model.transcript { try ModelSmoke.artifact(Self.row, "\(name).txt", text: transcript.text + "\n\n" + transcript.srt) }
        return model
    }

    private func checkWords(_ name: String, _ text: String, _ sentences: [Sentence]) {
        let wrong = ModelSmoke.wordErrorRate(reference: sentences.map(\.text).joined(separator: " "), hypothesis: text)
        ModelSmoke.check(Self.row, "\(name).words", wrong <= 0.1, String(format: "%.1f %% wrong", wrong * 100))
    }

    private func check(_ name: String, _ model: CohereTranscribeRunModel, _ sentences: [Sentence]) throws {
        let transcript = try #require(model.transcript, "\(name): \(model.errorText ?? "no transcript")")
        checkWords(name, transcript.text, sentences)
        let words = transcript.words
        let ordered = zip(words, words.dropFirst()).allSatisfy { $0.end <= $1.start + 0.001 } && words.allSatisfy { $0.end > $0.start }
        ModelSmoke.check(Self.row, "\(name).in-order", ordered && !transcript.missesTimes, "\(words.count) words")
        ModelSmoke.check(Self.row, "\(name).words-are-the-text", words.map(\.text).joined(separator: " ") == transcript.text)
        // A sentence starts and ends where a word does.
        let starts = sentences.map { sentence in words.map { abs($0.start - sentence.start) }.min() ?? .infinity }
        let ends = sentences.map { sentence in words.map { abs($0.end - sentence.end) }.min() ?? .infinity }
        let worst = max(starts.max() ?? .infinity, ends.max() ?? .infinity)
        ModelSmoke.check(Self.row, "\(name).times", worst <= 0.25, String(format: "%.2f s off at most", worst))
        let inside = words.filter { word in sentences.contains { word.start >= $0.start - 0.25 && word.end <= $0.end + 0.25 } }
        ModelSmoke.check(Self.row, "\(name).no-word-in-a-pause", inside.count == words.count, "\(inside.count) of \(words.count)")
    }

    @Test func a_installs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for component in CohereTranscribeCheckpoint.components {
            let path = dir.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
    }

    @Test func b_threeLanguagesDetectedAndPicked() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (code, _, _) in Self.texts {
            let (audio, sentences) = try recording(code)
            try check("\(code)-auto", try await finished("\(code)-auto", audio, dir: dir), sentences)
            try check("\(code)-picked", try await finished("\(code)-picked", audio, language: code, dir: dir), sentences)
        }
        let (audio, _) = try recording("de")
        let first = try await finished("repeat-1", audio, dir: dir), second = try await finished("repeat-2", audio, dir: dir)
        ModelSmoke.check(Self.row, "repeat.same-answer", first.transcript != nil && first.transcript == second.transcript)
    }

    @Test func c_silenceAndNoise() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let silent = try await finished("silence", AudioBuffer(samples: [Float](repeating: 0, count: Self.rate * 5), sampleRate: Self.rate), dir: dir)
        ModelSmoke.check(Self.row, "silence.says-so", silent.errorText?.contains("no sound") == true, silent.errorText ?? "-")
        let hum = (0 ..< Self.rate * 8).map { Float(0.05 * sin(Double($0) * 0.05)) }
        let tone = try await finished("hum", AudioBuffer(samples: hum, sampleRate: Self.rate), dir: dir)
        ModelSmoke.info(Self.row, "hum", tone.transcript?.text ?? tone.errorText ?? "-")
        ModelSmoke.check(Self.row, "hum.ends-normally", tone.transcript != nil || tone.errorText != nil)
        let blip = try await finished("blip", AudioBuffer(samples: [0.1, -0.1, 0.1], sampleRate: Self.rate), dir: dir)
        ModelSmoke.check(Self.row, "blip.ends-normally", blip.transcript != nil || blip.errorText != nil, blip.errorText ?? "-")
    }

    /// Real length: the English recording repeated. Memory is what these runs are for.
    @Test func d_longRecordings() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, sentences) = try recording("en")
        let clip = Double(audio.samples.count) / Double(Self.rate)
        for seconds in [600.0, 3_600.0] {
            let copies = Int(seconds / clip)
            let long = AudioBuffer(samples: Array(repeatElement(audio.samples, count: copies).joined()), sampleRate: Self.rate)
            let expected = (0 ..< copies).flatMap { copy in
                sentences.map { Sentence(text: $0.text, start: $0.start + Double(copy) * clip, end: $0.end + Double(copy) * clip) }
            }
            let started = ContinuousClock.now
            let model = try await finished("long-\(Int(seconds))", long, dir: dir)
            ModelSmoke.info(Self.row, "long-\(Int(seconds)).took", "\(ContinuousClock.now - started)")
            let transcript = try #require(model.transcript, "\(model.errorText ?? "no transcript")")
            let words = ModelSmoke.words(transcript.text).count, spoken = expected.reduce(0) { $0 + ModelSmoke.words($1.text).count }
            ModelSmoke.check(Self.row, "long-\(Int(seconds)).words", abs(words - spoken) <= spoken / 20, "\(words) of \(spoken)")
            let last = try #require(transcript.words.last), end = try #require(expected.last?.end)
            ModelSmoke.check(Self.row, "long-\(Int(seconds)).last-word", abs(last.end - end) <= 0.25 && !transcript.missesTimes,
                             String(format: "%.2f s, spoken until %.2f s", last.end, end))
        }
    }

    @Test func e_stops() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, _) = try recording("en")
        let long = AudioBuffer(samples: Array(repeatElement(audio.samples, count: 30).joined()), sampleRate: Self.rate)
        let url = try ModelSmoke.artifact(Self.row, "stop.wav", data: AudioWriter.wavData(long))
        let model = CohereTranscribeRunModel()
        let task = model.start(audioURL: url, stage: try stage(dir, language: nil))
        for _ in 0 ..< 1_000 where model.progress < 0.1 && model.isRunning { try await Task.sleep(for: .milliseconds(20)) }
        let started = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop.ends-quickly", ContinuousClock.now - started < .seconds(3) && model.transcript == nil
                         && model.errorText == nil && !model.isRunning, "\(ContinuousClock.now - started), \(model.errorText ?? "no error")")
    }

    @Test func f_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let model = try await finished("screen", try recording("en").audio, dir: dir)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        for (name, times) in [("text", false), ("word-times", true)] {
            let view = NSHostingView(rootView: CohereTranscribeRunView(entry: entry, makeStage: { _ in CohereTranscribeStage(modelID: entry.id) },
                                                                       model: model, showsTimes: times)
                .background(Color(nsColor: .windowBackgroundColor)))
            view.frame = NSRect(x: 0, y: 0, width: 640, height: 680)
            view.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(300))
            let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
            view.cacheDisplay(in: view.bounds, to: bitmap)
            try ModelSmoke.artifact(Self.row, "screen-\(name).png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                    judge: "Is the \(times ? "list of word times" : "text") easy to read?")
        }
    }

    /// Read Audio, `Transcribe`, Save Text, through the executor. Neither row names a language.
    @Test func g_theTranscribeRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        for code in ["de", "en"] {
            let name = "row-\(code)"
            let (audio, sentences) = try recording(code)
            let flow = workspace.directory(for: name)
            try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
            try AudioWriter.wavData(audio).write(to: flow.appendingPathComponent("a.wav"))
            let real = RealExecutor(workspace: workspace, flowID: name, blobDirectory: base.appendingPathComponent("blobs-\(name)"),
                                    makeModelStage: { model, config in
                _ = try CohereTranscribeSDK().makeStage(for: model, config: config)
                return CohereTranscribeStage(modelID: model.id, directory: dir)
            }, installedModelIDs: [entry.id], catalog: [entry])
            let doc = try CatParser.parse("mlxflow 0.8\n1. Read Audio   a.wav\n2. Transcribe   Cohere Transcribe 2 Nano\n3. Save Text   a.txt\n")
            let events = try await FlowInterpreter.run(doc, executor: real)
            let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
            ModelSmoke.check(Self.row, "\(name).runs", failures.isEmpty, "\(failures)")
            let text = try String(contentsOf: flow.appendingPathComponent("a.txt"), encoding: .utf8)
            try ModelSmoke.artifact(Self.row, "\(name).txt", text: text)
            checkWords(name, text, sentences)
        }
    }
}
