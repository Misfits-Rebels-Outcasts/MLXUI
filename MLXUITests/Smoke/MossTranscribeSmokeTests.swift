import AppKit
import Foundation
import SwiftUI
import Testing
@testable import MLXUIKit

/// MOSS Transcribe on the real files, through the Run screen's own model and leasing stage. Conversations are made with the
/// Mac's voices, so the words, the speakers and the times are known. Run with:
///
///     bash RSI/evals/model-smoke.sh run vanch007/mlx-MOSS-Transcribe-Diarize-8bit --suite MossTranscribeSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(MossTranscribeCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct MossTranscribeSmokeTests {
    private static let row = "MT-1"
    private static let hfID = MossTranscribeCheckpoint.repository
    private static let rate = MossTranscribeEngine.sampleRate

    private struct Turn { let speaker: Int, start: Double, end: Double, text: String }

    private static let english = [
        "Good morning everyone. Thanks for joining the call today, I want to start with the schedule for the release.",
        "Morning. The build is nearly ready, but the last tests are still running and I expect them to finish this afternoon.",
        "That sounds fine. Did the team finish the documentation for the new settings screen?",
        "Almost. Two pages are left, and I will send them to you for review before the end of the day.",
    ]
    private static let german = [
        "Guten Morgen. Haben Sie die Unterlagen für das Treffen am Donnerstag schon bekommen?",
        "Ja, vielen Dank. Ich habe sie gestern Abend gelesen und nur zwei kleine Fragen dazu.",
        "Sehr gut. Dann besprechen wir die Fragen am besten gleich zu Beginn des Treffens.",
        "Einverstanden. Ich bringe auch die neuen Zahlen aus der Buchhaltung mit.",
    ]
    private static let french = [
        "Bonjour. Est-ce que vous avez reçu les documents pour la réunion de jeudi ?",
        "Oui, merci beaucoup. Je les ai lus hier soir et j'ai seulement deux petites questions.",
        "Très bien. Nous pouvons en parler au début de la réunion.",
        "D'accord. Je vais aussi apporter les nouveaux chiffres de la comptabilité.",
    ]

    /// The turns, one after another with 0.8 seconds between them.
    private func conversation(_ name: String, _ texts: [String], voices: [String]) throws -> (audio: AudioBuffer, turns: [Turn]) {
        var samples = [Float](repeating: 0, count: Self.rate / 2)
        var turns: [Turn] = []
        for (index, text) in texts.enumerated() {
            let speaker = index % voices.count
            let clip = try AudioResampler.resample(
                AudioFileReader.read(ModelSmoke.say(text, voice: voices[speaker], name: "moss-\(name)-\(index)")), to: Self.rate).samples
            let first = clip.firstIndex { abs($0) > 0.01 } ?? 0, last = clip.lastIndex { abs($0) > 0.01 } ?? clip.count - 1
            let start = Double(samples.count) / Double(Self.rate)
            samples += clip[first ... last]
            turns.append(Turn(speaker: speaker, start: start, end: Double(samples.count) / Double(Self.rate), text: text))
            samples += [Float](repeating: 0, count: Self.rate * 4 / 5)
        }
        return (AudioBuffer(samples: samples, sampleRate: Self.rate), turns)
    }

    private func run(_ name: String, _ audio: AudioBuffer, dir: URL) async throws -> SpokenTranscript {
        let model = try await finished(name, audio, dir: dir)
        let transcript = try #require(model.transcript, "\(name): \(model.errorText ?? "no transcript")")
        try ModelSmoke.artifact(Self.row, "\(name).txt", text: transcript.plainText)
        return transcript
    }

    private func finished(_ name: String, _ audio: AudioBuffer, dir: URL) async throws -> MossTranscribeRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let url = try ModelSmoke.artifact(Self.row, "\(name).wav", data: AudioWriter.wavData(audio))
        let probe = MossTranscribeStage(modelID: entry.id) { samples, progress in
            try await MossTranscribeEngine.transcribe(samples, modelDirectory: dir, progress: progress)
        }
        let model = MossTranscribeRunModel()
        try await ModelSmoke.measure(name) {
            await model.start(audioURL: url, stage: LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true))?.value
        }
        return model
    }

    /// Every turn's time is covered mostly by one speaker, and each voice keeps its own number.
    private func check(_ name: String, _ transcript: SpokenTranscript, _ turns: [Turn], maxErrors: Double) {
        let wrong = ModelSmoke.wordErrorRate(reference: turns.map(\.text).joined(separator: " "),
                                             hypothesis: transcript.lines.map(\.text).joined(separator: " "))
        ModelSmoke.check(Self.row, "\(name).words", wrong <= maxErrors, String(format: "%.1f %% wrong", wrong * 100))
        var numbers: [Int: Set<Int>] = [:]
        var share = 1.0
        for turn in turns {
            var seconds: [Int: Double] = [:]
            for line in transcript.lines {
                guard let speaker = line.speaker else { continue }
                seconds[speaker, default: 0] += max(0, min(line.end, turn.end) - max(line.start, turn.start))
            }
            let best = seconds.max { $0.value < $1.value }
            share = min(share, (best?.value ?? 0) / (turn.end - turn.start))
            if let best { numbers[turn.speaker, default: []].insert(best.key) }
        }
        let distinct = Set(numbers.values.flatMap { $0 })
        ModelSmoke.check(Self.row, "\(name).speakers", numbers.values.allSatisfy { $0.count == 1 }
                         && distinct.count == numbers.count && transcript.speakers.count == numbers.count, "\(numbers)")
        ModelSmoke.check(Self.row, "\(name).times", share > 0.8, String(format: "the worst turn is %.0f %% covered", share * 100))
        ModelSmoke.check(Self.row, "\(name).no-notice", transcript.notice == nil, transcript.notice ?? "")
    }

    @Test func a_installs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for component in MossTranscribeCheckpoint.components {
            let path = dir.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
    }

    @Test func b_threeLanguages() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, texts, voices) in [("english", Self.english, ["Samantha", "Daniel"]),
                                      ("german", Self.german, ["Anna", "Reed (German (Germany))"]),
                                      ("french", Self.french, ["Thomas", "Sandy (French (France))"])] {
            let (audio, turns) = try conversation(name, texts, voices: voices)
            check(name, try await run(name, audio, dir: dir), turns, maxErrors: 0.1)
        }
    }

    @Test func c_threeSpeakersAndOne() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let three = try conversation("three", Self.english + Self.english.prefix(2), voices: ["Samantha", "Daniel", "Fred"])
        check("three-speakers", try await run("three-speakers", three.audio, dir: dir), three.turns, maxErrors: 0.1)
        let one = try conversation("one", Array(Self.english.prefix(2)), voices: ["Daniel"])
        check("one-speaker", try await run("one-speaker", one.audio, dir: dir), one.turns, maxErrors: 0.1)
        ModelSmoke.check(Self.row, "repeat.same-answer",
                         try await run("one-speaker-again", one.audio, dir: dir) == (try await run("one-speaker-third", one.audio, dir: dir)))
    }

    @Test func d_noSpeechAndTooLong() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let silent = try await finished("silence", AudioBuffer(samples: [Float](repeating: 0, count: Self.rate * 5), sampleRate: Self.rate), dir: dir)
        ModelSmoke.check(Self.row, "silence.says-so", silent.errorText?.contains("no sound") == true, silent.errorText ?? "-")
        let hum = (0 ..< Self.rate * 8).map { Float(0.05 * sin(Double($0) * 0.05)) }
        let tone = try await finished("hum", AudioBuffer(samples: hum, sampleRate: Self.rate), dir: dir)
        ModelSmoke.info(Self.row, "hum", tone.transcript?.plainText ?? tone.errorText ?? "-")
        ModelSmoke.check(Self.row, "hum.ends-normally", tone.transcript != nil || tone.errorText != nil)
        let long = AudioBuffer(samples: [Float](repeating: 0.1, count: Self.rate * Int(MossTranscribeEngine.maxSeconds + 5)), sampleRate: Self.rate)
        let refused = try await finished("too-long", long, dir: dir)
        ModelSmoke.check(Self.row, "too-long.is-refused", refused.errorText?.contains("Split it") == true, refused.errorText ?? "-")
    }

    /// Real length: the conversation repeated up to each length. Memory is what these runs are for.
    @Test func e_longRecordings() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, turns) = try conversation("english-long", Self.english, voices: ["Samantha", "Daniel"])
        let lengths = ModelSmoke.value("MOSS_LENGTHS")?.split(separator: ",").compactMap { Double($0) } ?? [600, MossTranscribeEngine.maxSeconds]
        for seconds in lengths {
            let clip = Double(audio.samples.count) / Double(Self.rate)
            let copies = Int(seconds / clip)
            let long = AudioBuffer(samples: Array(repeatElement(audio.samples, count: copies).joined()), sampleRate: Self.rate)
            let expected = (0 ..< copies).flatMap { copy in
                turns.map { Turn(speaker: $0.speaker, start: $0.start + Double(copy) * clip, end: $0.end + Double(copy) * clip, text: $0.text) }
            }
            check("long-\(Int(seconds))", try await run("long-\(Int(seconds))", long, dir: dir), expected, maxErrors: 0.1)
        }
    }

    @Test func f_stops() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let (audio, _) = try conversation("stop", Self.english, voices: ["Samantha", "Daniel"])
        let url = try ModelSmoke.artifact(Self.row, "stop.wav", data: AudioWriter.wavData(audio))
        let model = MossTranscribeRunModel()
        let probe = MossTranscribeStage(modelID: entry.id) { samples, progress in
            try await MossTranscribeEngine.transcribe(samples, modelDirectory: dir, progress: progress)
        }
        let task = model.start(audioURL: url, stage: LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true))
        for _ in 0 ..< 600 where model.progress < 0.2 && model.isRunning { try await Task.sleep(for: .milliseconds(20)) }
        let started = ContinuousClock.now
        model.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop.ends-quickly", ContinuousClock.now - started < .seconds(3) && model.transcript == nil
                         && model.errorText == nil && !model.isRunning, "\(ContinuousClock.now - started), \(model.errorText ?? "no error")")
    }

    @Test func g_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let (audio, _) = try conversation("screen", Self.english, voices: ["Samantha", "Daniel"])
        let model = try await finished("screen", audio, dir: dir)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let view = NSHostingView(rootView: MossTranscribeRunView(entry: entry, stage: MossTranscribeStage(modelID: entry.id), model: model)
            .background(Color(nsColor: .windowBackgroundColor)))
        view.frame = NSRect(x: 0, y: 0, width: 680, height: 720)
        view.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(300))
        let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try ModelSmoke.artifact(Self.row, "screen.png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                judge: "Is the conversation easy to read?")
    }

    /// Read Audio, `Transcribe`, Save Text, through the executor.
    @Test func h_theTranscribeRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("moss-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        for (name, texts, voices) in [("row-german", Self.german, ["Anna", "Reed (German (Germany))"]),
                                      ("row-english", Self.english, ["Samantha", "Daniel"])] {
            let (audio, turns) = try conversation(name, texts, voices: voices)
            let flow = workspace.directory(for: name)
            try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
            try AudioWriter.wavData(audio).write(to: flow.appendingPathComponent("a.wav"))
            let real = RealExecutor(workspace: workspace, flowID: name, blobDirectory: base.appendingPathComponent("blobs-\(name)"),
                                    makeModelStage: { model, config in
                _ = try MossTranscribeSDK().makeStage(for: model, config: config)
                return MossTranscribeStage(modelID: model.id, writesLines: config.flowTask == "Transcribe") {
                    try await MossTranscribeEngine.transcribe($0, modelDirectory: dir, progress: $1)
                }
            }, installedModelIDs: [entry.id], catalog: [entry])
            let doc = try CatParser.parse("mlxflow 0.8\n1. Read Audio   a.wav\n2. Transcribe   MOSS Transcribe\n3. Save Text   a.txt\n")
            let events = try await FlowInterpreter.run(doc, executor: real)
            let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
            ModelSmoke.check(Self.row, "\(name).runs", failures.isEmpty, "\(failures)")
            let text = try String(contentsOf: flow.appendingPathComponent("a.txt"), encoding: .utf8)
            try ModelSmoke.artifact(Self.row, "\(name).txt", text: text)
            let lines = text.split(separator: "\n").map(String.init)
            let parts = lines.compactMap { $0.wholeMatch(of: #/\[\d\d:\d\d\] Speaker (\d+): (.+)/#) }
            ModelSmoke.check(Self.row, "\(name).format", !lines.isEmpty && parts.count == lines.count, "\(lines.count) lines")
            ModelSmoke.check(Self.row, "\(name).speakers", Set(parts.map { String($0.output.1) }).count == 2, "")
            let wrong = ModelSmoke.wordErrorRate(reference: turns.map(\.text).joined(separator: " "),
                                                 hypothesis: parts.map { String($0.output.2) }.joined(separator: " "))
            ModelSmoke.check(Self.row, "\(name).words", wrong <= 0.1, String(format: "%.1f %% wrong", wrong * 100))
        }
    }
}
