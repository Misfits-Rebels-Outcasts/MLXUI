import Foundation
import Testing
@testable import MLXUIKit

/// OmniVoice on the real files, through the Run screen's own model and leasing stage.
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(OmniVoiceCheckpoint.repository)))
@MainActor
struct OmniVoiceSmokeTests {
    private static let row = "OmniVoice"
    private static let hfID = OmniVoiceCheckpoint.repository
    private static let english = "The museum opens at nine, and the last tour starts at half past four."
    private static let german = "Der nächste Zug nach München fährt in zehn Minuten von Gleis sieben ab."
    private static let french = "Le marché ouvre à huit heures, même quand il pleut toute la journée."
    private static let clipText = "Good morning, and welcome to the library. The reading room is on the second floor, "
        + "next to the old staircase. Please keep your voice down, and leave your bags at the front desk."

    private static let sentences = [
        "The old lighthouse was repaired last summer.", "Volunteers painted the tower white and red.",
        "They replaced the broken lamp and cleaned every window.", "From the top you can see three islands and the harbour.",
    ]

    private func run(_ name: String, dir: URL, judge: String, _ configure: (OmniVoiceRunModel) -> Void) async throws -> AudioBuffer {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let model = OmniVoiceRunModel()
        model.seedText = "7"
        configure(model)
        // The longest the main actor went without a turn: the window must stay responsive while the model runs.
        var longestGap = 0.0
        let ticker = Task { @MainActor in
            var last = ContinuousClock.now
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(20))
                let now = ContinuousClock.now
                longestGap = max(longestGap, Double((now - last).components.attoseconds) / 1e18 + Double((now - last).components.seconds))
                last = now
            }
        }
        defer { ticker.cancel() }
        let audio = try await ModelSmoke.measure(name) {
            await model.start(autoplay: false) { request in
                let probe = OmniVoiceStage(modelID: entry.id, template: request) { request, progress in
                    try await OmniVoiceEngine.synthesize(request, modelDirectory: dir, progress: progress)
                }
                return LeasingStage(model: entry, config: StageConfig(), probe: probe, perRun: true)
            }?.value
            return try #require(model.buffer, "\(model.errorText ?? "no audio")")
        }
        let seconds = Double(audio.samples.count) / 24_000
        let level = ModelSmoke.levels(audio.samples)
        ModelSmoke.check(Self.row, "\(name).audio", audio.sampleRate == 24_000 && audio.samples.allSatisfy(\.isFinite)
                         && level.rms > 0.01 && level.peak <= 1, "\(seconds) s, RMS \(level.rms), peak \(level.peak)")
        ModelSmoke.check(Self.row, "\(name).length", (0.03 ... 0.2).contains(seconds / Double(model.text.count)), "\(seconds) s")
        ModelSmoke.check(Self.row, "\(name).window-stays-responsive", longestGap < 0.5, String(format: "%.3f s", longestGap))
        try ModelSmoke.artifact(Self.row, "\(name).wav", data: AudioWriter.wavData(audio), judge: judge)
        try ModelSmoke.artifact(Self.row, "\(name).txt", text: model.text)
        return audio
    }

    @Test func a_installs() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        for component in OmniVoiceCheckpoint.components {
            let path = dir.appendingPathComponent(component.path).path
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? -1
            ModelSmoke.check(Self.row, "install.\(component.path)", bytes == component.bytes, "\(bytes) bytes")
        }
        let size = Double(ModelStore.directorySize(at: dir)) / 1e9
        ModelSmoke.check(Self.row, "install.size", abs(size - entry.downloadSizeGB) / entry.downloadSizeGB <= 0.05,
                         String(format: "on disk %.3f GB, card %.2f GB", size, entry.downloadSizeGB))
    }

    @Test func b_speaksThreeLanguages() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, text, language) in [("english", Self.english, "en"), ("german", Self.german, "de"), ("french", Self.french, "fr")] {
            _ = try await run(name, dir: dir, judge: "Is every word clear, in a natural \(name) voice?") {
                $0.text = text
                $0.language = language
            }
        }
        _ = try await run("english-high-quality", dir: dir, judge: "Is it at least as clear as english.wav?") {
            $0.text = Self.english
            $0.quality = .high
        }
    }

    @Test func c_describesAVoice() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        _ = try await run("design-female", dir: dir, judge: "An older woman with a low voice and a British accent?") {
            $0.mode = .design; $0.design = "female, elderly, low pitch, british accent"; $0.text = Self.english; $0.language = "en"
        }
        _ = try await run("design-male", dir: dir, judge: "A young man with a high voice?") {
            $0.mode = .design; $0.design = "male, young adult, high pitch"; $0.text = Self.english; $0.language = "en"
        }
    }

    @Test func d_clonesAVoice() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let clip = try AudioResampler.resample(AudioFileReader.read(ModelSmoke.say(Self.clipText, name: "omnivoice-clip")), to: 44_100)
        try ModelSmoke.artifact(Self.row, "clone-clip.wav", data: AudioWriter.wavData(clip))
        for (name, text, language) in [("clone-english", Self.english, "en"), ("clone-german", Self.german, "de")] {
            _ = try await run(name, dir: dir, judge: "Does it sound like the speaker in clone-clip.wav?") {
                $0.mode = .clone; $0.setClip(clip, name: "clip.wav"); $0.transcript = Self.clipText
                $0.text = text; $0.language = language
            }
        }
    }

    /// The largest run the screen allows: 2,000 characters, a 30-second clip and High quality.
    @Test func e_theLongestRun() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        var text = ""
        for index in 0... {
            let next = [Self.english, Self.clipText][index % 2]
            guard text.count + next.count + 1 <= OmniVoiceRequest.maxCharacters else { break }
            text += (text.isEmpty ? "" : " ") + next
        }
        _ = try await run("long-default", dir: dir, judge: "One voice throughout, and clean joins between the parts?") {
            $0.text = text; $0.language = "en"
        }
        // The longest clip `say` can fill with whole sentences.
        var words = Self.clipText
        var clip = try AudioFileReader.read(ModelSmoke.say(words, name: "omnivoice-long-0"))
        var usual = (words, clip)
        for count in 1 ... 12 {
            let longer = words + " " + Self.sentences[(count - 1) % Self.sentences.count]
            let next = try AudioFileReader.read(ModelSmoke.say(longer, name: "omnivoice-long-\(count)"))
            guard Double(next.samples.count) / Double(next.sampleRate) <= 30 else { break }
            (words, clip) = (longer, next)
            if next.samples.count <= 20 * next.sampleRate { usual = (words, clip) }
        }
        let seconds = Double(clip.samples.count) / Double(clip.sampleRate)
        ModelSmoke.info(Self.row, "long-clone.clip", "\(seconds) s")
        _ = try await run("long-clone-high", dir: dir, judge: "The clip's voice throughout?") {
            $0.mode = .clone; $0.setClip(clip, name: "clip.wav"); $0.transcript = words
            $0.text = text; $0.language = "en"; $0.quality = .high
        }
        // A clip just under 20 seconds keeps the long parts, so this is the longest clip and part together.
        _ = try await run("one-long-pass", dir: dir, judge: "The clip's voice throughout?") {
            $0.mode = .clone; $0.setClip(usual.1, name: "clip.wav"); $0.transcript = usual.0
            $0.text = Self.clipText + " " + Self.english + " " + Self.clipText; $0.language = "en"
        }
    }

    @Test func f_stopWorksWhileItSpeaks() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let model = OmniVoiceRunModel()
        model.text = Array(repeating: Self.english, count: 20).joined(separator: " ")
        model.quality = .high
        let task = model.start(autoplay: false) { request in
            OmniVoiceStage(modelID: "m", template: request) { request, progress in
                try await OmniVoiceEngine.synthesize(request, modelDirectory: dir, progress: progress)
            }
        }
        while model.isRunning, model.progress < 0.12 { try await Task.sleep(for: .milliseconds(20)) }
        let pressed = ContinuousClock.now
        model.stop()
        await task?.value
        let wait = pressed.duration(to: .now)
        ModelSmoke.check(Self.row, "stop", model.buffer == nil && model.errorText == nil && wait < .seconds(3), "\(wait)")
    }

    /// Three `Speak` rows as a person writes them, through the app's executor with its cache and seeds. No language is set.
    @Test func g_theSpeakRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("omnivoice-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows"))
        func speak(_ flowID: String, _ text: String, _ settings: String) async throws -> [Float] {
            let flow = workspace.directory(for: flowID)
            try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
            try text.write(to: flow.appendingPathComponent("a.txt"), atomically: true, encoding: .utf8)
            let real = RealExecutor(workspace: workspace, flowID: flowID, blobDirectory: base.appendingPathComponent("blobs-\(flowID)"), makeModelStage: { model, config in
                let voice = config.voice.map { OmniVoiceRequest.Voice.design($0) } ?? .standard
                _ = try OmniVoiceSDK().makeStage(for: model, config: config)
                return OmniVoiceStage(modelID: model.id, template: OmniVoiceRequest(text: "", voice: voice, seed: config.seed ?? 0)) {
                    try await OmniVoiceEngine.synthesize($0, modelDirectory: dir, progress: $1)
                }
            }, installedModelIDs: [entry.id], catalog: [entry])
            let doc = try CatParser.parse("mlxflow 0.8\n1. Read Text   a.txt\n2. Speak   OmniVoice\(settings)\n3. Save Audio   a.wav\n")
            let events = try await FlowInterpreter.run(doc, executor: real)
            let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
            ModelSmoke.check(Self.row, "row.\(flowID).runs", failures.isEmpty, "\(failures)")
            let audio = try AudioFileReader.read(flow.appendingPathComponent("a.wav"))
            let level = ModelSmoke.levels(audio.samples), seconds = Double(audio.samples.count) / Double(audio.sampleRate)
            ModelSmoke.check(Self.row, "row.\(flowID).audio", audio.sampleRate == 24_000 && level.rms > 0.01 && level.peak <= 1
                             && (0.03 ... 0.2).contains(seconds / Double(text.count)), "\(seconds) s, RMS \(level.rms)")
            try ModelSmoke.artifact(Self.row, "row-\(flowID).wav", data: AudioWriter.wavData(audio), judge: "\(settings): is every word clear? \(text)")
            return audio.samples
        }
        let woman = "; voice=\"female, low pitch\"; seed=7"
        let first = try await speak("german-woman", Self.german, woman)
        let again = try await speak("german-woman-again", Self.german, woman)
        ModelSmoke.check(Self.row, "row.same-seed-same-speech", first == again, "\(first.count) and \(again.count) samples")
        let man = try await speak("french-man", Self.french, "; \"male, low pitch\"; seed=7")
        let plain = try await speak("english-plain", Self.english, "")
        ModelSmoke.check(Self.row, "row.four-files", !man.isEmpty && !plain.isEmpty, "")
    }
}
