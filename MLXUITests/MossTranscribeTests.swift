import Foundation
import Testing
@testable import MLXUIKit

/// MOSS Transcribe without its weights: reading the model's format, the copies, the limits, and who claims it.
@MainActor
struct MossTranscribeTests {
    private func read(_ text: String, duration: Double = 20, reachedLimit: Bool = false) -> SpokenTranscript {
        SpokenTranscript(modelText: text, duration: duration, reachedLimit: reachedLimit)
    }

    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == MossTranscribeCheckpoint.repository })
    }

    // MARK: Reading the model's text

    @Test func readsTheOfficialFormat() {
        let transcript = read("[0.48][S01]Welcome to today's meeting[1.66][12.26][S02] Thanks. [13,81]")
        #expect(transcript.lines == [
            .init(speaker: 1, start: 0.48, end: 1.66, text: "Welcome to today's meeting"),
            .init(speaker: 2, start: 12.26, end: 13.81, text: "Thanks."),
        ])
        #expect(transcript.speakers == [1, 2])
        #expect(transcript.segments == [SpeakerSegment(speaker: 0, start: 0.48, end: 1.66), SpeakerSegment(speaker: 1, start: 12.26, end: 13.81)])
        #expect(transcript.notice == nil)
    }

    @Test func dropsNothingTheModelWrote() {
        // No closing time, no speaker, a sound in brackets, and a number that is part of what was said.
        let transcript = read("Hello [1.00][S01]one [laughter] in [S02]two[3.00][4.00]nobody[5.00][6.00][S03]cut off", duration: 9)
        #expect(transcript.lines.map(\.text) == ["Hello", "one [laughter] in", "two", "nobody", "cut off"])
        #expect(transcript.lines.map(\.speaker) == [nil, 1, 2, nil, 3])
        #expect(transcript.lines.last?.end == 9)
        #expect(read("").lines.isEmpty)
        #expect(read("[1.0][S01][2.0]").lines.isEmpty)
    }

    @Test func timesStayInsideTheRecording() {
        let transcript = read("[5.00][S01]a[99.00][8.00][S01]b[7.00]", duration: 10)
        #expect(transcript.lines.map(\.end) == [10, 8])
        #expect(transcript.segments.count == 1, "a line with no length has no bar")
    }

    @Test func saysWhenTheEndMayBeMissing() {
        #expect(read("[0.0][S01]a[5.0]", duration: 100).notice?.contains("0:05") == true)
        #expect(read("[0.0][S01]a[95.0]", duration: 100).notice == nil)
        #expect(read("[0.0][S01]a[95.0]", duration: 100, reachedLimit: true).notice?.contains("limit") == true)
    }

    @Test func copiesAsTextAndCSV() {
        let transcript = read("[0.50][S01]She said \"yes\", twice.[2.00][3725.00][S02]Bye.[3726.00]", duration: 4_000)
        #expect(transcript.plainText == "[0:00] Speaker 1: She said \"yes\", twice.\n[1:02:05] Speaker 2: Bye.")
        #expect(transcript.csv == "speaker,start,end,text\n1,0.500,2.000,\"She said \"\"yes\"\", twice.\"\n2,3725.000,3726.000,\"Bye.\"\n")
    }

    // MARK: Limits, stage and Run screen

    @Test func refusesWhatItCannotRead() throws {
        let limit = Int(MossTranscribeEngine.maxSeconds) * MossTranscribeEngine.sampleRate
        #expect(try MossTranscribeEngine.check(sampleCount: limit) == MossTranscribeEngine.maxSeconds)
        #expect(throws: MossTranscribeError.self) { try MossTranscribeEngine.check(sampleCount: limit + 1) }
        #expect(throws: MossTranscribeError.noAudio) { try MossTranscribeEngine.check(sampleCount: 0) }
    }

    private func finished(_ transcribe: @escaping MossTranscribeStage.Transcribe) async throws -> MossTranscribeRunModel {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("moss-\(UUID().uuidString).wav")
        try AudioWriter.wavData(AudioBuffer(samples: [Float](repeating: 0.1, count: 48_000), sampleRate: 48_000)).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let model = MossTranscribeRunModel()
        await model.start(audioURL: url, stage: MossTranscribeStage(modelID: "x", transcribe: transcribe))?.value
        return model
    }

    @Test func theRunScreenShowsTheTranscriptOrAPlainError() async throws {
        let good = try await finished { samples, _ in
            #expect(abs(samples.count - 16_000) < 200, "resampled to 16 kHz")
            return SpokenTranscript(modelText: "[0.0][S01]Hello.[1.0]", duration: 1, reachedLimit: false)
        }
        #expect(good.transcript?.lines.first?.text == "Hello.")
        #expect(!good.isRunning)
        let bad = try await finished { _, _ in throw MossTranscribeError.noText }
        #expect(bad.errorText == MossTranscribeError.noText.errorDescription)
        let stopped = try await finished { _, _ in throw CancellationError() }
        #expect(stopped.errorText == nil && stopped.transcript == nil)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == MossTranscribeCheckpoint.family)
        #expect(entry.displayName == MossTranscribeCheckpoint.display)
        #expect(entry.runnerKind == .transcript)
        #expect(InstalledModelIndex.kind(modelType: "asr", family: entry.family) == .transcript)
        #expect(entry.license == "apache-2.0")
        let bytes = MossTranscribeCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.01)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == MossTranscribeCheckpoint.components.map(\.path))
        #expect(entry.description?.contains("\(Int(MossTranscribeEngine.maxSeconds / 60)) minutes") == true)
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "moss-transcribe")
        for other in try catalog() where other.hfModelId != MossTranscribeCheckpoint.repository {
            #expect(MossTranscribeSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    /// 7.778 GB is the measured peak on a 30-minute recording (`MossTranscribeSmokeTests`, 2026-12-23).
    @Test func theBookingCoversTheMeasuredPeak() throws {
        let files = try #require(MossTranscribeCheckpoint.components.first { $0.path == "model.safetensors" }).bytes
        let booked = Double(files) * ModelWeightCharge.loadFactor + Double(ModelLoadProfile.entry(for: .transcript).workingSetBytes)
        #expect(booked >= 7_778_000_000)
        #expect(try entry().ramGB == 7.8)
    }

    // MARK: The Transcribe row

    @Test func aRowWritesOneLinePerTurn() async throws {
        let text = "[0.50][S01]She said yes.[2.00][12.00][S02]Bye.[13.00][3725.00][S01]Back.[3726.00][3727.00]Who?[3728.00]"
        let transcript = read(text, duration: 3_730)
        #expect(transcript.rowText == """
        [00:00] Speaker 1: She said yes.
        [00:12] Speaker 2: Bye.
        [1:02:05] Speaker 1: Back.
        [1:02:07] Unknown speaker: Who?
        """)
        let cut = read("[0.0][S01]a[5.0]", duration: 100)
        #expect(cut.rowText == "[00:00] Speaker 1: a\n[Note: \(try #require(cut.notice))]")
        let audio = Media.audio(AudioBuffer(samples: [Float](repeating: 0.1, count: 16_000), sampleRate: 16_000))
        for (lines, expected) in [(true, "[00:00] Speaker 1: Hello."), (false, "\"text\":\"Hello.\"")] {
            let stage = MossTranscribeStage(modelID: "x", writesLines: lines) { _, _ in
                SpokenTranscript(modelText: "[0.0][S01]Hello.[1.0]", duration: 1, reachedLimit: false)
            }
            guard case let .text(output) = try await stage.run(audio, progress: { _ in }) else { Issue.record("no text"); return }
            #expect(lines ? output == expected : output.contains(expected))
        }
    }

    @Test func onlyTheTranscribeRowOffersItAndNeverFirst() throws {
        let catalog = try catalog(), all = Set(catalog.map(\.id))
        for task in TaskCatalog.allTasks().map(\.name) {
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: all)
            #expect(derived.contains { $0.modelEntry?.hfModelId == MossTranscribeCheckpoint.repository } == (task == "Transcribe"), "\(task)")
        }
        #expect(TaskModels.models(forTask: "Transcribe").dropLast().last == MossTranscribeCheckpoint.display)
        #expect(TaskModels.defaultModel(forTask: "Transcribe", catalog: catalog, claimableModelIDs: all) == "Whisper Tiny")
        guard case .runnable(let slot, .same, nil) = CatalogBridge.resolve(MossTranscribeCheckpoint.display, catalog: catalog) else {
            Issue.record("the row's name doesn't resolve"); return
        }
        #expect(slot.modelEntry?.hfModelId == MossTranscribeCheckpoint.repository)
    }

    @Test func chatDoesNotUseIt() throws {
        let catalog = try catalog(), spec = try #require(ModelToolSpec.spec(named: "transcribe_audio"))
        let task = try #require(spec.task)
        let offered = CapabilityResolver.orderedCandidates(task: task, kinds: spec.kinds, catalog: catalog,
                                                           claimableModelIDs: Set(catalog.map(\.id)))
        #expect(!offered.isEmpty)
        #expect(!offered.contains { $0.hfModelId == MossTranscribeCheckpoint.repository })
    }
}
