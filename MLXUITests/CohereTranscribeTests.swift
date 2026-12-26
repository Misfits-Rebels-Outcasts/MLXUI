import Foundation
import MLXAudioSTT
import Testing
@testable import MLXUIKit

/// Cohere Transcribe 2 Nano without its weights: the cuts, the joined text, the copies, and who offers it.
@MainActor
struct CohereTranscribeTests {
    private let rate = CohereTranscribeEngine.sampleRate

    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == CohereTranscribeCheckpoint.repository })
    }

    // MARK: Cutting and joining

    @Test func cutsLongRecordingsAtTheQuietestPoint() {
        #expect(CohereTranscribeEngine.parts([]).isEmpty)
        let short = [Float](repeating: 0.1, count: 35 * rate)
        #expect(CohereTranscribeEngine.parts(short) == [0 ..< short.count])
        var long = [Float](repeating: 0.1, count: 80 * rate)
        for index in 32 * rate ..< 32 * rate + rate / 10 { long[index] = 0 }
        let parts = CohereTranscribeEngine.parts(long)
        #expect(parts.first == 0 ..< 32 * rate)
        #expect(parts.last?.upperBound == long.count)
        #expect(zip(parts, parts.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
        #expect(parts.allSatisfy { !$0.isEmpty && $0.count <= 35 * rate })
    }

    @Test func joinsPartsTheWayTheLanguageIsWritten() {
        func text(_ parts: String...) -> String { TimedTranscript(parts: parts.map { .init(text: $0, words: []) }).text }
        #expect(text("Guten Morgen.", "", "Wie geht es?") == "Guten Morgen. Wie geht es?")
        #expect(text("今天很好。", "我们走吧") == "今天很好。我们走吧")
        #expect(text("안녕하세요", "감사합니다") == "안녕하세요 감사합니다")
    }

    @Test func keepsTheTextOfAPartItCouldNotTime() {
        let word = TimedTranscript.Word(text: "Hello.", start: 0.5, end: 1)
        let transcript = TimedTranscript(parts: [.init(text: "Hello.", words: [word]), .init(text: "Lost times.", words: nil)])
        #expect(transcript.text == "Hello. Lost times.")
        #expect(transcript.words == [word])
        #expect(transcript.missesTimes)
        #expect(!TimedTranscript(parts: [.init(text: "Hello.", words: [word]), .init(text: "", words: nil)]).missesTimes)
    }

    @Test func putsLoneMarksBackOnTheirWord() {
        func words(_ texts: String...) -> [TimedTranscript.Word] { texts.map { .init(text: $0, start: 0, end: 1) } }
        #expect(TimedTranscript.withMarks(words("Bonjour", "jeudi", "Je", "sais."), from: "« Bonjour » jeudi ? Je sais.").map(\.text)
                == ["« Bonjour »", "jeudi ?", "Je", "sais."])
        #expect(TimedTranscript.withMarks(words("今", "天"), from: "今天。").map(\.text) == ["今", "天。"])
        #expect(TimedTranscript.withMarks(words("a", "x"), from: "a b").map(\.text) == ["a", "x"], "a word that isn't in the text changes nothing")
        #expect(TimedTranscript.withMarks([], from: "a").isEmpty)
    }

    @Test func copiesWordTimesAndSubtitles() {
        let words = [TimedTranscript.Word(text: "Yes,", start: 0.5, end: 0.9), .init(text: "\"ja\".", start: 1, end: 1.4),
                     .init(text: "Bye.", start: 3_725, end: 3_725.5)]
        let transcript = TimedTranscript(parts: [.init(text: "Yes, \"ja\". Bye.", words: words)])
        #expect(transcript.csv == "text,start,end\n\"Yes,\",0.500,0.900\n\"\"\"ja\"\".\",1.000,1.400\n\"Bye.\",3725.000,3725.500\n")
        #expect(transcript.srt == """
        1
        00:00:00,500 --> 00:00:01,400
        Yes, "ja".

        2
        01:02:05,000 --> 01:02:05,500
        Bye.

        """)
        #expect(TimedTranscript.clock(3_725.58) == "1:02:05.5")
        #expect(TimedTranscript.clock(9.99) == "0:09.9")
    }

    // MARK: Stage and Run screen

    @Test func aRowGetsPlainTextAndTheRunScreenGetsTimes() async throws {
        let audio = Media.audio(AudioBuffer(samples: [Float](repeating: 0.1, count: 48_000), sampleRate: 48_000))
        let transcript = TimedTranscript(parts: [.init(text: "Hello.", words: [.init(text: "Hello.", start: 0, end: 1)])])
        for timed in [false, true] {
            let stage = CohereTranscribeStage(modelID: "x", timesWords: timed) { samples, _ in
                #expect(abs(samples.count - 16_000) < 200, "resampled to 16 kHz")
                return transcript
            }
            guard case let .text(output) = try await stage.run(audio, progress: { _ in }) else { Issue.record("no text"); return }
            if timed {
                #expect(try JSONDecoder().decode(TimedTranscript.self, from: Data(output.utf8)) == transcript)
            } else {
                #expect(output == "Hello.")
            }
        }
    }

    @Test func theRunScreenShowsTheTranscriptOrAPlainError() async throws {
        func finished(_ transcribe: @escaping CohereTranscribeStage.Transcribe) async throws -> CohereTranscribeRunModel {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-\(UUID().uuidString).wav")
            try AudioWriter.wavData(AudioBuffer(samples: [Float](repeating: 0.1, count: 16_000), sampleRate: 16_000)).write(to: url)
            defer { try? FileManager.default.removeItem(at: url) }
            let model = CohereTranscribeRunModel()
            await model.start(audioURL: url, stage: CohereTranscribeStage(modelID: "x", timesWords: true, transcribe: transcribe))?.value
            return model
        }
        let good = try await finished { _, _ in TimedTranscript(parts: [.init(text: "Hello.", words: [])]) }
        #expect(good.transcript?.text == "Hello." && good.errorText == nil && !good.isRunning)
        let bad = try await finished { _, _ in throw CohereTranscribeError.noText }
        #expect(bad.errorText == CohereTranscribeError.noText.errorDescription)
        let stopped = try await finished { _, _ in throw CancellationError() }
        #expect(stopped.errorText == nil && stopped.transcript == nil)
    }

    @Test func offersTheLanguagesTheModelKnows() {
        #expect(Set(CohereTranscribeCheckpoint.languages) == Set(CohereTranscribe2Model.languages))
        #expect(CohereTranscribeCheckpoint.languages.count == 14)
        #expect(CohereTranscribeRunView.name(of: "de") == "German")
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == CohereTranscribeCheckpoint.family)
        #expect(entry.displayName == CohereTranscribeCheckpoint.display)
        #expect(entry.runnerKind == .asr)
        #expect(entry.license == "apache-2.0")
        #expect(entry.contextWindow == nil && entry.speedTokensPerSec == nil && entry.benchmarks == nil)
        #expect(entry.variants?.map(\.quantization) == ["8-bit"])
        let bytes = CohereTranscribeCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.01)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == CohereTranscribeCheckpoint.components.map(\.path))
        let named = CohereTranscribeCheckpoint.languages.map(CohereTranscribeRunView.name)
        #expect(entry.languages == named)
        #expect(named.allSatisfy { entry.description?.contains($0) == true })
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "cohere-transcribe")
        for other in try catalog() where other.hfModelId != CohereTranscribeCheckpoint.repository {
            #expect(CohereTranscribeSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    @Test func onlyTheTranscribeRowOffersItAndNeverFirst() throws {
        let catalog = try catalog(), all = Set(catalog.map(\.id))
        for task in TaskCatalog.allTasks().map(\.name) {
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: all)
            #expect(derived.contains { $0.modelEntry?.hfModelId == CohereTranscribeCheckpoint.repository } == (task == "Transcribe"), "\(task)")
        }
        #expect(TaskModels.models(forTask: "Transcribe").last == CohereTranscribeCheckpoint.display)
        #expect(TaskModels.defaultModel(forTask: "Transcribe", catalog: catalog, claimableModelIDs: all) == "Whisper Tiny")
        guard case .runnable(let slot, .same, nil) = CatalogBridge.resolve(CohereTranscribeCheckpoint.display, catalog: catalog) else {
            Issue.record("the row's name doesn't resolve"); return
        }
        #expect(slot.modelEntry?.hfModelId == CohereTranscribeCheckpoint.repository)
    }

    @Test func theSettingsFileMatchesTheCatalog() throws {
        let manifest = try #require(CuratedManifest.load(manifestFile: "cohere-transcribe-2-nano.json")), entry = try entry()
        #expect(manifest.id == CohereTranscribeCheckpoint.repository && manifest.display == CohereTranscribeCheckpoint.display)
        #expect(manifest.tasks == ["Transcribe"] && manifest.settings.isEmpty)
        #expect(manifest.resources?.diskGB == entry.downloadSizeGB)
        #expect(manifest.resources?.ramGB == entry.ramGB)
    }

    /// Home chat may use it once installed, after the models it already had.
    @Test func homeChatListsItLast() throws {
        let catalog = try catalog(), spec = try #require(ModelToolSpec.spec(named: "transcribe_audio")), task = try #require(spec.task)
        func offered(_ entries: [ModelEntry]) -> [String] {
            CapabilityResolver.orderedCandidates(task: task, kinds: spec.kinds, catalog: entries,
                                                 claimableModelIDs: Set(entries.map(\.id))).map(\.hfModelId)
        }
        let before = offered(catalog.filter { $0.hfModelId != CohereTranscribeCheckpoint.repository })
        #expect(!before.isEmpty)
        #expect(offered(catalog) == before + [CohereTranscribeCheckpoint.repository])
    }
}
