import Foundation
import MLXAudioTTS
import Testing
@testable import MLXUIKit

/// The card, the pinned download, and the places OmniVoice must not appear.
struct OmniVoiceCatalogTests {
    private func catalog() throws -> [ModelEntry] {
        let url = try #require(RuntimeResources.url(forResource: "browser", withExtension: "json"))
        return try JSONDecoder().decode(BrowserData.self, from: Data(contentsOf: url)).domains.flatMap(\.allModels)
    }

    private func entry() throws -> ModelEntry {
        try #require(catalog().first { $0.family == OmniVoiceCheckpoint.family })
    }

    @Test func theCardMatchesTheCheckpoint() throws {
        let e = try entry()
        #expect(e.hfModelId == "mlx-community/OmniVoice-bf16", "never a third-party conversion that relabels the licence")
        #expect(e.id == "mlx-community--OmniVoice-bf16")
        #expect(e.modelType == .tts)
        #expect(DataNormalizer.normalizeLicense(e.license) == "CC BY-NC 4.0")
        #expect(e.licenseUrl == "https://huggingface.co/k2-fsa/OmniVoice")
        #expect(e.speedTokensPerSec == nil)
        #expect(e.variants?.first?.ramGB == e.ramGB)
        let bytes = OmniVoiceCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(abs(Double(bytes) / 1e9 - e.downloadSizeGB) < 0.01)
        #expect(e.description?.contains("\(OmniVoiceLanguages.all.count) languages") == true)
    }

    @Test func theNoticeIsOnThePageInCompareAndOnlyThere() throws {
        let e = try entry()
        let notice = "Non-commercial: OmniVoice's weights are licensed CC BY-NC 4.0. "
            + "Don't use its output in a commercial product or service."
        #expect(e.licenseNotice == notice)
        #expect(e.description?.contains(notice) == true)
        let other = try #require(catalog().first { $0.family == "Kokoro" })
        #expect(other.licenseNotice == nil)
        let row = ComparisonTableView.rows(for: [other, e]).last
        #expect(row?.0 == "License limits")
        #expect(row?.1(e) == notice)
        #expect(ComparisonTableView.rows(for: [other]).last?.0 == "Source")
    }

    @Test func theBookingCoversTheMeasuredPeak() throws {
        let row = ModelLoadProfile.entry(for: .voiceclone)
        let weights = OmniVoiceCheckpoint.components.filter { $0.path.hasSuffix(".safetensors") }.reduce(Int64(0)) { $0 + $1.bytes }
        let booked = Double(weights) * row.factor + Double(row.workingSetBytes)
        #expect(row.measured)
        #expect(booked >= 5_549_000_000)
        #expect(try entry().ramGB == 5.6)
    }

    @Test func theDownloadIsPinned() throws {
        let pins = try #require(ModelFileSelector.pinnedComponents(for: OmniVoiceCheckpoint.repository))
        #expect(pins.map(\.path).sorted() == ["audio_tokenizer/config.json", "audio_tokenizer/model.safetensors", "config.json",
                                              "model.safetensors", "tokenizer.json", "tokenizer_config.json"])
        #expect(pins.allSatisfy { $0.revision == OmniVoiceCheckpoint.revision && $0.sha256.count == 64 })
    }

    @MainActor @Test func onlyItsOwnModuleClaimsIt() throws {
        let e = try entry()
        #expect(e.runnerKind == .voiceclone)
        #expect(OmniVoiceSDK().claim(e) == .exact)
        #expect(MLXAudioTTSSDK().claim(e) == .no)
        let registry = ModelRegistry()
        installedModules.forEach { $0.register(into: registry) }
        #expect(registry.bestModule(for: e)?.sdk.id == "omnivoice")
        #expect(try catalog().filter { OmniVoiceSDK().claim($0) == .exact }.count == 1)
    }

    /// Its output may not be used commercially, so no workflow row, tool or server route may reach it.
    @Test func workflowsToolsAndTheServerDoNotOfferIt() throws {
        let entries = try catalog()
        let claimable = Set(entries.map(\.id))
        for task in TaskCatalog.allTasks() {
            let pool = TaskModels.derivedModels(for: task.name, catalog: entries, claimableModelIDs: claimable)
            #expect(!pool.contains { $0.modelEntry?.family == OmniVoiceCheckpoint.family }, "\(task.name)")
        }
        #expect(!CatalogBridge.entries.contains { String(describing: $0).contains("OmniVoice") })
        #expect(InstalledModelIndex.kind(modelType: "tts", family: "OmniVoice") == .voiceclone)
    }
}

/// The input rules, which run before anything is loaded.
struct OmniVoiceRequestTests {
    private func tone(seconds: Double, rate: Int = 24_000) -> AudioBuffer {
        AudioBuffer(samples: (0 ..< Int(seconds * Double(rate))).map { 0.2 * sin(Float($0) * 0.05) }, sampleRate: rate)
    }

    @Test func textLimits() throws {
        #expect(throws: OmniVoiceError.emptyText) { try OmniVoiceRequest(text: " \n").validated() }
        #expect(throws: OmniVoiceError.textTooLong(2_001)) {
            try OmniVoiceRequest(text: String(repeating: "a", count: 2_001)).validated()
        }
        #expect(try OmniVoiceRequest(text: " " + String(repeating: "a", count: 2_000) + "\n").validated().text.count == 2_000)
        #expect(throws: OmniVoiceError.unknownLanguage("xx")) { try OmniVoiceRequest(text: "a", language: "xx").validated() }
    }

    @Test func clipLimits() throws {
        func check(_ clip: AudioBuffer, _ transcript: String = " Hello. ") throws -> OmniVoiceRequest {
            try OmniVoiceRequest(text: "a", voice: .clone(clip: clip, transcript: transcript)).validated()
        }
        #expect(throws: OmniVoiceError.missingTranscript) { try check(tone(seconds: 5), "  ") }
        #expect(throws: OmniVoiceError.clipLength) { try check(tone(seconds: 2.9)) }
        #expect(throws: OmniVoiceError.clipLength) { try check(tone(seconds: 30.1)) }
        #expect(throws: OmniVoiceError.silentClip) {
            try check(AudioBuffer(samples: Array(repeating: 0, count: 96_000), sampleRate: 24_000))
        }
        guard case let .clone(_, transcript) = try check(tone(seconds: 3)).voice else { Issue.record("no clone"); return }
        #expect(transcript == "Hello.")
        #expect(throws: Never.self) { try check(tone(seconds: 30, rate: 44_100)) }
    }

    @Test func descriptions() throws {
        #expect(try OmniVoiceDesign.normalized(" Female,low pitch , ,female") == "female, low pitch")
        #expect(throws: OmniVoiceError.unknownTrait("calm")) { try OmniVoiceDesign.normalized("female, calm") }
        #expect(throws: OmniVoiceError.conflictingTraits("male", "female")) { try OmniVoiceDesign.normalized("male, female") }
        #expect(throws: OmniVoiceError.emptyDescription) { try OmniVoiceDesign.normalized(" , ") }
        #expect(OmniVoiceDesign.adding("male", to: "female, whisper") == "whisper, male")
    }

    @Test func languages() {
        #expect(OmniVoiceLanguages.all.count == 646)
        #expect(Set(OmniVoiceLanguages.all.map(\.id)).count == 646)
        #expect(OmniVoiceLanguages.matching("german").contains { $0.id == "de" })
        #expect(OmniVoiceLanguages.matching("fr").contains { $0.name == "French" })
    }

    @Test func qualityUsesThePackagePresets() {
        #expect(OmniVoiceRequest.Quality.fast.parameters.numStep == 16)
        #expect(OmniVoiceRequest.Quality.high.parameters.numStep == 64)
        #expect(OmniVoiceRequest.Quality.allCases.allSatisfy { $0.parameters.speed == 1 })
    }

    @Test func textIsPreparedAsInTheOriginal() {
        #expect(OmniVoiceText.splitAtTags("Oh [laughter] no [B EY1 S] [sigh]") == ["Oh ", "[laughter]", " no [B EY1 S] ", "[sigh]"])
        #expect(OmniVoiceText.combine(refText: " One. ", text: "Two\nthree\t four ") == "One. Two three four")
        #expect(OmniVoiceText.punctuated("Guten Tag ") == "Guten Tag.")
        #expect(OmniVoiceText.punctuated("Bonjour !") == "Bonjour !")
    }

    @Test func longTextIsSplitWithoutLosingWords() {
        let sentence = "Dr. Weber opens the clinic at nine, and the first patients are already waiting outside. "
        let text = String(repeating: sentence, count: 12)
        let parts = OmniVoiceText.parts(of: text, limit: 200)
        #expect(parts.count > 4)
        #expect(parts.allSatisfy { $0.count <= 210 })
        #expect(!parts.contains { $0.hasSuffix("Dr.") })
        #expect(parts.joined(separator: " ").split(separator: " ") == text.split(separator: " "))
        let noBreaks = Array(repeating: "wort", count: 200).joined(separator: " ")
        let split = OmniVoiceText.parts(of: noBreaks, limit: 90)
        #expect(split.allSatisfy { $0.count <= 90 })
        #expect(split.joined(separator: " ") == noBreaks)
        #expect(OmniVoiceText.parts(of: String(repeating: "\u{6F22}", count: 50), limit: 20).map(\.count) == [20, 20, 10])
    }

    @Test func soundIsLevelledAndJoined() throws {
        let quiet = AudioBuffer(samples: tone(seconds: 3, rate: 44_100).samples.map { $0 * 0.1 }, sampleRate: 44_100)
        let prepared = try OmniVoiceEngine.prepare(quiet)
        #expect(prepared.samples.count % 960 == 0)
        #expect((71_040 ... 72_000).contains(prepared.samples.count), "whole 960-sample frames only")
        #expect(prepared.level < 0.02)
        let level = (prepared.samples.reduce(Float(0)) { $0 + $1 * $1 } / Float(prepared.samples.count)).squareRoot()
        #expect(abs(level - 0.1) < 0.001)

        let one = [Float](repeating: 0.8, count: 24_000)
        let joined = OmniVoiceEngine.joined([one, one])
        #expect(joined.count == 50_400)
        #expect(joined[24_000 ..< 26_400].allSatisfy { $0 == 0 })
        #expect(joined[100] == 0.8)
        #expect(OmniVoiceEngine.finished(one, clipLevel: nil).max() == 0.5)
        #expect(OmniVoiceEngine.finished(one, clipLevel: 0.2)[12_000] == 0.8)
        #expect(abs(OmniVoiceEngine.finished(one, clipLevel: 0.05)[12_000] - 0.4) < 1e-6)
    }

    @Test func aLongClipGetsShortParts() {
        #expect(OmniVoiceEngine.limits(clipFrames: nil) == (30, 15))
        #expect(OmniVoiceEngine.limits(clipFrames: 500) == (20, 15))
        #expect(OmniVoiceEngine.limits(clipFrames: 501) == (8, 8))
    }

    @Test func aMissingFileIsAnErrorNotADownload() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("omnivoice-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        await #expect(throws: OmniVoiceError.notInstalled) {
            try await OmniVoiceEngine.synthesize(OmniVoiceRequest(text: "Hello."), modelDirectory: folder)
        }
    }
}

@MainActor
struct OmniVoiceRunModelTests {
    private nonisolated static let clip = AudioBuffer(samples: (0 ..< 96_000).map { 0.2 * sin(Float($0) * 0.05) },
                                                      sampleRate: 24_000)

    @Test func eachModeAsksForItsOwnFields() {
        let model = OmniVoiceRunModel()
        #expect(model.canStart)
        #expect(model.languageName == "Auto")
        model.mode = .clone
        #expect(!model.canStart)
        model.setClip(Self.clip, name: "clip.wav")
        #expect(!model.canStart, "a clone needs its transcript too")
        model.transcript = "Hello."
        #expect(model.canStart)
        model.mode = .design
        #expect(!model.canStart)
        model.design = "female"
        #expect(model.canStart)
        model.text = "  "
        #expect(!model.canStart)
        #expect(OmniVoiceRunModel.consent == "Only clone a voice you have permission to use.")
    }

    @Test func theRequestReachesTheStageAndTheResultComesBack() async throws {
        let model = OmniVoiceRunModel()
        model.mode = .design
        model.design = "Female, whisper"
        model.language = "de"
        model.quality = .high
        model.seedText = " 42 "
        var seen: OmniVoiceRequest?
        await model.start(autoplay: false) { request in
            seen = request
            return OmniVoiceStage(modelID: "m", template: request) { request, progress in
                progress(0.5)
                return AudioBuffer(samples: Array(repeating: 0.1, count: 36_000), sampleRate: 24_000)
            }
        }?.value
        #expect(seen == OmniVoiceRequest(text: model.text, voice: .design("female, whisper"), language: "de", quality: .high, seed: 42))
        #expect(model.buffer?.samples.count == 36_000)
        #expect(model.resultSummary == "1.5 seconds · seed 42")
        #expect(model.errorText == nil)
        #expect(!model.isRunning)
    }

    @Test func refusalsAreOnePlainSentence() {
        let model = OmniVoiceRunModel()
        model.seedText = "abc"
        #expect(model.start(autoplay: false) { OmniVoiceStage(modelID: "m", template: $0) } == nil)
        #expect(model.errorText == "The seed must be a whole number, or empty for a random one.")
        model.seedText = ""
        model.mode = .design
        model.design = "calm"
        #expect(model.start(autoplay: false) { OmniVoiceStage(modelID: "m", template: $0) } == nil)
        #expect(model.errorText?.contains("\"calm\"") == true)
    }

    @Test func stopEndsTheRunWithoutAnError() async {
        let model = OmniVoiceRunModel()
        let task = model.start(autoplay: false) { request in
            OmniVoiceStage(modelID: "m", template: request) { _, _ in
                try await Task.sleep(for: .seconds(60))
                return AudioBuffer(samples: [0.1], sampleRate: 24_000)
            }
        }
        model.stop()
        await task?.value
        #expect(!model.isRunning)
        #expect(model.errorText == nil)
        #expect(model.buffer == nil)
    }
}
