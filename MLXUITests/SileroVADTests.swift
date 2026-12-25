import AVFoundation
import Foundation
import Testing
@testable import MLXUIKit

/// Silero VAD without its weights: turning probabilities into parts, reading and saving recordings, and who claims it.
@MainActor
struct SileroVADTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == SileroVADCheckpoint.repository })
    }

    /// One probability for every 32 ms of `seconds`, high inside `speech`.
    private func activity(_ seconds: Double, speech: [ClosedRange<Double>], level: Float = 0.9) -> SpeechActivity {
        let count = Int(seconds / 0.032)
        return SpeechActivity(probabilities: (0 ..< count).map { index in
            speech.contains { $0.contains(Double(index) * 0.032) } ? level : 0.02
        }, sampleCount: count * SpeechActivity.chunkSamples)
    }

    /// Two channels with different tones, so a copy that loses a channel or its place shows.
    private func recording(seconds: Double, rate: Double = 44_100) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("silero-\(UUID().uuidString).wav")
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(seconds * rate)))
        buffer.frameLength = buffer.frameCapacity
        for frame in 0 ..< Int(buffer.frameLength) {
            buffer.floatChannelData?[0][frame] = Float(frame) / Float(buffer.frameLength)
            buffer.floatChannelData?[1][frame] = 0.25
        }
        try file.write(from: buffer)
        return url
    }

    // MARK: Parts

    @Test func findsThePartsAndJoinsShortPauses() {
        let activity = activity(20, speech: [2 ... 5, 5.4 ... 8, 12 ... 15])
        #expect(activity.stretches(minSilence: 0.1).count == 3)
        let joined = activity.stretches(minSilence: 1)
        #expect(joined.count == 2)
        #expect(abs((joined.first?.start ?? 0) - 2) < 0.1 && abs((joined.first?.end ?? 0) - 8) < 0.1)
    }

    @Test func strictnessDecidesWhatCounts() {
        let quiet = activity(10, speech: [2 ... 5], level: 0.4)
        #expect(quiet.stretches(threshold: 0.5).isEmpty)
        #expect(quiet.stretches(threshold: 0.3).count == 1)
        #expect(SpeechActivity(probabilities: [], sampleCount: 0).stretches().isEmpty)
    }

    @Test func speechAtTheVeryEndStaysInsideTheRecording() {
        let activity = activity(6, speech: [4 ... 6])
        #expect(activity.stretches().last?.end == activity.duration)
    }

    @Test func copiesAsTextAndCSV() {
        let parts = [SpeechStretch(start: 0.5, end: 2), SpeechStretch(start: 3_725, end: 3_726.25)]
        #expect(SpeechStretch.csv(parts) == "start,end\n0.500,2.000\n3725.000,3726.250\n")
        #expect(SpeechStretch.text(parts) == "0:00.500 – 0:02.000\n1:02:05.000 – 1:02:06.250")
    }

    @Test func refusesWhatItCannotRead() throws {
        let limit = SileroVADEngine.maxSeconds * SpeechActivity.sampleRate
        try SileroVADEngine.check(sampleCount: limit)
        #expect(throws: SileroVADError.self) { try SileroVADEngine.check(sampleCount: limit + 1) }
        #expect(throws: SileroVADError.noAudio) { try SileroVADEngine.check(sampleCount: 0) }
    }

    // MARK: Files

    @Test func readsAnyRecordingAt16kHz() async throws {
        let url = try recording(seconds: 3)
        defer { try? FileManager.default.removeItem(at: url) }
        let audio = try await SpeechAudioFile.read(url)
        #expect(audio.sampleRate == 16_000)
        #expect(abs(audio.samples.count - 48_000) < 100)
        let text = FileManager.default.temporaryDirectory.appendingPathComponent("silero-\(UUID().uuidString).wav")
        try Data("not a recording".utf8).write(to: text)
        defer { try? FileManager.default.removeItem(at: text) }
        await #expect(throws: SileroVADError.self) { try await SpeechAudioFile.read(text) }
    }

    @Test func savesTheSpeechInTheRecordingsOwnQuality() async throws {
        let url = try recording(seconds: 4)
        let target = url.deletingPathExtension().appendingPathExtension("speech.wav")
        defer { for file in [url, target] { try? FileManager.default.removeItem(at: file) } }
        try await SpeechAudioFile.writeSpeech(from: url, stretches: [.init(start: 1, end: 2), .init(start: 3, end: 9)], to: target)
        let saved = try AVAudioFile(forReading: target)
        #expect(saved.fileFormat.sampleRate == 44_100 && saved.fileFormat.channelCount == 2)
        #expect(saved.length == 88_200, "one second, then the last second that exists")
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: saved.processingFormat, frameCapacity: 88_200))
        try saved.read(into: buffer)
        let left = try #require(buffer.floatChannelData?[0]), right = try #require(buffer.floatChannelData?[1])
        #expect(abs(left[0] - 0.25) < 0.001 && abs(left[44_100] - 0.75) < 0.001)
        #expect(abs(right[50_000] - 0.25) < 0.001)
    }

    // MARK: Run screen

    private func finished(_ url: URL, _ detect: @escaping SileroVADStage.Detect) async -> SileroVADRunModel {
        let model = SileroVADRunModel()
        model.choose(url)
        await model.start(stage: SileroVADStage(modelID: "x", detect: detect))?.value
        return model
    }

    @Test func theRunScreenFollowsTheSlidersAndSaves() async throws {
        let url = try recording(seconds: 20)
        defer { try? FileManager.default.removeItem(at: url) }
        let found = activity(20, speech: [2 ... 5, 5.4 ... 8, 12 ... 15])
        let model = await finished(url) { _, _ in found }
        #expect(model.stretches.count == 2 && model.errorText == nil && !model.isRunning)
        #expect(model.summary.hasPrefix("2 parts, 9 seconds of speech"))
        model.minSilence = 0.1
        #expect(model.stretches.count == 3)
        model.threshold = 0.95
        #expect(model.stretches.isEmpty && model.summary == "No speech found")
        model.threshold = 0.5
        await model.prepareSpeechOnly()?.value
        let saved = try #require(model.savedSpeech)
        #expect(saved.lastPathComponent.hasSuffix("speech only.wav"))
        #expect(abs(Double(try AVAudioFile(forReading: saved).length) / 44_100 - model.speechSeconds) < 0.01)
        model.close()
        #expect(!FileManager.default.fileExists(atPath: saved.path))
    }

    @Test func theRunScreenShowsPlainErrors() async throws {
        let url = try recording(seconds: 1)
        defer { try? FileManager.default.removeItem(at: url) }
        let missing = await finished(url) { _, _ in throw SileroVADError.notInstalled }
        #expect(missing.errorText == SileroVADError.notInstalled.errorDescription)
        let stopped = await finished(url) { _, _ in throw CancellationError() }
        #expect(stopped.errorText == nil && stopped.activity == nil)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFiles() throws {
        let entry = try entry()
        #expect(entry.family == SileroVADCheckpoint.family && entry.displayName == SileroVADCheckpoint.display)
        #expect(entry.runnerKind == .vad && entry.license == "mit")
        #expect(InstalledModelIndex.kind(modelType: "vad", family: entry.family) == .vad)
        let bytes = SileroVADCheckpoint.components.reduce(Int64(0)) { $0 + $1.bytes }
        #expect(abs(Double(bytes) / 1e9 - entry.downloadSizeGB) < 0.0001)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["config.json", "model.safetensors"])
        #expect(entry.description?.contains("\(SileroVADEngine.maxSeconds / 3_600) hours") == true)
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "silero-vad")
        for other in try catalog() where other.hfModelId != SileroVADCheckpoint.repository {
            #expect(SileroVADSDK().claim(other) == .no, "\(other.displayName)")
        }
    }

    /// 1.187 GB is the measured peak on a three-hour recording (`SileroVADSmokeTests`, 2026-12-25).
    @Test func theBookingCoversTheMeasuredPeak() throws {
        #expect(ModelLoadProfile.entry(for: .vad).workingSetBytes >= 1_187_000_000)
        #expect(try catalog().first { $0.hfModelId == SileroVADCheckpoint.repository }?.ramGB == 1.2)
    }

    @Test func noWorkflowRowOffersIt() throws {
        let catalog = try catalog()
        for task in ["Transcribe", "Identify Speakers", "Enhance Audio"] {
            let derived = TaskModels.derivedModels(for: task, catalog: catalog, claimableModelIDs: Set(catalog.map(\.id)))
            #expect(!derived.contains { $0.modelEntry?.hfModelId == SileroVADCheckpoint.repository }, "\(task)")
        }
    }
}
