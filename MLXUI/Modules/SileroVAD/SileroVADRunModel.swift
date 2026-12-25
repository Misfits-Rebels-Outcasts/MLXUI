import AVFoundation
import Foundation

@MainActor
@Observable
final class SileroVADRunModel {
    private(set) var audioURL: URL?
    private(set) var isRunning = false
    private(set) var isSaving = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    private(set) var activity: SpeechActivity?
    private(set) var stretches: [SpeechStretch] = []
    private(set) var playing: SpeechStretch?
    /// The speech-only recording, waiting to be moved to where the person wants it.
    private(set) var savedSpeech: URL?

    var threshold = Double(SpeechActivity.defaultThreshold) { didSet { update() } }
    /// Pauses shorter than this stay part of the speech around them.
    var minSilence = 0.5 { didSet { update() } }

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var playback: Task<Void, Never>?
    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var hasAccess = false

    var speechSeconds: Double { stretches.reduce(0) { $0 + $1.duration } }

    var summary: String {
        guard let activity else { return "" }
        guard !stretches.isEmpty else { return "No speech found" }
        let share = Int((100 * speechSeconds / max(activity.duration, 0.001)).rounded())
        return "\(stretches.count) part\(stretches.count == 1 ? "" : "s"), \(SortformerEngine.spoken(speechSeconds)) of speech (\(share)% of the recording)"
    }

    func choose(_ url: URL) {
        guard !isRunning, !isSaving else { return }
        close()
        audioURL = url
        hasAccess = url.startAccessingSecurityScopedResource()
        activity = nil
        stretches = []
        errorText = nil
    }

    @discardableResult
    func start(stage: any PipelineStage) -> Task<Void, Never>? {
        guard !isRunning, !isSaving, let audioURL else { return nil }
        stopPlaying()
        isRunning = true
        progress = 0
        errorText = nil
        activity = nil
        stretches = []
        let task = Task {
            do {
                let audio = try await SpeechAudioFile.read(audioURL)
                let output = try await stage.run(.audio(audio)) { value in
                    Task { @MainActor in self.progress = max(self.progress, value) }
                }
                try Task.checkCancellation()
                guard case let .text(json) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                activity = try JSONDecoder().decode(SpeechActivity.self, from: Data(json.utf8))
                update()
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    /// Leaving the screen: stop everything and give the file back.
    func close() {
        stop()
        stopPlaying()
        discardSaved()
        if hasAccess { audioURL?.stopAccessingSecurityScopedResource() }
        hasAccess = false
        audioURL = nil
    }

    private func update() {
        stretches = activity?.stretches(threshold: Float(threshold), minSilence: minSilence) ?? []
        if let playing, !stretches.contains(playing) { stopPlaying() }
    }

    // MARK: Listening

    func toggle(_ stretch: SpeechStretch) {
        if playing == stretch { return stopPlaying() }
        stopPlaying()
        guard let audioURL else { return }
        do {
            let player = try AVAudioPlayer(contentsOf: audioURL)
            player.currentTime = stretch.start
            guard player.play() else { return }
            self.player = player
            playing = stretch
            playback = Task {
                while !Task.isCancelled, player.isPlaying, player.currentTime < stretch.end {
                    try? await Task.sleep(for: .milliseconds(30))
                }
                if !Task.isCancelled { stopPlaying() }
            }
        } catch {
            errorText = "This recording can't be played: \(error.localizedDescription)"
        }
    }

    func stopPlaying() {
        playback?.cancel()
        player?.stop()
        player = nil
        playing = nil
    }

    // MARK: Saving only the speech

    @discardableResult
    func prepareSpeechOnly() -> Task<Void, Never>? {
        guard !isRunning, !isSaving, let audioURL, !stretches.isEmpty else { return nil }
        isSaving = true
        errorText = nil
        discardSaved()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("speech-\(UUID().uuidString)", isDirectory: true)
        let target = folder.appendingPathComponent("\(audioURL.deletingPathExtension().lastPathComponent) speech only.wav")
        let stretches = stretches
        let task = Task {
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try await SpeechAudioFile.writeSpeech(from: audioURL, stretches: stretches, to: target)
                savedSpeech = target
            } catch {
                try? FileManager.default.removeItem(at: folder)
                if !(error is CancellationError) { errorText = "Saving failed: \(error.localizedDescription)" }
            }
            isSaving = false
        }
        self.task = task
        return task
    }

    func finishSaving(_ result: Result<URL, any Error>) {
        if case .failure(let error) = result { errorText = "Saving failed: \(error.localizedDescription)" }
        discardSaved()
    }

    func discardSaved() {
        if let savedSpeech { try? FileManager.default.removeItem(at: savedSpeech.deletingLastPathComponent()) }
        savedSpeech = nil
    }
}
