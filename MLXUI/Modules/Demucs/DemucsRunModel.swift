import AVFoundation
import Foundation

@MainActor
@Observable
final class DemucsRunModel {
    enum Track: String, CaseIterable, Identifiable {
        case song = "Original", vocals = "Vocals", instrumental = "Instrumental"
        var id: Self { self }
    }

    private(set) var song: URL?
    private(set) var tracks: DemucsTracks?
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    private(set) var playing: Track?

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var playback: Task<Void, Never>?
    @ObservationIgnored private var player: AVAudioPlayer?
    /// Where the music was, so switching tracks goes on from the same moment.
    @ObservationIgnored private var position = 0.0
    @ObservationIgnored private var hasAccess = false

    func file(_ track: Track) -> URL? {
        switch track {
        case .song: song
        case .vocals: tracks?.vocals
        case .instrumental: tracks?.instrumental
        }
    }

    func savedName(_ track: Track) -> String {
        "\(song?.deletingPathExtension().lastPathComponent ?? "song") \(track.rawValue.lowercased())"
    }

    func choose(_ url: URL) {
        guard !isRunning else { return }
        close()
        song = url
        hasAccess = url.startAccessingSecurityScopedResource()
        errorText = nil
    }

    @discardableResult
    func start(stage: any PipelineStage) -> Task<Void, Never>? {
        guard !isRunning, let song else { return nil }
        stopPlaying()
        discardTracks()
        isRunning = true
        progress = 0
        errorText = nil
        let task = Task {
            do {
                let output = try await stage.run(.text(song.path)) { value in
                    Task { @MainActor in self.progress = max(self.progress, value) }
                }
                guard case let .text(folder) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                tracks = DemucsTracks(folder: URL(fileURLWithPath: folder, isDirectory: true))
                if Task.isCancelled { discardTracks() }
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    /// Leaving the screen: stop everything, remove the unsaved tracks and give the file back.
    func close() {
        stop()
        stopPlaying()
        discardTracks()
        if hasAccess { song?.stopAccessingSecurityScopedResource() }
        hasAccess = false
        song = nil
    }

    private func discardTracks() {
        if let tracks { try? FileManager.default.removeItem(at: tracks.folder) }
        tracks = nil
        position = 0
    }

    // MARK: Listening

    func toggle(_ track: Track) {
        if playing == track { return stopPlaying() }
        stopPlaying()
        guard let file = file(track) else { return }
        do {
            let player = try AVAudioPlayer(contentsOf: file)
            player.currentTime = position < player.duration - 0.5 ? position : 0
            guard player.play() else { return }
            self.player = player
            playing = track
            playback = Task {
                while !Task.isCancelled, player.isPlaying { try? await Task.sleep(for: .milliseconds(100)) }
                if !Task.isCancelled {
                    stopPlaying()
                    position = 0
                }
            }
        } catch {
            errorText = "This can't be played: \(error.localizedDescription)"
        }
    }

    func stopPlaying() {
        playback?.cancel()
        if let player { position = player.currentTime }
        player?.stop()
        player = nil
        playing = nil
    }

    func saved(_ result: Result<URL, any Error>) {
        if case .failure(let error) = result { errorText = "Saving failed: \(error.localizedDescription)" }
    }
}
