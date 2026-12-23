import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a recording, run, and read who said what.
struct MossTranscribeRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = MossTranscribeRunModel()
    @State private var audioURL: URL?
    @State private var showImporter = false
    @State private var isDropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Audio…") { showImporter = true }.disabled(model.isRunning)
                Text(audioURL?.lastPathComponent ?? "No file selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Text("Recordings up to \(SortformerEngine.spoken(MossTranscribeEngine.maxSeconds)). The model finds the language and the number of speakers itself.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning {
                ProgressView(value: model.progress) { Text("Writing down who said what…").font(.callout) }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let transcript = model.transcript { result(transcript) }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 680, height: 720)
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.audio]) { result in
            if case let .success(url) = result { audioURL = url }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning, let url = urls.first else { return false }
            audioURL = url
            return true
        } isTargeted: { isDropTargeted = $0 }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [6]))
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .onDisappear { model.stop() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: ModelType.asr.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Who said what, and when").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func result(_ transcript: SpokenTranscript) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                let count = transcript.speakers.count
                Label("\(count) speaker\(count == 1 ? "" : "s"), \(transcript.lines.count) line\(transcript.lines.count == 1 ? "" : "s")",
                      systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green).font(.subheadline.bold())
                Spacer()
                Button("Copy as Text") { TextClipboard.copy(transcript.plainText) }
                Button("Copy as CSV") { TextClipboard.copy(transcript.csv) }
                AskInChatButton { .text(transcript.plainText, name: "transcript") }
            }
            if let notice = transcript.notice {
                Label(notice, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !transcript.segments.isEmpty {
                SpeakerTimelineView(segments: transcript.segments, duration: transcript.duration)
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(Array(transcript.lines.enumerated()), id: \.offset) { _, line in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Circle().fill(line.speaker.map { SpeakerTimelineView.color(for: max(0, $0 - 1)) } ?? .secondary)
                                    .frame(width: 8, height: 8)
                                Text(line.label).font(.caption.bold())
                                Text(SpokenTranscript.clock(line.start)).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                            }
                            Text(line.text).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
            }
            .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Run") { if let audioURL { model.start(audioURL: audioURL, stage: stage) } }
                    .keyboardShortcut(.defaultAction).disabled(audioURL == nil)
            }
        }
    }
}

@MainActor
@Observable
final class MossTranscribeRunModel {
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    var transcript: SpokenTranscript?
    @ObservationIgnored private var task: Task<Void, Never>?

    @discardableResult
    func start(audioURL: URL, stage: any PipelineStage) -> Task<Void, Never>? {
        guard !isRunning else { return nil }
        isRunning = true
        progress = 0
        errorText = nil
        transcript = nil
        let accessed = audioURL.startAccessingSecurityScopedResource()
        let task = Task {
            defer {
                if accessed { audioURL.stopAccessingSecurityScopedResource() }
                isRunning = false
            }
            do {
                // Decoding a long recording takes a moment, so it stays off the main actor.
                let buffer = try await Task.detached { try AudioFileReader.read(audioURL) }.value
                let output = try await stage.run(.audio(buffer)) { value in
                    Task { @MainActor [weak self] in
                        guard let self, isRunning else { return }
                        progress = max(progress, value)
                    }
                }
                try Task.checkCancellation()
                guard case let .text(json) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                transcript = try JSONDecoder().decode(SpokenTranscript.self, from: Data(json.utf8))
            } catch is CancellationError {
                // Stopped by the person.
            } catch {
                errorText = MLXErrorGuard.sentence(for: error)
            }
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }
}
