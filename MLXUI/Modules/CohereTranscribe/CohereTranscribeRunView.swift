import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a recording, pick its language if you know it, and read the text or the time of every word.
struct CohereTranscribeRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let makeStage: (String?) -> any PipelineStage
    @State var model = CohereTranscribeRunModel()
    @State var showsTimes = false
    @State private var language: String?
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
            Picker("Language", selection: $language) {
                Text("Detect automatically").tag(String?.none)
                Divider()
                ForEach(CohereTranscribeCheckpoint.languages, id: \.self) { code in
                    Text(Self.name(of: code)).tag(String?.some(code))
                }
            }
            .frame(maxWidth: 300).disabled(model.isRunning)
            Text("Pick the language for clips shorter than about 4 seconds.")
                .font(.caption).foregroundStyle(.secondary)
            if model.isRunning {
                ProgressView(value: model.progress) { Text("Transcribing…").font(.callout) }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let transcript = model.transcript { result(transcript) }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 640, height: 680)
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

    static func name(of code: String) -> String {
        Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: ModelType.asr.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Speech to text, with a time for every word").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func result(_ transcript: TimedTranscript) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Picker("Show", selection: $showsTimes) {
                    Text("Text").tag(false)
                    Text("Word Times").tag(true)
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
                Spacer()
                if showsTimes {
                    Button("Copy as CSV") { TextClipboard.copy(transcript.csv) }.disabled(transcript.words.isEmpty)
                    Button("Copy as Subtitles (SRT)") { TextClipboard.copy(transcript.srt) }.disabled(transcript.words.isEmpty)
                } else {
                    Button("Copy") { TextClipboard.copy(transcript.text) }
                    AskInChatButton { .text(transcript.text, name: "transcript") }
                }
            }
            if transcript.missesTimes {
                Label("Some words couldn't be timed, so they are only in the text.", systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
            }
            ScrollView {
                Group {
                    if showsTimes {
                        LazyVStack(alignment: .leading, spacing: 4) {
                            ForEach(Array(transcript.words.enumerated()), id: \.offset) { _, word in
                                HStack(spacing: 12) {
                                    Text("\(TimedTranscript.clock(word.start)) – \(TimedTranscript.clock(word.end))")
                                        .font(.callout).monospacedDigit().foregroundStyle(.secondary)
                                        .frame(width: 150, alignment: .leading)
                                    Text(word.text).textSelection(.enabled)
                                }
                            }
                        }
                    } else {
                        Text(transcript.text).textSelection(.enabled)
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
                Button("Run") { if let audioURL { model.start(audioURL: audioURL, stage: makeStage(language)) } }
                    .keyboardShortcut(.defaultAction).disabled(audioURL == nil)
            }
        }
    }
}

@MainActor
@Observable
final class CohereTranscribeRunModel {
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    private(set) var transcript: TimedTranscript?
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
                transcript = try JSONDecoder().decode(TimedTranscript.self, from: Data(json.utf8))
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
