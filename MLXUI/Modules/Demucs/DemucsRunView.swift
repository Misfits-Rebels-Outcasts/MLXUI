import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a song, split it, listen to the singing and the music on their own, and save either one.
struct DemucsRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = DemucsRunModel()
    @State private var showImporter = false
    @State private var isDropTargeted = false
    @State private var saving: DemucsRunModel.Track?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Song…") { showImporter = true }.disabled(model.isRunning)
                Text(model.song?.lastPathComponent ?? "No song selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Text("Songs up to \(DemucsEngine.maxSeconds / 60) minutes. The saved files are stereo WAV files at 44.1 kHz.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning { ProgressView("Splitting the song…", value: model.progress) }
            if let error = model.errorText { RunErrorBar(message: error) }
            if model.tracks != nil { result }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 600, height: 440)
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.audio]) { result in
            if case let .success(url) = result { model.choose(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning, let url = urls.first else { return false }
            model.choose(url)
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
        .onDisappear { model.close() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: ModelType.separate.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Splits a song into the singing and the music").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private var result: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(DemucsRunModel.Track.allCases) { track in
                HStack(spacing: 12) {
                    Button { model.toggle(track) } label: {
                        Image(systemName: model.playing == track ? "stop.fill" : "play.fill").frame(width: 14)
                    }
                    .accessibilityLabel(model.playing == track ? "Stop \(track.rawValue)" : "Play \(track.rawValue)")
                    Text(track.rawValue)
                    Spacer()
                    if track != .song { Button("Save WAV…") { saving = track } }
                }
            }
            Text("Switch between them while they play: each goes on from the same moment.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(12)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
        .fileExporter(isPresented: Binding(get: { saving != nil }, set: { if !$0 { saving = nil } }),
                      document: saving.flatMap { model.file($0) }.map(WAVFileDocument.init(file:)), contentType: .wav,
                      defaultFilename: saving.map { model.savedName($0) }) { model.saved($0) }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Split Song") { model.start(stage: stage) }
                    .keyboardShortcut(.defaultAction).disabled(model.song == nil)
            }
        }
    }
}

/// A finished WAV file on disk, copied to where the person saves it without being read into memory.
nonisolated struct WAVFileDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.wav]
    let file: URL

    init(file: URL) { self.file = file }
    init(configuration: ReadConfiguration) throws { throw CocoaError(.featureUnsupported) }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { try FileWrapper(url: file) }
}
