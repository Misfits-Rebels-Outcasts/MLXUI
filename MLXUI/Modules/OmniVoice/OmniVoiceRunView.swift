import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// OmniVoice's Run screen: text in, speech out, in a default, cloned or described voice.
struct OmniVoiceRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let handedStage: any PipelineStage
    @State private var model = OmniVoiceRunModel()
    @State private var showImporter = false
    @State private var showLanguages = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Image(systemName: "person.wave.2").foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(entry.displayName).font(.headline)
                    Text("Text → speech").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
            }
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Label(OmniVoiceCheckpoint.nonCommercialNotice, systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                    textSection
                    voiceSection
                    settingsSection
                    if model.isRunning {
                        ProgressView(value: model.progress) { Text("Speaking…").font(.callout).foregroundStyle(.secondary) }
                    }
                    if model.buffer != nil { resultRow }
                    if let error = model.errorText { RunErrorBar(message: error) }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                if model.isRunning {
                    Button("Stop") { model.stop() }
                } else {
                    Button("Synthesize") { model.start(entry: entry, handedStage: handedStage) }
                        .keyboardShortcut(.defaultAction)
                        .disabled(!model.canStart)
                }
            }
        }
        .padding(18)
        .frame(width: 580, height: 680)
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.audio]) { result in
            if case let .success(url) = result { model.loadClip(url) }
        }
        .onDisappear { model.stop(); model.stopPlayback() }
    }

    private var textSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Text to speak").font(.subheadline.bold())
                Spacer()
                Text("\(model.text.count) / \(OmniVoiceRequest.maxCharacters)").font(.caption).monospacedDigit()
                    .foregroundStyle(model.text.count > OmniVoiceRequest.maxCharacters ? .red : .secondary)
            }
            TextEditor(text: $model.text)
                .font(.body).frame(minHeight: 110).padding(6)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    private var voiceSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Voice", selection: $model.mode) {
                ForEach(OmniVoiceRunModel.Mode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            switch model.mode {
            case .standard:
                Text("The model picks a voice. The same text, settings and seed give the same recording.").font(.caption).foregroundStyle(.secondary)
            case .clone:
                Text(OmniVoiceRunModel.consent).font(.callout.bold())
                HStack {
                    Button("Choose Audio…") { showImporter = true }
                    Text(model.clipName ?? "3 to 30 seconds of one person speaking; 5 to 20 works best")
                        .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                TextField("Type exactly what is said in the clip", text: $model.transcript, axis: .vertical)
                    .lineLimit(2 ... 5).textFieldStyle(.roundedBorder)
            case .design:
                HStack {
                    TextField("female, low pitch, british accent", text: $model.design).textFieldStyle(.roundedBorder)
                    Menu("Add") {
                        ForEach(OmniVoiceDesign.groups) { group in
                            Menu(group.id) {
                                ForEach(group.traits, id: \.self) { trait in
                                    Button(trait) { model.design = OmniVoiceDesign.adding(trait, to: model.design) }
                                }
                            }
                        }
                    }
                    .fixedSize()
                }
                Text("The model knows only the words in the Add menu. Accents work with English text.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var settingsSection: some View {
        HStack(spacing: 16) {
            Button { showLanguages = true } label: { Label("Language: \(model.languageName)", systemImage: "globe") }
                .popover(isPresented: $showLanguages) {
                    OmniVoiceLanguagePicker(selection: $model.language, isPresented: $showLanguages)
                }
            Picker("Quality", selection: $model.quality) {
                ForEach(OmniVoiceRequest.Quality.allCases) { Text($0.rawValue).tag($0) }
            }
            .fixedSize()
            HStack(spacing: 4) {
                Text("Seed")
                TextField("Random", text: $model.seedText).textFieldStyle(.roundedBorder).frame(width: 90)
            }
        }
    }

    private var resultRow: some View {
        HStack(spacing: 12) {
            Button { model.play() } label: { Label("Play", systemImage: "play.fill") }
            Button { model.save() } label: { Label("Save WAV…", systemImage: "square.and.arrow.down") }
            if let summary = model.resultSummary { Text(summary).font(.caption).foregroundStyle(.secondary).textSelection(.enabled) }
            Spacer()
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct OmniVoiceLanguagePicker: View {
    @Binding var selection: String?
    @Binding var isPresented: Bool
    @State private var query = ""

    var body: some View {
        VStack(spacing: 8) {
            TextField("Search \(OmniVoiceLanguages.all.count) languages", text: $query).textFieldStyle(.roundedBorder)
            List {
                if query.isEmpty { row("Auto", id: nil) }
                ForEach(OmniVoiceLanguages.matching(query)) { row($0.name, id: $0.id) }
            }
        }
        .padding(10)
        .frame(width: 300, height: 360)
    }

    private func row(_ name: String, id: String?) -> some View {
        Button { selection = id; isPresented = false } label: {
            HStack {
                Text(name)
                Spacer()
                if selection == id { Image(systemName: "checkmark") }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

@MainActor @Observable
final class OmniVoiceRunModel {
    enum Mode: String, CaseIterable, Identifiable {
        case standard = "Default voice"
        case clone = "Clone a voice"
        case design = "Describe a voice"
        var id: String { rawValue }
    }

    static let consent = "Only clone a voice you have permission to use."

    var text = "Hello! This is OmniVoice, speaking on this Mac."
    var mode = Mode.standard
    var transcript = ""
    var design = ""
    var language: String?
    var quality = OmniVoiceRequest.Quality.fast
    /// Empty = a new seed for each run.
    var seedText = ""

    private(set) var clip: AudioBuffer?
    private(set) var clipName: String?
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var buffer: AudioBuffer?
    private(set) var resultSummary: String?
    private(set) var errorText: String?
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var player: AVAudioPlayer?

    var languageName: String {
        language.flatMap { id in OmniVoiceLanguages.all.first { $0.id == id }?.name } ?? "Auto"
    }

    /// Whether the fields this mode needs are filled in. Their contents are checked by `OmniVoiceRequest.validated()`.
    var canStart: Bool {
        func filled(_ value: String) -> Bool { !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !isRunning, filled(text) else { return false }
        switch mode {
        case .standard: return true
        case .clone: return clip != nil && filled(transcript)
        case .design: return filled(design)
        }
    }

    func loadClip(_ url: URL) {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        errorText = nil
        do { setClip(try AudioFileReader.read(url), name: url.lastPathComponent) } catch {
            errorText = "\(url.lastPathComponent) couldn't be read as audio."
        }
    }

    func setClip(_ clip: AudioBuffer, name: String) {
        self.clip = clip
        clipName = name
    }

    func request() throws -> OmniVoiceRequest {
        let seed: UInt64
        let typed = seedText.trimmingCharacters(in: .whitespaces)
        if typed.isEmpty {
            seed = UInt64.random(in: 0 ... UInt64(UInt32.max))
        } else if let value = UInt64(typed) {
            seed = value
        } else {
            throw OmniVoiceRunError.badSeed
        }
        let voice: OmniVoiceRequest.Voice
        switch mode {
        case .standard: voice = .standard
        case .clone:
            guard let clip else { throw OmniVoiceError.clipLength }
            voice = .clone(clip: clip, transcript: transcript)
        case .design: voice = .design(design)
        }
        return try OmniVoiceRequest(text: text, voice: voice, language: language, quality: quality, seed: seed).validated()
    }

    func start(entry: ModelEntry, handedStage: any PipelineStage) {
        start { request in
            LeasingStage.perRun(handedStage, config: StageConfig()) { _ in OmniVoiceStage(modelID: entry.id, template: request) }
        }
    }

    /// Returns the running task so a test can wait for it.
    @discardableResult
    func start(autoplay: Bool = true, stage: (OmniVoiceRequest) -> any PipelineStage) -> Task<Void, Never>? {
        guard canStart else { return nil }
        stopPlayback()
        errorText = nil
        buffer = nil
        resultSummary = nil
        let request: OmniVoiceRequest
        do { request = try self.request() } catch {
            errorText = error.localizedDescription
            return nil
        }
        let stage = stage(request)
        isRunning = true
        progress = 0
        let started = Task {
            defer { isRunning = false }
            do {
                let result = try await stage.run(.text(request.text)) { value in
                    Task { @MainActor in
                        guard self.isRunning else { return }
                        self.progress = max(self.progress, value)
                    }
                }
                try Task.checkCancellation()
                guard case let .audio(audio) = result else {
                    throw StageError.kindMismatch(expected: .audio, got: result.kind)
                }
                buffer = audio
                let seconds = Double(audio.samples.count) / Double(max(1, audio.sampleRate))
                resultSummary = String(format: "%.1f seconds · seed ", seconds) + String(request.seed)
                if autoplay { play() }
            } catch is CancellationError {
            } catch let error as OmniVoiceError {
                errorText = error.localizedDescription
            } catch {
                if !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
        }
        task = started
        return started
    }

    func stop() { task?.cancel() }

    func stopPlayback() {
        player?.stop()
        player = nil
    }

    func play() {
        guard let buffer else { return }
        do {
            let player = try AVAudioPlayer(data: AudioWriter.wavData(buffer))
            self.player = player
            player.play()
        } catch {
            errorText = "Playback failed: \(error.localizedDescription)"
        }
    }

    func save() {
        guard let buffer else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.wav]
        panel.nameFieldStringValue = "speech.wav"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try AudioWriter.writeWAV(buffer, to: url) } catch {
            errorText = "Save failed: \(error.localizedDescription)"
        }
    }
}

enum OmniVoiceRunError: LocalizedError {
    case badSeed
    var errorDescription: String? { "The seed must be a whole number, or empty for a random one." }
}
