import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a recording, find the speech, listen to each part, and save the recording without the silence.
struct SileroVADRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = SileroVADRunModel()
    @State private var showImporter = false
    @State private var isDropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Audio…") { showImporter = true }.disabled(model.isRunning || model.isSaving)
                Text(model.audioURL?.lastPathComponent ?? "No file selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Text("Recordings up to \(SileroVADEngine.maxSeconds / 3_600) hours, in any language. It finds where people speak, not what they say or who they are.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning {
                ProgressView(value: model.progress) { Text("Finding speech…").font(.callout) }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let activity = model.activity { result(activity) }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 640, height: 700)
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.audio]) { result in
            if case let .success(url) = result { model.choose(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning, !model.isSaving, let url = urls.first else { return false }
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
            Image(systemName: ModelType.vad.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Where people speak in a recording").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func result(_ activity: SpeechActivity) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(model.summary, systemImage: model.stretches.isEmpty ? "exclamationmark.circle" : "checkmark.circle.fill")
                .foregroundStyle(model.stretches.isEmpty ? Color.secondary : Color.green)
                .font(.subheadline.bold())
            SpeechTimelineView(stretches: model.stretches, duration: activity.duration, playing: model.playing)
            Grid(alignment: .leading, verticalSpacing: 6) {
                GridRow {
                    Text("Strictness")
                    Slider(value: $model.threshold, in: 0.2 ... 0.9)
                    Text(model.threshold, format: .number.precision(.fractionLength(2))).monospacedDigit()
                }
                .help("Lower finds quiet speech and may let noise in. Higher keeps only clear speech.")
                GridRow {
                    Text("Join pauses under")
                    Slider(value: $model.minSilence, in: 0.1 ... 3)
                    Text("\(model.minSilence, format: .number.precision(.fractionLength(1))) s").monospacedDigit()
                }
                .help("Pauses shorter than this stay part of the speech around them.")
            }
            .font(.callout)
            HStack {
                Button("Copy as Text") { TextClipboard.copy(SpeechStretch.text(model.stretches)) }
                Button("Copy as CSV") { TextClipboard.copy(SpeechStretch.csv(model.stretches)) }
                Spacer()
                if model.isSaving { ProgressView().controlSize(.small) }
                Button("Save Speech Only…") { model.prepareSpeechOnly() }.disabled(model.isSaving)
                    .help("Saves the recording as a WAV file with the parts without speech left out.")
                    .fileMover(isPresented: Binding(get: { model.savedSpeech != nil }, set: { _ in }), file: model.savedSpeech) {
                        model.finishSaving($0)
                    } onCancellation: {
                        model.discardSaved()
                    }
            }
            .disabled(model.stretches.isEmpty)
            Table(model.stretches) {
                TableColumn("") { stretch in
                    Button { model.toggle(stretch) } label: {
                        Image(systemName: model.playing == stretch ? "stop.fill" : "play.fill")
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(model.playing == stretch ? "Stop" : "Play this part")
                }
                .width(24)
                TableColumn("Start") { Text(SpeakerSegments.clock($0.start)).monospacedDigit() }
                TableColumn("End") { Text(SpeakerSegments.clock($0.end)).monospacedDigit() }
                TableColumn("Length") { Text(SpeakerSegments.seconds($0.duration) + " s").monospacedDigit() }
            }
            .frame(minHeight: 160)
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Find Speech") { model.start(stage: stage) }
                    .keyboardShortcut(.defaultAction).disabled(model.audioURL == nil || model.isSaving)
            }
        }
    }
}

/// One lane with a bar for every part with speech, drawn in one pass because a long recording can have thousands.
struct SpeechTimelineView: View {
    let stretches: [SpeechStretch]
    let duration: Double
    var playing: SpeechStretch?

    var body: some View {
        let span = max(duration, 0.001)
        VStack(alignment: .leading, spacing: 4) {
            Canvas { context, size in
                for stretch in stretches {
                    let bar = CGRect(x: size.width * stretch.start / span, y: 0,
                                     width: max(1, size.width * stretch.duration / span), height: size.height)
                    context.fill(Path(bar), with: .color(stretch == playing ? .orange : .blue))
                }
            }
            .frame(height: 26)
            .background(.quaternary.opacity(0.4))
            .clipShape(RoundedRectangle(cornerRadius: 4))
            .accessibilityLabel("Timeline of the speech in the recording")
            GeometryReader { proxy in
                ForEach(SpeakerSegments.axisTicks(duration: span), id: \.self) { tick in
                    Text(SpeakerTimelineView.tickLabel(tick))
                        .font(.system(size: 9)).foregroundStyle(.secondary).monospacedDigit().fixedSize()
                        .offset(x: min(proxy.size.width * tick / span, max(0, proxy.size.width - 30)))
                }
            }
            .frame(height: 12)
        }
        .padding(8)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
    }
}
