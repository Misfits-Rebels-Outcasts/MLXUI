import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a picture, enlarge it two or four times, compare it with the original and save it.
struct RealESRGANRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    @State var model: RealESRGANRunModel
    @State private var showImporter = false
    @State private var isDropTargeted = false
    @State private var showsPixels = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Picture…") { showImporter = true }.disabled(model.isRunning || model.isReading)
                Text(model.name ?? "No picture selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                Spacer()
                Picker("Size", selection: $model.scale) {
                    Text("2×").tag(2)
                    Text("4×").tag(4)
                }
                .pickerStyle(.segmented).fixedSize().disabled(model.isRunning)
            }
            Text("It sharpens edges and adds likely detail. It can't bring back words or faces that are too blurred to read.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning { ProgressView("Enlarging…", value: model.progress) }
            if let error = model.errorText { RunErrorBar(message: error) }
            canvas
            if let enlarged = model.enlarged { result(enlarged) }
            footer
        }
        .padding(18)
        .frame(width: 760, height: 720)
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.image]) { result in
            if case let .success(url) = result { model.choose(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning, !model.isReading, let url = urls.first else { return false }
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
        .onDisappear { model.stop() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: ModelType.upscale.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Makes a small picture larger and sharper").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private var canvas: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 8).fill(.quaternary.opacity(0.35))
            if let shown = model.shown {
                let picture = Image(shown, scale: 1, label: Text(model.enlarged == nil || model.showsOriginal ? "Original" : "Enlarged"))
                    .resizable().interpolation(.medium)
                if showsPixels, let enlarged = model.enlarged {
                    // Both pictures at the enlarged one's size, so switching compares the same spot.
                    ScrollView([.horizontal, .vertical]) {
                        picture.frame(width: CGFloat(enlarged.width) / 2, height: CGFloat(enlarged.height) / 2)
                    }
                    .defaultScrollAnchor(.center)
                } else {
                    picture.aspectRatio(contentMode: .fit)
                }
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func result(_ enlarged: CGImage) -> some View {
        HStack(spacing: 12) {
            Picker("Show", selection: $model.showsOriginal) {
                Text("Enlarged").tag(false)
                Text("Original").tag(true)
            }
            .pickerStyle(.segmented).labelsHidden().fixedSize()
            Toggle("Zoom in", isOn: $showsPixels).toggleStyle(.checkbox)
            Text(verbatim: "\(enlarged.width) × \(enlarged.height)").font(.caption).foregroundStyle(.secondary)
            Spacer()
            Button(model.isPreparingSave ? "Preparing…" : "Save PNG…") { model.prepareSave() }
                .disabled(model.isPreparingSave)
                .fileExporter(isPresented: Binding(get: { model.document != nil }, set: { if !$0 { model.finishSaving() } }),
                              document: model.document, contentType: .png, defaultFilename: model.savedName) {
                    model.finishSaving($0)
                }
            AskInChatButton { .image(enlarged, name: "enlarged") }
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Enlarge") { model.start() }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}
