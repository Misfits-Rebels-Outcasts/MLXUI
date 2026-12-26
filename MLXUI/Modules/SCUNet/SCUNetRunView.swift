import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a photo, take the noise out, compare the two, and save the result as a PNG.
struct SCUNetRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = SCUNetRunModel()
    @State private var showImporter = false
    @State private var isDropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Photo…") { showImporter = true }.disabled(model.isRunning || model.isReading)
                Text(model.name ?? "No photo selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Text("For photos where you can see grain and specks. A photo with little noise comes out softer. It doesn’t sharpen a blurred photo.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning {
                ProgressView("Removing noise…", value: model.progress)
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let photo = model.photo {
                HStack(alignment: .top, spacing: 12) {
                    panel("Photo", photo)
                    panel("Without noise", model.cleaned)
                }
            }
            if model.cleaned != nil {
                HStack {
                    Spacer()
                    Button("Save PNG…") { model.prepareSave() }.disabled(model.isPreparingSave)
                        .fileExporter(isPresented: Binding(get: { model.document != nil }, set: { if !$0 { model.finishSaving() } }),
                                      document: model.document, contentType: .png, defaultFilename: model.savedName) {
                            model.finishSaving($0)
                        }
                    AskInChatButton { model.cleaned.map { .image($0, name: "without-noise") } }
                }
            }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 760, height: 620)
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
            Image(systemName: ModelType.denoise.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Takes the noise out of a photo").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func panel(_ title: String, _ image: CGImage?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            ZStack {
                RoundedRectangle(cornerRadius: 8).fill(.quaternary.opacity(0.35))
                if let image {
                    Image(image, scale: 1, label: Text(title))
                        .resizable().interpolation(.medium)
                        .aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
            }
            .frame(maxWidth: .infinity, minHeight: 260, maxHeight: 340)
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Remove Noise") { model.start(stage: stage) }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}
