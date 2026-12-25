import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a photo, cut the subject out, and save it as a PNG with a see-through background.
struct BiRefNetRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = BiRefNetRunModel()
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
            Text("It finds the subject by itself. For one thing among several, use SAM3 and click it.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Removing the background…").font(.callout).foregroundStyle(.secondary)
                }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let photo = model.photo {
                HStack(alignment: .top, spacing: 12) {
                    panel("Photo", photo)
                    panel("Cut out", model.cutOut)
                }
            }
            if model.cutOut != nil {
                HStack {
                    Spacer()
                    Button("Save PNG…") { model.prepareSave() }
                        .fileExporter(isPresented: Binding(get: { model.document != nil }, set: { if !$0 { model.finishSaving() } }),
                                      document: model.document, contentType: .png, defaultFilename: model.savedName) {
                            model.finishSaving($0)
                        }
                    AskInChatButton { model.cutOut.map { .image($0, name: "cut-out") } }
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
            Image(systemName: ModelType.matte.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Cuts the subject out of a photo").font(.caption).foregroundStyle(.secondary)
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
                        .background { Checkerboard() }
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
                Button("Remove Background") { model.start(stage: stage) }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}

/// The usual pattern for "nothing here", so white subjects still show.
private struct Checkerboard: View {
    var body: some View {
        Canvas { context, size in
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.white))
            let side = 10.0
            for row in 0 ... Int(size.height / side) {
                for column in 0 ... Int(size.width / side) where (row + column).isMultiple(of: 2) {
                    context.fill(Path(CGRect(x: Double(column) * side, y: Double(row) * side, width: side, height: side)),
                                 with: .color(.gray.opacity(0.35)))
                }
            }
        }
        .accessibilityHidden(true)
    }
}
