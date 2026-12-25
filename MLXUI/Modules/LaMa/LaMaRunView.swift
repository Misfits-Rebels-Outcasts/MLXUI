import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a photo, paint over what should go, erase it, and save the result. Each erase works on the one before.
struct LaMaRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    @State var model: LaMaRunModel
    @State private var showImporter = false
    @State private var isDropTargeted = false
    @State private var pointer: CGPoint?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Photo…") { showImporter = true }.disabled(model.isRunning || model.isReading)
                Text(model.name ?? "No photo selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                Spacer()
                Slider(value: $model.brush, in: 0.01 ... 0.2) { Text("Brush") }
                    .frame(width: 200).disabled(!model.canPaint)
            }
            Text("Paint over the whole object and its shadow, then choose Erase. One object at a time works best.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning { ProgressView("Erasing…", value: model.progress) }
            if let error = model.errorText { RunErrorBar(message: error) }
            canvas
            if model.photo != nil { tools }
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
            Image(systemName: ModelType.inpaint.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Removes what you paint over from a photo").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private var canvas: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 8).fill(.quaternary.opacity(0.35))
            if let shown = model.shown {
                Image(shown, scale: 1, label: Text(model.showsOriginal ? "Original" : "Photo"))
                    .resizable().interpolation(.medium)
                    .overlay { if !model.showsOriginal { paint(shown) } }
                    .aspectRatio(CGFloat(shown.width) / CGFloat(shown.height), contentMode: .fit)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func paint(_ photo: CGImage) -> some View {
        GeometryReader { space in
            let scale = space.size.width / CGFloat(photo.width)
            Canvas { context, _ in
                context.opacity = 0.5
                // One layer, so strokes that cross don't get darker.
                context.drawLayer { layer in
                    layer.scaleBy(x: scale, y: scale)
                    for stroke in model.strokes {
                        layer.stroke(stroke.path, with: .color(.red), style: StrokeStyle(lineWidth: stroke.width, lineCap: .round, lineJoin: .round))
                    }
                }
                if let pointer, model.canPaint {
                    let size = max(4 * scale, model.brush * max(space.size.width, space.size.height))
                    let ring = Path(ellipseIn: CGRect(x: pointer.x - size / 2, y: pointer.y - size / 2, width: size, height: size))
                    context.stroke(ring, with: .color(.white), lineWidth: 3)
                    context.stroke(ring, with: .color(.black), lineWidth: 1)
                }
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged {
                    pointer = $0.location
                    model.paint(at: CGPoint(x: $0.location.x / scale, y: $0.location.y / scale))
                }
                .onEnded { _ in model.liftBrush() })
            .onContinuousHover { phase in
                if case let .active(location) = phase { pointer = location } else { pointer = nil }
            }
            .accessibilityLabel("Painting area")
        }
    }

    private var tools: some View {
        HStack(spacing: 12) {
            Button("Undo") { model.undo() }.keyboardShortcut("z").disabled(!model.canUndo)
            Toggle("Show original", isOn: $model.showsOriginal).toggleStyle(.checkbox).disabled(!model.isChanged || model.isRunning)
            Spacer()
            Button(model.isPreparingSave ? "Preparing…" : "Save PNG…") { model.prepareSave() }
                .disabled(!model.isChanged || model.isPreparingSave || model.isRunning)
                .fileExporter(isPresented: Binding(get: { model.document != nil }, set: { if !$0 { model.finishSaving() } }),
                              document: model.document, contentType: .png, defaultFilename: model.savedName) {
                    model.finishSaving($0)
                }
            if model.isChanged, let photo = model.photo { AskInChatButton { .image(photo, name: "erased") } }
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Erase") { model.start() }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}
