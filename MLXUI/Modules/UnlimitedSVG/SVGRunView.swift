import SwiftUI
import UniformTypeIdentifiers
import WebKit

/// Draws an SVG file. It is shown as a picture inside an empty page, which by the web's own rules runs no scripts and loads no other files; the
/// page's policy and settings forbid both as well.
struct SVGPicture: NSViewRepresentable {
    let svg: String

    static func makeView() -> WKWebView {
        let settings = WKWebViewConfiguration()
        settings.websiteDataStore = .nonPersistent()
        settings.defaultWebpagePreferences.allowsContentJavaScript = false
        return WKWebView(frame: .zero, configuration: settings)
    }

    static func page(_ svg: String) -> String {
        """
        <!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
        <style>html,body{margin:0;height:100%;background:#fff}img{width:100%;height:100%;object-fit:contain;display:block}</style>
        <img src="data:image/svg+xml;base64,\(Data(svg.utf8).base64EncodedString())">
        """
    }

    func makeCoordinator() -> Coordinator { Coordinator() }
    func makeNSView(context: Context) -> WKWebView { Self.makeView() }

    func updateNSView(_ view: WKWebView, context: Context) {
        guard context.coordinator.shown != svg else { return }
        context.coordinator.shown = svg
        view.loadHTMLString(Self.page(svg), baseURL: nil)
    }

    final class Coordinator { var shown: String? }
}

/// Choose or drop a picture, redraw it, compare the two side by side and save the SVG file.
struct SVGRunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    @State var model: SVGRunModel
    @State private var showImporter = false
    @State private var isDropTargeted = false
    @State private var isSaving = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Picture…") { showImporter = true }.disabled(model.isRunning || model.isReading)
                Text(model.name ?? "No picture selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                Spacer()
                Picker("Picture", selection: $model.kind) {
                    ForEach(SVGRunModel.Picture.allCases) { Text($0.rawValue).tag($0) }
                }
                .fixedSize().disabled(model.isRunning)
            }
            Text("Best with logos, icons, charts and diagrams. It redraws the picture, so check words and small details against the original.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning {
                // How long the drawing gets isn't known before it ends, so this counts and doesn't fill a bar.
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(model.progress == 0 ? "Looking at the picture…" : "Drawing… \(Int(model.progress * Double(SVGEngine.maxTokens))) steps so far")
                        .font(.callout).monospacedDigit()
                }
            }
            if let error = model.errorText { RunErrorBar(message: error) }
            HStack(spacing: 12) {
                pane("Original") {
                    if let photo = model.photo { Image(photo, scale: 1, label: Text("Original")).resizable().aspectRatio(contentMode: .fit) }
                }
                pane("SVG") { if let svg = model.svg { SVGPicture(svg: svg).accessibilityLabel("The redrawn picture") } }
            }
            footer
        }
        .padding(18)
        .frame(width: 860, height: 640)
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
            Image(systemName: ModelType.vectorize.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Redraws a picture as an SVG file you can edit and resize").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func pane(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            ZStack {
                RoundedRectangle(cornerRadius: 8).fill(.quaternary.opacity(0.35))
                content()
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if let svg = model.svg {
                Button("Save SVG…") { isSaving = true }
                    .fileExporter(isPresented: $isSaving, document: SVGDocument(text: svg), contentType: .svg, defaultFilename: model.savedName) { model.saved($0) }
            }
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Redraw as SVG") { model.start() }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}
