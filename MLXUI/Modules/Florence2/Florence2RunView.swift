import SwiftUI
import UniformTypeIdentifiers

/// Choose or drop a photo, find the things in it, see a box around each, and copy the list.
struct Florence2RunView: View {
    @Environment(\.dismiss) private var dismiss
    let entry: ModelEntry
    let stage: any PipelineStage
    @State var model = Florence2RunModel()
    @State private var showImporter = false
    @State private var isDropTargeted = false

    static let colors: [Color] = [.red, .blue, .green, .orange, .purple, .pink, .teal, .yellow, .indigo, .mint, .brown, .cyan]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            Divider()
            HStack {
                Button("Choose Photo…") { showImporter = true }.disabled(model.isRunning || model.isReading)
                Text(model.name ?? "No photo selected (or drop one here)")
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Text("Finds everyday things such as people, animals, vehicles, furniture and food, and names them in English. In a crowded photo it can miss some.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.isRunning { ProgressView("Looking at the photo…").controlSize(.small) }
            if let error = model.errorText { RunErrorBar(message: error) }
            if let photo = model.photo {
                HStack(alignment: .top, spacing: 12) {
                    picture(photo)
                    if let objects = model.objects { list(objects) }
                }
            }
            if let objects = model.objects, !objects.isEmpty {
                HStack {
                    Spacer()
                    Button("Copy as CSV") { TextClipboard.copy(DetectedObjects.csv(objects)) }
                    AskInChatButton { .text(DetectedObjects.csv(objects), name: "objects") }
                }
            }
            Spacer(minLength: 0)
            footer
        }
        .padding(18)
        .frame(width: 760, height: 640)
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
            Image(systemName: ModelType.detection.sfSymbol).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Lists the things in a photo and where they are").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Text(entry.license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func picture(_ photo: CGImage) -> some View {
        Image(photo, scale: 1, label: Text("Photo"))
            .resizable().interpolation(.medium)
            .aspectRatio(contentMode: .fit)
            .overlay {
                GeometryReader { space in
                    let scale = space.size.width / CGFloat(photo.width)
                    ForEach(Array((model.objects ?? []).enumerated()), id: \.offset) { index, object in
                        Rectangle()
                            .strokeBorder(color(index), lineWidth: 2)
                            .frame(width: CGFloat(object.right - object.left) * scale, height: CGFloat(object.bottom - object.top) * scale)
                            .overlay(alignment: .topLeading) { number(index) }
                            .offset(x: CGFloat(object.left) * scale, y: CGFloat(object.top) * scale)
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .frame(maxWidth: .infinity, maxHeight: 380, alignment: .topLeading)
    }

    @ViewBuilder
    private func list(_ objects: [DetectedObject]) -> some View {
        if objects.isEmpty {
            Text("Nothing was found in this photo.").font(.callout).foregroundStyle(.secondary).frame(width: 210, alignment: .leading)
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(Array(objects.enumerated()), id: \.offset) { index, object in
                        HStack(spacing: 6) {
                            number(index)
                            Text(object.label).font(.callout).textSelection(.enabled)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 210).frame(maxHeight: 380)
        }
    }

    private func color(_ index: Int) -> Color { Self.colors[index % Self.colors.count] }

    private func number(_ index: Int) -> some View {
        Text("\(index + 1)").font(.caption2.bold().monospacedDigit()).foregroundStyle(.white).fixedSize()
            .padding(.horizontal, 4).padding(.vertical, 1)
            .background(.black.opacity(0.55)).background(color(index))
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Find Objects") { model.start(stage: stage) }
                    .keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }
}
