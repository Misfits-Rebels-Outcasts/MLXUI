import SwiftUI
import UniformTypeIdentifiers

/// Run screen for Qwen3-VL-Reranker: a query, passages and images in; one ranked list out.
struct Qwen3VLRerankRunView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.servedLoadConfirmer) private var confirmer

    let modelDisplayName: String
    let license: String?
    let modelID: String

    @State private var model = Qwen3VLRerankRunModel()
    @State private var showImporter = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                header
                Divider()
                VStack(alignment: .leading, spacing: 4) {
                    Text("Question or search").font(.subheadline.bold())
                    TextField("What are you looking for?", text: $model.query)
                        .textFieldStyle(.roundedBorder)
                        .accessibilityLabel("Question or search")
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Passages, one per line").font(.subheadline.bold())
                    TextEditor(text: $model.passages)
                        .font(.body).frame(minHeight: 110)
                        .padding(6)
                        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
                        .accessibilityLabel("Passages, one per line")
                }
                images
                if model.isRunning {
                    ProgressView(value: model.progress) { Text("Ranking…").font(.caption) }
                }
                if let note = model.note { Text(note).font(.caption).foregroundStyle(.secondary) }
                if let error = model.errorText { RunErrorBar(message: error) }
                if !model.ranked.isEmpty { results }
                Text("Scores run from 0% (not relevant) to 100% (relevant). Compare them within one search only.")
                    .font(.caption).foregroundStyle(.secondary)
                Text(license ?? "License: see model page").font(.caption).foregroundStyle(.secondary)
            }
            .padding(18)
        }
        .frame(width: 580, height: 660)
        .safeAreaInset(edge: .bottom) { footer.padding(18).background(.regularMaterial) }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.image], allowsMultipleSelection: true) { result in
            if case .success(let urls) = result { Task { await model.addImages(urls) } }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning else { return false }
            Task { await model.addImages(urls) }
            return true
        }
        .onDisappear { model.stop() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "arrow.up.arrow.down.square").foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(modelDisplayName).font(.headline)
                Text("Ranks text and images by how well they answer").font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
    }

    private var images: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Images").font(.subheadline.bold())
                Spacer()
                if !model.images.isEmpty {
                    Button("Clear") { model.clearImages() }.disabled(model.isRunning)
                }
                Button("Add Images…") { showImporter = true }.disabled(model.isRunning)
            }
            if model.images.isEmpty {
                Text("Add images, or drop them here.").font(.caption).foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal) {
                    HStack(spacing: 6) {
                        ForEach(model.images) { image in
                            thumbnail(image.thumbnail, size: 56)
                                .help(image.url.lastPathComponent)
                                .accessibilityLabel(image.url.lastPathComponent)
                        }
                    }
                }
            }
        }
    }

    private var results: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(model.ranked.enumerated()), id: \.element.id) { index, result in
                HStack(spacing: 10) {
                    Text("\(index + 1)").font(.callout.monospacedDigit()).foregroundStyle(.secondary).frame(width: 22)
                    switch result.item {
                    case .passage(_, let text):
                        Text(text).lineLimit(3).textSelection(.enabled)
                    case .image(let image):
                        thumbnail(image.thumbnail, size: 44)
                        Text(image.url.lastPathComponent).lineLimit(1).truncationMode(.middle)
                    }
                    Spacer()
                    Text(result.score.formatted(.percent.precision(.fractionLength(1))))
                        .font(.callout.monospacedDigit())
                }
                .accessibilityElement(children: .combine)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }

    private func thumbnail(_ image: CGImage, size: CGFloat) -> some View {
        Image(decorative: image, scale: 1)
            .resizable().scaledToFill()
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: 5))
    }

    private var footer: some View {
        HStack {
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Spacer()
            if model.isRunning {
                Button("Stop") { model.stop() }
            } else {
                Button("Rank") {
                    model.rank(directory: ModelStore.shared.directory(forModelID: modelID),
                               confirmer: confirmer, displayName: modelDisplayName)
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!model.canRank)
            }
        }
    }
}

/// Everything the Run screen does, without the view.
@MainActor
@Observable
final class Qwen3VLRerankRunModel {
    struct PickedImage: Identifiable {
        let url: URL
        let thumbnail: CGImage
        var id: URL { url }
    }

    enum Item {
        case passage(Int, String)
        case image(PickedImage)

        var id: String {
            switch self {
            case .passage(let index, _): "passage-\(index)"
            case .image(let image): image.url.absoluteString
            }
        }
    }

    struct Ranked: Identifiable {
        let item: Item
        let score: Double
        var id: String { item.id }
    }

    typealias Scorer = @Sendable (String, Qwen3VLRerankDocument, URL) async throws -> Double

    static let maxItems = 100

    var query = "How do I reset my password?" { didSet { if query != oldValue { clearResults() } } }
    var passages = """
    Open Settings, choose Account, then Reset password. We'll email you a link.
    Our office is open from 9 to 5, Monday to Friday.
    Passwords need at least 12 characters.
    """ { didSet { if passages != oldValue { clearResults() } } }
    private(set) var images: [PickedImage] = []
    private(set) var ranked: [Ranked] = []
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var note: String?
    private(set) var errorText: String?

    @ObservationIgnored private let scorer: Scorer
    @ObservationIgnored private let cache: Qwen3VLRerankEngineCache
    @ObservationIgnored private var task: Task<Void, Never>?

    init(cache: Qwen3VLRerankEngineCache = .shared, scorer: Scorer? = nil) {
        self.cache = cache
        self.scorer = scorer ?? { query, document, directory in
            try await cache.score(query: query, document: document, directory: directory, holder: .runWindow)
        }
    }

    var items: [Item] {
        let lines = passages.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return lines.enumerated().map { .passage($0.offset, $0.element) } + images.map { .image($0) }
    }

    var canRank: Bool {
        !isRunning && !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !items.isEmpty
    }

    func addImages(_ urls: [URL]) async {
        guard !isRunning else { return }
        clearResults()
        var unreadable = 0
        for url in urls where !images.contains(where: { $0.url == url }) {
            guard images.count < Self.maxItems else { break }
            if let thumbnail = await Self.thumbnail(url) {
                images.append(PickedImage(url: url, thumbnail: thumbnail))
            } else {
                unreadable += 1
            }
        }
        if unreadable > 0 { note = unreadable == 1 ? "1 file isn't a readable image." : "\(unreadable) files aren't readable images." }
    }

    func clearImages() {
        guard !isRunning else { return }
        images = []
        clearResults()
    }

    /// Scores every item, best first. Returns the running task so a test can wait for it.
    @discardableResult
    func rank(directory: URL, confirmer: ServedLoadConfirmer? = nil,
              displayName: String = Qwen3VLRerankCheckpoint.display) -> Task<Void, Never>? {
        guard canRank else { return nil }
        let items = items
        clearResults()
        guard items.count <= Self.maxItems else {
            errorText = "Rank up to \(Self.maxItems) items at a time. There are \(items.count) now."
            return nil
        }
        let query = query
        isRunning = true
        progress = 0
        let started = Task {
            defer { isRunning = false }
            var results: [Ranked] = []
            var skipped = 0
            do {
                if let refusal = RunAdmission.canLoadModel(surface: .runWindow) { throw refusal }
                if let confirmer {
                    let needed = await cache.bytesNeeded(directory: directory)
                    guard await confirmer.confirm(modelName: displayName, loadBytes: needed, requester: .runWindow) else { return }
                }
                for (index, item) in items.enumerated() {
                    try Task.checkCancellation()
                    if let document = await Self.document(for: item) {
                        let score = try await scorer(query, document, directory)
                        try Task.checkCancellation()
                        results.append(Ranked(item: item, score: score))
                    } else {
                        skipped += 1
                    }
                    progress = Double(index + 1) / Double(items.count)
                }
                // An edit during the run cleared the results; the scores no longer belong to what is on screen.
                guard self.query == query, self.items.map(\.id) == items.map(\.id) else { return }
                // `sorted` isn't guaranteed stable, so ties keep the order they were entered in explicitly.
                ranked = results.enumerated()
                    .sorted { ($0.element.score, $1.offset) > ($1.element.score, $0.offset) }.map(\.element)
                if skipped > 0 { note = skipped == 1 ? "1 image couldn't be read and was left out." : "\(skipped) images couldn't be read and were left out." }
            } catch is CancellationError {
            } catch {
                errorText = MLXErrorGuard.sentence(for: error)
            }
        }
        task = started
        return started
    }

    func stop() { task?.cancel() }

    private func clearResults() {
        ranked = []
        note = nil
        errorText = nil
    }

    @concurrent private static func document(for item: Item) async -> Qwen3VLRerankDocument? {
        switch item {
        case .passage(_, let text): .text(text)
        case .image(let image): ImageLoader.decodedCGImage(fromSecurityScoped: image.url).map { .image($0) }
        }
    }

    @concurrent private static func thumbnail(_ url: URL) async -> CGImage? {
        guard let image = ImageLoader.decodedCGImage(fromSecurityScoped: url) else { return nil }
        let scale = min(1, 128 / CGFloat(max(image.width, image.height, 1)))
        let width = max(1, Int(CGFloat(image.width) * scale)), height = max(1, Int(CGFloat(image.height) * scale))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        context.interpolationQuality = .medium
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()
    }
}
