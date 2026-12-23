import CoreGraphics
import SwiftUI
import UniformTypeIdentifiers

/// The screen's state: one picture, one goal, one suggested step.
@MainActor @Observable
final class FaraRunModel {
    /// Changing the goal clears the step: it no longer answers what the box says.
    var goal = "" { didSet { if goal != oldValue { clearResult() } } }
    private(set) var picture: CGImage?
    private(set) var pictureName: String?
    private(set) var step: FaraStep?
    private(set) var errorText: String?
    private(set) var didStop = false
    private(set) var isRunning = false

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var loading: Task<Void, Never>?
    /// A stopped run can finish after the next one started and must not touch its state.
    @ObservationIgnored private var currentRun: UUID?

    var canRun: Bool { picture != nil && !isRunning && !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    func choose(_ url: URL) {
        guard !isRunning else { return }
        clearResult()
        picture = nil
        pictureName = url.lastPathComponent
        loading?.cancel()
        loading = Task {
            do {
                let loaded = try await Self.load(url)
                guard !Task.isCancelled else { return }
                picture = loaded
            } catch {
                guard !Task.isCancelled else { return }
                pictureName = nil
                errorText = MLXErrorGuard.sentence(for: error)
            }
        }
    }

    func start(makeStage: (StageConfig) -> any PipelineStage) {
        guard canRun, let picture else { return }
        clearResult()
        let stage = makeStage(StageConfig(prompt: goal))
        let run = UUID()
        currentRun = run
        isRunning = true
        task = Task {
            do {
                let output = try await MLXErrorGuard.guardedRun { try await Self.runOffMain(stage, .image(ImageMedia(cgImage: picture))) }
                guard currentRun == run else { return }
                guard case .text(let reply) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                step = try FaraStep(reply: reply)
            } catch {
                guard currentRun == run else { return }
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
            currentRun = nil
        }
    }

    func stop() {
        guard isRunning else { return }
        task?.cancel()
        currentRun = nil
        isRunning = false
        didStop = true
    }

    func teardown() {
        loading?.cancel()
        stop()
    }

    /// Wait for whatever is in flight (tests).
    func settle() async {
        await loading?.value
        await task?.value
    }

    private func clearResult() {
        step = nil
        errorText = nil
        didStop = false
    }

    @concurrent nonisolated private static func load(_ url: URL) async throws -> CGImage {
        try NuExtractPage.load(contentsOf: url)
    }

    @concurrent nonisolated private static func runOffMain(_ stage: any PipelineStage, _ input: Media) async throws -> Media {
        try await stage.run(input) { _ in }
    }
}

/// Two ways to use Fara1.5. Screenshot: choose a picture, say the goal, see the next step marked, and nothing is clicked. Browse: see
/// `FaraBrowseView`.
struct FaraRunView: View {
    @Environment(\.dismiss) private var dismiss

    let entry: ModelEntry
    let handedStage: any PipelineStage

    @State private var model: FaraRunModel
    @State private var importing = false
    @State private var isDropTargeted = false
    @State private var mode = Mode.screenshot
    @State private var browse: FaraBrowseModel

    enum Mode: String, CaseIterable { case screenshot = "Screenshot", browse = "Browse" }

    /// `model` is injectable so a test can host a finished run without weights.
    @MainActor init(entry: ModelEntry, handedStage: any PipelineStage, model: FaraRunModel? = nil, browse: FaraBrowseModel? = nil) {
        self.entry = entry
        self.handedStage = handedStage
        _model = State(initialValue: model ?? FaraRunModel())
        _browse = State(initialValue: browse ?? FaraBrowseModel())
        _mode = State(initialValue: browse == nil ? .screenshot : .browse)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(entry.displayName).font(.headline)
                    Text(mode == .screenshot
                         ? "Give it a screenshot of a web page and a goal, and it marks the next step. It only suggests: nothing is clicked or typed."
                         : "It browses in this window, only on the sites you list, and asks before a step that could submit, buy or send something.")
                        .font(.caption).foregroundStyle(.secondary)
                    if mode == .browse, let address = browse.browser.address {
                        Text(address.absoluteString).font(.caption.monospaced()).lineLimit(1).truncationMode(.middle).help(address.absoluteString)
                    }
                }
                Spacer()
                Picker("Mode", selection: $mode) { ForEach(Mode.allCases, id: \.self) { Text($0.rawValue) } }
                    .pickerStyle(.segmented).labelsHidden().fixedSize().disabled(model.isRunning || browse.isRunning)
            }
            if mode == .browse {
                FaraBrowseView(modelID: entry.id, model: browse)
            } else {
                Divider()
                pictureSection
                goalSection
                if let step = model.step { stepSection(step) }
                if model.isRunning { runningRow }
                if model.didStop { Text("Stopped.").font(.callout).foregroundStyle(.secondary) }
                if let error = model.errorText { RunErrorBar(message: error) }
            }
            footer
        }
        .padding(18)
        .frame(width: 900, height: 760)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.image]) { selection in
            if case .success(let url) = selection { model.choose(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard mode == .screenshot, !model.isRunning, let url = urls.first else { return false }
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
        .onDisappear {
            model.teardown()
            browse.teardown()
        }
    }

    private var pictureSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Screenshot").font(.callout.weight(.medium))
                Text(model.pictureName ?? "").font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                Spacer()
                Button("Choose Image…") { importing = true }.disabled(model.isRunning)
            }
            ZStack {
                RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.35))
                if let picture = model.picture {
                    Image(decorative: picture, scale: 1).resizable().interpolation(.medium).scaledToFit()
                        .overlay {
                            if let point = model.step?.point {
                                GeometryReader { area in
                                    FaraMarker().position(x: area.size.width * point.x, y: area.size.height * point.y)
                                }
                            }
                        }
                        .padding(4)
                } else {
                    Text("Choose a screenshot of a web page, or drop one here.").font(.callout).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var goalSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Goal").font(.callout.weight(.medium))
            TextField("Find a one-way train from Berlin to Paris on Friday", text: $model.goal, axis: .vertical)
                .lineLimit(1...3)
                .textFieldStyle(.roundedBorder)
                .disabled(model.isRunning)
        }
    }

    private func stepSection(_ step: FaraStep) -> some View {
        HStack(alignment: .top, spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                Text(step.title).font(.headline)
                if let detail = step.detail { Text(detail).font(.body) }
                if !step.thoughts.isEmpty {
                    ScrollView { Text(step.thoughts).font(.caption).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading) }
                        .frame(maxHeight: 70)
                }
            }
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
            Button("Copy") { TextClipboard.copy(step.plainText) }
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
        .fixedSize(horizontal: false, vertical: true)
    }

    private var runningRow: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            Text("Looking at the page…").font(.callout).foregroundStyle(.secondary)
            Spacer()
            Button("Stop") { model.stop() }
        }
        .padding(8)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }

    private var footer: some View {
        HStack {
            if let license = entry.license {
                Text("License: \(DataNormalizer.normalizeLicense(license))").font(.caption).foregroundStyle(.secondary)
            }
            Text(mode == .screenshot ? "Text on a page can mislead it, so check a step before you follow it."
                                     : "A page can mislead it or act on its own, so watch it work. Don't use it for anything you can't undo.")
                .font(.caption).foregroundStyle(.secondary)
            Spacer()
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            if mode == .screenshot {
                Button("Show Next Step") { run() }.keyboardShortcut(.defaultAction).disabled(!model.canRun)
            }
        }
    }

    private func run() {
        let entry = self.entry
        model.start { config in
            LeasingStage.perRun(handedStage, config: config) { FaraStage(modelID: entry.id, goal: $0.prompt) }
        }
    }
}
