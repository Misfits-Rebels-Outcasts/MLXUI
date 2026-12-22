import SwiftUI
import UniformTypeIdentifiers

/// `ModelUI` for NuExtract3: the Extract screen.
struct NuExtractUI: ModelUI {
    func claim(_ model: ModelEntry) -> ClaimScore { NuExtractSDK().claim(model) }

    @MainActor func makeRunView(for model: ModelEntry, stage: any PipelineStage) -> AnyView {
        AnyView(NuExtractRunView(entry: model, handedStage: stage))
    }
}

/// Choose a page image or paste text, edit the JSON template, run, read the JSON. The view binds to ``NuExtractRunModel``.
struct NuExtractRunView: View {
    @Environment(\.dismiss) private var dismiss

    let entry: ModelEntry
    /// The stage the Run sheet handed over; each run gets its own stage with this run's template.
    let handedStage: any PipelineStage

    @State private var model: NuExtractRunModel
    @State private var importing = false
    @State private var exporting = false
    @State private var isDropTargeted = false

    /// `model` is injectable so a test can host a finished run without weights.
    @MainActor init(entry: ModelEntry, handedStage: any PipelineStage, model: NuExtractRunModel? = nil) {
        self.entry = entry
        self.handedStage = handedStage
        _model = State(initialValue: model ?? NuExtractRunModel())
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            Divider()
            HStack(alignment: .top, spacing: 16) {
                VStack(alignment: .leading, spacing: 10) {
                    documentSection
                    instructionsSection
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                VStack(alignment: .leading, spacing: 10) {
                    templateSection
                    resultSection
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            }
            if model.isRunning { runningRow }
            if let error = model.errorText { RunErrorBar(message: error) }
            footer
        }
        .padding(18)
        .frame(width: 900, height: 700)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.image]) { selection in
            if case .success(let url) = selection { model.choose(url) }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !model.isRunning, let url = urls.first else { return false }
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
        .onDisappear { model.teardown() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "list.bullet.rectangle").foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(entry.displayName).font(.headline)
                Text("Turn a document into fields: give it a page image or text and a template, and read the JSON it fills in.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
    }

    private var documentSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Document").font(.callout.weight(.medium))
                Picker("Document", selection: $model.source) {
                    ForEach(NuExtractRunModel.Source.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 140)
                Spacer()
                if model.source == .image { Button("Choose Image…") { importing = true } }
            }
            .disabled(model.isRunning)
            switch model.source {
            case .image:
                ZStack {
                    RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.35))
                    if let page = model.page {
                        Image(decorative: page, scale: 1).resizable().interpolation(.medium).scaledToFit().padding(4)
                    } else {
                        Text("Choose a page image, or drop one here.").font(.callout).foregroundStyle(.secondary)
                    }
                }
                Text(model.pageName ?? "One page at a time.")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            case .text:
                editor($model.text, label: "Document text")
            }
        }
    }

    private var instructionsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Instructions (optional)").font(.callout.weight(.medium))
            TextField("Dates as year-month-day", text: $model.instructions, axis: .vertical)
                .lineLimit(2...3)
                .textFieldStyle(.roundedBorder)
                .disabled(model.isRunning)
        }
    }

    private var templateSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Template").font(.callout.weight(.medium))
                Spacer()
                Button("Invoice Example") { model.template = NuExtractRunModel.exampleTemplate }
                    .disabled(model.isRunning || model.template == NuExtractRunModel.exampleTemplate)
            }
            editor($model.template, label: "Template", monospaced: true)
            Text("JSON. Each value is the kind of answer you want: verbatim-string copies the text as printed; string, integer, number, date and currency also work.")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func editor(_ text: Binding<String>, label: String, monospaced: Bool = false) -> some View {
        TextEditor(text: text)
            .font(monospaced ? .system(.callout, design: .monospaced) : .body)
            .plainCatTextInput()   // no smart quotes: they would break the JSON
            .overlay {
                RoundedRectangle(cornerRadius: 6).strokeBorder(.secondary.opacity(0.35)).allowsHitTesting(false)
            }
            .disabled(model.isRunning)
            .accessibilityLabel(label)
    }

    private var resultSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Result").font(.callout.weight(.medium))
                Spacer()
                Button("Copy") { model.copyResult() }.disabled(model.result == nil)
                Button("Export…") { exporting = true }.disabled(model.result == nil)
                    .fileExporter(isPresented: $exporting, document: model.document, contentType: .json,
                                  defaultFilename: model.exportName) { model.finishExport($0) }
            }
            ScrollView {
                Text(model.result ?? (model.didStop ? "Stopped." : "The filled-in JSON appears here."))
                    .font(model.result == nil ? .callout : .system(.callout, design: .monospaced))
                    .foregroundStyle(model.result == nil ? .secondary : .primary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
            }
            .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    private var runningRow: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            Text("Reading the document…").font(.callout).foregroundStyle(.secondary)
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
                if let address = entry.licenseUrl, let url = URL(string: address) {
                    Link("Read the license", destination: url).font(.caption)
                }
            }
            Text("Check the values against the document before you rely on them.").font(.caption).foregroundStyle(.secondary)
            Spacer()
            Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            Button("Run") { run() }.keyboardShortcut(.defaultAction).disabled(!model.canRun)
        }
    }

    private func run() {
        let entry = self.entry
        model.start { config in
            LeasingStage.perRun(handedStage, config: config) { config in
                NuExtractStage(modelDirectory: NuExtractEngine.modelDirectory(for: entry.id), id: entry.id,
                               name: entry.displayName, template: config.extractionTemplate,
                               instructions: config.extractionInstructions)
            }
        }
    }
}
