import CoreGraphics
import Foundation
import SwiftUI
import UniformTypeIdentifiers

/// The JSON handed to `fileExporter`.
nonisolated struct NuExtractJSONDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.json]
    var text: String
    init(text: String) { self.text = text }
    init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents, let text = String(data: data, encoding: .utf8) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        self.text = text
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: Data(text.utf8))
    }
}

/// The Extract screen's state: a page image or pasted text, a JSON template, optional instructions, and one run.
@MainActor @Observable
final class NuExtractRunModel {

    enum Source: String, CaseIterable, Identifiable {
        case image = "Image"
        case text = "Text"
        var id: String { rawValue }
    }

    /// The invoice example the screen starts with.
    nonisolated static let exampleTemplate = """
    {
      "invoice_number": "verbatim-string",
      "invoice_date": "date",
      "due_date": "date",
      "seller": {"name": "verbatim-string", "address": "verbatim-string"},
      "buyer": {"name": "verbatim-string", "address": "verbatim-string"},
      "currency": "currency",
      "subtotal": "number",
      "tax": "number",
      "total": "number",
      "line_items": [
        {"description": "verbatim-string", "quantity": "number", "unit_price": "number", "amount": "number"}
      ]
    }
    """

    var source: Source = .image
    var text = ""
    var template = exampleTemplate
    var instructions = ""
    private(set) var page: CGImage?
    private(set) var pageName: String?
    private(set) var result: String?
    private(set) var errorText: String?
    private(set) var didStop = false
    private(set) var isRunning = false

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var loading: Task<Void, Never>?
    /// The run the screen is waiting for. A stopped run can finish after the next one started and must not touch its state.
    @ObservationIgnored private var currentRun: UUID?

    var hasInput: Bool {
        switch source {
        case .image: page != nil
        case .text: !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }
    var canRun: Bool { hasInput && !isRunning }

    func choose(_ url: URL) {
        guard !isRunning else { return }
        source = .image
        clearResult()
        page = nil
        pageName = url.lastPathComponent
        loading?.cancel()
        loading = Task {
            do {
                let loaded = try await Self.loadPage(url)
                guard !Task.isCancelled else { return }
                page = loaded
            } catch {
                guard !Task.isCancelled else { return }
                pageName = nil
                errorText = MLXErrorGuard.sentence(for: error)
            }
        }
    }

    /// Checks the template, then runs the stage `makeStage` builds for it. A refused template builds nothing.
    func start(makeStage: (StageConfig) -> any PipelineStage) {
        guard canRun else { return }
        clearResult()
        let input: Media
        switch source {
        case .image:
            guard let page else { return }
            input = .image(ImageMedia(cgImage: page))
        case .text:
            input = .text(text)
        }
        do {
            try NuExtractJSON.validateTemplate(template)
        } catch {
            errorText = MLXErrorGuard.sentence(for: error)
            return
        }
        let notes = instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        let stage = makeStage(StageConfig(extractionTemplate: template, extractionInstructions: notes.isEmpty ? nil : notes))
        isRunning = true
        let run = UUID()
        currentRun = run
        task = Task {
            do {
                let output = try await MLXErrorGuard.guardedRun { try await Self.runStageOffMain(stage, input) }
                guard currentRun == run else { return }
                guard case .text(let json) = output else {
                    throw StageError.kindMismatch(expected: .text, got: output.kind)
                }
                result = json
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

    var document: NuExtractJSONDocument? { result.map { NuExtractJSONDocument(text: $0) } }

    var exportName: String {
        guard source == .image, let pageName else { return "extracted.json" }
        return (pageName as NSString).deletingPathExtension + ".json"
    }

    func finishExport(_ outcome: Result<URL, any Error>) {
        if case .failure = outcome { errorText = "The JSON couldn't be saved there. Pick another folder and try again." }
    }

    func copyResult() {
        guard let result else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(result, forType: .string)
    }

    private func clearResult() {
        result = nil
        errorText = nil
        didStop = false
    }

    @concurrent nonisolated private static func loadPage(_ url: URL) async throws -> CGImage {
        try NuExtractPage.load(contentsOf: url)
    }

    /// Off the main actor, so the window keeps drawing while the model works.
    @concurrent nonisolated private static func runStageOffMain(_ stage: any PipelineStage, _ input: Media) async throws -> Media {
        try await stage.run(input) { _ in }
    }
}
