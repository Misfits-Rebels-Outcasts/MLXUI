import CoreGraphics
import Foundation
import SwiftUI
import UniformTypeIdentifiers

/// The cut-out handed to `fileExporter`.
nonisolated struct CutOutDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.png]
    var data: Data
    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents else { throw CocoaError(.fileReadCorruptFile) }
        self.data = data
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: data) }
}

@MainActor
@Observable
final class BiRefNetRunModel {
    private(set) var photo: CGImage?
    private(set) var name: String?
    private(set) var cutOut: CGImage?
    private(set) var isReading = false
    private(set) var isRunning = false
    private(set) var errorText: String?
    /// Waiting for a place to be saved.
    private(set) var document: CutOutDocument?

    @ObservationIgnored private var task: Task<Void, Never>?

    var canRun: Bool { photo != nil && !isRunning && !isReading }

    var savedName: String {
        let base = name.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent } ?? ""
        return (base.isEmpty ? "photo" : base) + " cut out"
    }

    @discardableResult
    func choose(_ url: URL) -> Task<Void, Never>? {
        guard !isRunning, !isReading else { return nil }
        isReading = true
        photo = nil
        cutOut = nil
        errorText = nil
        name = url.lastPathComponent
        let task = Task {
            do {
                photo = try await Self.read(url)
            } catch {
                errorText = BiRefNetError.unreadable.localizedDescription
            }
            isReading = false
        }
        self.task = task
        return task
    }

    /// Upright, and no more than 8,192 pixels on the longer side.
    @concurrent
    private nonisolated static func read(_ url: URL) async throws -> CGImage {
        let hasAccess = url.startAccessingSecurityScopedResource()
        defer { if hasAccess { url.stopAccessingSecurityScopedResource() } }
        return try TripoSplatImage.readImage(url)
    }

    @discardableResult
    func start(stage: any PipelineStage) -> Task<Void, Never>? {
        guard canRun, let photo else { return nil }
        isRunning = true
        cutOut = nil
        errorText = nil
        let task = Task {
            do {
                let output = try await stage.run(.image(ImageMedia(cgImage: photo))) { _ in }
                try Task.checkCancellation()
                guard case let .image(media) = output else { throw StageError.kindMismatch(expected: .image, got: output.kind) }
                cutOut = media.cgImage
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    func prepareSave() {
        guard let data = cutOut.flatMap(PNGEncoder.pngData(from:)) else { return }
        document = CutOutDocument(data: data)
    }

    func finishSaving(_ result: Result<URL, any Error>? = nil) {
        if case .failure(let error)? = result { errorText = "Saving failed: \(error.localizedDescription)" }
        document = nil
    }
}
