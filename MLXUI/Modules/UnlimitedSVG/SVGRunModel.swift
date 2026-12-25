import CoreGraphics
import Foundation
import SwiftUI
import UniformTypeIdentifiers

@MainActor
@Observable
final class SVGRunModel {
    enum Picture: String, CaseIterable, Identifiable {
        case drawing = "Logo or Diagram", photo = "Photo"
        var id: Self { self }
        /// The original's advice: none for drawings, some for photos.
        var variety: Float { self == .drawing ? 0 : 0.6 }
    }

    var kind = Picture.drawing
    private(set) var photo: CGImage?
    private(set) var name: String?
    private(set) var svg: String?
    private(set) var isReading = false
    private(set) var isRunning = false
    private(set) var progress = 0.0
    private(set) var errorText: String?

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private let stage: (Float) -> any PipelineStage

    init(stage: @escaping (Float) -> any PipelineStage) { self.stage = stage }

    var canRun: Bool { photo != nil && !isRunning && !isReading }

    var savedName: String {
        let base = name.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent } ?? ""
        return base.isEmpty ? "drawing" : base
    }

    @discardableResult
    func choose(_ url: URL) -> Task<Void, Never>? {
        guard !isRunning, !isReading else { return nil }
        isReading = true
        photo = nil
        svg = nil
        errorText = nil
        name = url.lastPathComponent
        let task = Task {
            do {
                photo = try await Self.read(url)
            } catch {
                errorText = SVGError.unreadable.localizedDescription
            }
            isReading = false
        }
        self.task = task
        return task
    }

    @concurrent
    private nonisolated static func read(_ url: URL) async throws -> CGImage {
        let hasAccess = url.startAccessingSecurityScopedResource()
        defer { if hasAccess { url.stopAccessingSecurityScopedResource() } }
        return try TripoSplatImage.readImage(url)
    }

    @discardableResult
    func start() -> Task<Void, Never>? {
        guard canRun, let photo else { return nil }
        isRunning = true
        progress = 0
        svg = nil
        errorText = nil
        let stage = stage(kind.variety)
        let task = Task {
            do {
                let output = try await stage.run(.image(ImageMedia(cgImage: photo))) { value in
                    Task { @MainActor in self.progress = max(self.progress, value) }
                }
                try Task.checkCancellation()
                guard case let .text(text) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                svg = text
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    func saved(_ result: Result<URL, any Error>) {
        if case .failure(let error) = result { errorText = "Saving failed: \(error.localizedDescription)" }
    }
}

nonisolated struct SVGDocument: FileDocument {
    static let readableContentTypes: [UTType] = [.svg]
    let text: String

    init(text: String) { self.text = text }
    init(configuration: ReadConfiguration) throws { throw CocoaError(.featureUnsupported) }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: Data(text.utf8)) }
}
