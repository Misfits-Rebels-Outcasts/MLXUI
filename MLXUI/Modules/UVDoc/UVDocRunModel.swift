import CoreGraphics
import Foundation
import SwiftUI

@MainActor
@Observable
final class UVDocRunModel {
    private(set) var photo: CGImage?
    private(set) var name: String?
    private(set) var flattened: CGImage?
    private(set) var isReading = false
    private(set) var isRunning = false
    private(set) var isPreparingSave = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    /// Waiting for a place to be saved.
    private(set) var document: CutOutDocument?

    @ObservationIgnored private var task: Task<Void, Never>?

    var canRun: Bool { photo != nil && !isRunning && !isReading }

    var savedName: String {
        let base = name.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent } ?? ""
        return (base.isEmpty ? "photo" : base) + " flat"
    }

    @discardableResult
    func choose(_ url: URL) -> Task<Void, Never>? {
        guard !isRunning, !isReading else { return nil }
        isReading = true
        photo = nil
        flattened = nil
        errorText = nil
        name = url.lastPathComponent
        let task = Task {
            do {
                photo = try await Self.read(url)
            } catch {
                errorText = UVDocError.unreadable.localizedDescription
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
        progress = 0
        flattened = nil
        errorText = nil
        let task = Task {
            do {
                let output = try await stage.run(.image(ImageMedia(cgImage: photo))) { value in
                    Task { @MainActor in self.progress = max(self.progress, value) }
                }
                try Task.checkCancellation()
                guard case let .image(media) = output else { throw StageError.kindMismatch(expected: .image, got: output.kind) }
                flattened = media.cgImage
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    @discardableResult
    func prepareSave() -> Task<Void, Never>? {
        guard let flattened, !isPreparingSave else { return nil }
        isPreparingSave = true
        return Task {
            document = await Self.png(flattened).map(CutOutDocument.init(data:))
            if document == nil { errorText = "Saving failed: the picture couldn't be turned into a PNG." }
            isPreparingSave = false
        }
    }

    @concurrent
    private nonisolated static func png(_ image: CGImage) async -> Data? { PNGEncoder.pngData(from: image) }

    func finishSaving(_ result: Result<URL, any Error>? = nil) {
        if case .failure(let error)? = result { errorText = "Saving failed: \(error.localizedDescription)" }
        document = nil
    }
}
