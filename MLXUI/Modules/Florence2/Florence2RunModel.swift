import CoreGraphics
import Foundation
import SwiftUI

@MainActor
@Observable
final class Florence2RunModel {
    private(set) var photo: CGImage?
    private(set) var name: String?
    /// `nil` until a photo has been looked at; empty when nothing was found in it.
    private(set) var objects: [DetectedObject]?
    private(set) var isReading = false
    private(set) var isRunning = false
    private(set) var errorText: String?

    @ObservationIgnored private var task: Task<Void, Never>?

    var canRun: Bool { photo != nil && !isRunning && !isReading }

    @discardableResult
    func choose(_ url: URL) -> Task<Void, Never>? {
        guard !isRunning, !isReading else { return nil }
        isReading = true
        photo = nil
        objects = nil
        errorText = nil
        name = url.lastPathComponent
        let task = Task {
            do {
                photo = try await Self.read(url)
            } catch {
                errorText = Florence2Error.unreadable.localizedDescription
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
        objects = nil
        errorText = nil
        let task = Task {
            do {
                let output = try await stage.run(.image(ImageMedia(cgImage: photo))) { _ in }
                try Task.checkCancellation()
                guard case let .text(csv) = output else { throw StageError.kindMismatch(expected: .text, got: output.kind) }
                objects = try DetectedObjects.parse(csv)
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }
}
