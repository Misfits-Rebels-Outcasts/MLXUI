import CoreGraphics
import Foundation
import SwiftUI

/// One brush stroke, in the picture's own pixels from the top left.
nonisolated struct EraserStroke: Equatable, Sendable {
    var points: [CGPoint]
    var width: CGFloat

    var path: Path {
        Path { path in
            guard let first = points.first else { return }
            path.move(to: first)
            // A click without a drag is a dot.
            if points.count == 1 { path.addLine(to: first) } else { path.addLines(points) }
        }
    }
}

@MainActor
@Observable
final class LaMaRunModel {
    static let undoLimit = 5

    /// The brush, as a share of the picture's longer side.
    var brush = 0.05
    var showsOriginal = false
    private(set) var original: CGImage?
    /// The picture as it is now, after every erase so far.
    private(set) var photo: CGImage?
    private(set) var name: String?
    private(set) var strokes: [EraserStroke] = []
    private(set) var isReading = false
    private(set) var isRunning = false
    private(set) var isPreparingSave = false
    private(set) var progress = 0.0
    private(set) var errorText: String?
    /// Waiting for a place to be saved.
    private(set) var document: CutOutDocument?
    private var earlier: [(photo: CGImage, strokes: [EraserStroke])] = []

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var isPainting = false
    @ObservationIgnored private let stage: (CGImage) -> any PipelineStage

    init(stage: @escaping (CGImage) -> any PipelineStage) { self.stage = stage }

    var canPaint: Bool { photo != nil && !isRunning && !isReading && !showsOriginal }
    var canRun: Bool { canPaint && !strokes.isEmpty }
    var canUndo: Bool { !isRunning && !(strokes.isEmpty && earlier.isEmpty) }
    var isChanged: Bool { !earlier.isEmpty }
    var shown: CGImage? { showsOriginal ? original : photo }

    var savedName: String {
        let base = name.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent } ?? ""
        return (base.isEmpty ? "picture" : base) + " erased"
    }

    @discardableResult
    func choose(_ url: URL) -> Task<Void, Never>? {
        guard !isRunning, !isReading else { return nil }
        isReading = true
        (original, photo, strokes, earlier) = (nil, nil, [], [])
        showsOriginal = false
        errorText = nil
        name = url.lastPathComponent
        let task = Task {
            do {
                photo = try await Self.read(url)
                original = photo
            } catch {
                errorText = LaMaError.unreadable.localizedDescription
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

    /// The brush went down or moved, in the picture's pixels.
    func paint(at point: CGPoint) {
        guard canPaint, let photo else { return }
        errorText = nil
        if isPainting, !strokes.isEmpty {
            strokes[strokes.count - 1].points.append(point)
        } else {
            isPainting = true
            strokes.append(EraserStroke(points: [point], width: max(4, brush * CGFloat(max(photo.width, photo.height)))))
        }
    }

    func liftBrush() { isPainting = false }

    /// Takes back the last stroke or, with nothing painted, the last erase and shows its paint again.
    func undo() {
        guard canUndo else { return }
        if strokes.popLast() != nil { return }
        if let last = earlier.popLast() { (photo, strokes) = (last.photo, last.strokes) }
    }

    @discardableResult
    func start() -> Task<Void, Never>? {
        guard canRun, let photo else { return nil }
        let painted = strokes
        guard let mask = Self.mask(painted, width: photo.width, height: photo.height) else {
            errorText = LaMaError.unreadable.localizedDescription
            return nil
        }
        isRunning = true
        isPainting = false
        progress = 0
        errorText = nil
        let task = Task {
            do {
                let output = try await stage(mask).run(.image(ImageMedia(cgImage: photo))) { value in
                    Task { @MainActor in self.progress = max(self.progress, value) }
                }
                try Task.checkCancellation()
                guard case let .image(media) = output else { throw StageError.kindMismatch(expected: .image, got: output.kind) }
                earlier.append((photo, painted))
                if earlier.count > Self.undoLimit { earlier.removeFirst() }
                self.photo = media.cgImage
                strokes = []
            } catch {
                if !(error is CancellationError), !Task.isCancelled { errorText = MLXErrorGuard.sentence(for: error) }
            }
            isRunning = false
        }
        self.task = task
        return task
    }

    func stop() { task?.cancel() }

    /// White where it was painted, black elsewhere.
    nonisolated static func mask(_ strokes: [EraserStroke], width: Int, height: Int) -> CGImage? {
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.setFillColor(CGColor(srgbRed: 0, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        context.setStrokeColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
        context.setLineCap(.round)
        context.setLineJoin(.round)
        for stroke in strokes {
            context.setLineWidth(stroke.width)
            context.addPath(stroke.path.cgPath)
            context.strokePath()
        }
        return context.makeImage()
    }

    @discardableResult
    func prepareSave() -> Task<Void, Never>? {
        guard let photo, isChanged, !isPreparingSave else { return nil }
        isPreparingSave = true
        return Task {
            document = await Self.png(photo).map(CutOutDocument.init(data:))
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
