import CoreGraphics
import Foundation
import Testing
@testable import MLXUIKit

/// Photo editing on the real FLUX.2 Klein 4B checkpoint (gated like `Flux2KleinSmokeTests`). The photo is one the model draws first, so the run needs no other file.
/// The pictures are for a person to look at: each check here only proves the edit ran, kept or changed what it should, and stayed inside its memory plan.
@Suite(.enabled(if: KleinSmoke.enabled, KleinSmoke.skip), .serialized)
struct Flux2KleinEditSmokeTests {
    /// Mean absolute difference of two pictures of one size, 0 to 255.
    private static func difference(_ a: CGImage, _ b: CGImage) -> Double {
        let x = KleinPNG.rgbaBytes(a), y = KleinPNG.rgbaBytes(b)
        guard x.count == y.count, !x.isEmpty else { return .infinity }
        return Double(zip(x, y).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }) / Double(x.count)
    }

    @Test @MainActor func aPhotoIsEditedBothWaysWithinTheMemoryPlan() async throws {
        let out = try KleinSmoke.ensureOut()
        let blobs = out.appendingPathComponent("edit-blobs", isDirectory: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        let exec = try KleinSmoke.executor(blobs: blobs)
        let photoURL = out.appendingPathComponent("edit-0-photo.png")
        let photo = try KleinSmoke.image(try await KleinSmoke.stage(width: 1216, height: 816, quantize: 8, seed: 7).run(.text("a photo of a red bicycle leaning on a white wall, daylight")) { _ in })
        try Klein3hReal.writePNG(photo, to: photoURL)

        func edit(_ task: String, _ settings: String?, _ words: String, _ file: String) async throws -> (image: CGImage, peak: Double) {
            let inputs = [Asset(items: [Item(kind: .image, value: nil, path: photoURL, sourceText: nil)]), Asset(items: [Item(kind: .text, value: words, path: nil, sourceText: nil)])]
            let row = Row(task: task, model: "FLUX.2 Klein 4B", settings: settings, tags: nil)
            let (asset, peak) = try await KleinSmoke.measured("\(task) \(settings ?? "")", detail: words) {
                try await exec.execute(path: "1", row: row, inputs: inputs, transcript: nil, context: nil, usedFlowContent: nil)
            }
            let image = try Flux2KleinPhoto.read(try #require(asset.items.first?.path))
            try Klein3hReal.writePNG(image, to: out.appendingPathComponent(file))
            KleinSmoke.check("\(file): not blank", KleinSmoke.pixelStd(image) > 8, String(format: "std %.1f", KleinSmoke.pixelStd(image)))
            KleinSmoke.check("\(file): under the stop line", peak < KleinSmoke.stopLineGB, String(format: "%.2f GB", peak))
            return (image, peak)
        }

        let blue = try await edit("Instruct Edit", "seed=7", "Make the bicycle blue. Keep everything else the same.", "edit-1-blue.png")
        let shape = Flux2KleinPhoto.outputSize(width: photo.width, height: photo.height, mode: .instruct, quantize: 8, budgetBytes: Flux2KleinMemoryPlan.defaultBudgetBytes)
        KleinSmoke.check("instruct: the photo's shape", blue.image.width == shape.width && blue.image.height == shape.height, "\(blue.image.width) x \(blue.image.height)")
        let booked = Double(Flux2KleinBooking.bytes(width: shape.width, height: shape.height, quantize: 8, edit: .instruct)) / 1e9
        KleinSmoke.check("instruct: footprint under the booked estimate", blue.peak <= booked, String(format: "%.2f GB, booked %.2f GB", blue.peak, booked))
        let again = try await edit("Instruct Edit", "seed=7", "Make the bicycle blue. Keep everything else the same.", "edit-1-blue-again.png")
        KleinSmoke.check("instruct: same seed, identical picture", Self.difference(blue.image, again.image) == 0, "seed 7 twice")
        let hat = try await edit("Instruct Edit", "seed=8; quantize=4", "Put a straw hat on the saddle.", "edit-2-hat-q4.png")
        KleinSmoke.check("instruct: the photo is changed", Self.difference(hat.image, blue.image) > 1, "two instructions differ")

        let kept = try await edit("Edit Image", "seed=7; strength=0.75", "a watercolor painting of a red bicycle on a white wall", "edit-3-redraw-075.png")
        let loose = try await edit("Edit Image", "seed=7; strength=0.25", "a watercolor painting of a red bicycle on a white wall", "edit-4-redraw-025.png")
        if kept.image.width == photo.width, kept.image.height == photo.height {
            let k = Self.difference(kept.image, photo), l = Self.difference(loose.image, photo)
            KleinSmoke.check("redraw: a higher strength keeps more of the photo", k < l, String(format: "0.75 differs by %.1f, 0.25 by %.1f", k, l))
        }
        for f in ["edit-1-blue.png", "edit-2-hat-q4.png", "edit-3-redraw-075.png", "edit-4-redraw-025.png"] { KleinSmoke.line("REVIEW|174|\(f)|compare with edit-0-photo.png") }
    }

    @Test @MainActor func stoppingAnEditGivesTheMemoryBack() async throws {
        let settings = Flux2KleinRunSettings(width: 768, height: 512, steps: 8, seed: 7, edit: .instruct)
        let photo = ImageMedia(cgImage: try KleinEdit.photo(1200, 800))
        let log = KleinSmoke.PhaseLog()
        let directory = try #require(KleinSmoke.directory)
        let stage = Flux2KleinStage(id: "k", name: "k", settings: settings, onPhase: { log.add($0) }) { observer in
            Flux2KleinEngine(stages: Flux2KleinInstalledStages(modelDirectory: directory), observer: observer)
        }
        let task = Task { try await Flux2KleinEditPhoto.$current.withValue(photo) { try await stage.run(.text("make it night")) { _ in } } }
        while log.denoiseSteps.count < 2, !task.isCancelled { try await Task.sleep(for: .milliseconds(100)) }
        let start = Date()
        task.cancel()
        let result = await task.result
        var stopped = false
        if case let .failure(e) = result { stopped = e is CancellationError }
        KleinSmoke.check("stop: ends as cancelled", stopped, String(format: "%.1f s after Stop", Date().timeIntervalSince(start)))
        try await Task.sleep(for: .seconds(2))
        let left = Double(KleinFootprint.now()) / 1e9
        KleinSmoke.check("stop: memory comes back", left < 2, String(format: "%.2f GB", left))
    }
}
