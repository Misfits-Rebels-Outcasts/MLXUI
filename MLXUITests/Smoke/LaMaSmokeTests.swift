import AppKit
import Foundation
import MLX
import SwiftUI
import Testing
@testable import MLXUIKit

/// LaMa on the real file, through the Run screen's own model and leasing stage, on photos the app ships. Run with:
///
///     bash RSI/evals/model-smoke.sh run mlx-community/LaMa-fp32 --suite LaMaSmokeTests
@Suite(.serialized, .enabled(if: ModelSmoke.enabled(LaMaCheckpoint.repository), "run through RSI/evals/model-smoke.sh"))
@MainActor
struct LaMaSmokeTests {
    private static let row = "LM-1"
    private static let hfID = LaMaCheckpoint.repository
    private static let resources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("MLXUI/Resources")
    private static let bicycle = resources.appendingPathComponent("WhatsNew/whatsnew-bicycle-before.jpg")
    private static let kittens = resources.appendingPathComponent("BasicGallery/7-UpscaleSmall/7-UpscaleSmall-small-photo.jpg")

    private func opened(_ url: URL, dir: URL) async throws -> LaMaRunModel {
        let entry = try ModelSmoke.catalogEntry(Self.hfID)
        let model = LaMaRunModel { mask in
            LeasingStage(model: entry, config: StageConfig(), probe: LaMaStage(modelID: entry.id, mask: mask) {
                try await LaMaEngine.erase($0, mask: $1, modelDirectory: dir, progress: $2)
            }, perRun: true)
        }
        await model.choose(url)?.value
        return model
    }

    /// Moves the brush back and forth over a part of the photo, given in shares of its size.
    private func scrub(_ model: LaMaRunModel, _ area: CGRect) throws {
        let photo = try #require(model.photo, "\(model.errorText ?? "")")
        let w = CGFloat(photo.width), h = CGFloat(photo.height)
        model.brush = 0.1
        for row in stride(from: area.minY, through: area.maxY, by: 0.04) {
            for x in stride(from: area.minX, through: area.maxX, by: 0.02) { model.paint(at: CGPoint(x: x * w, y: row * h)) }
            model.liftBrush()
        }
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    /// The published weights in PyTorch 2.7 (2026-12-25): a small pattern with a hole.
    @Test func a_sameNumbersAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let network = LaMaNetwork(weights: try loadArrays(url: dir.appendingPathComponent(LaMaCheckpoint.weights)))
        var pattern: [Float] = []
        for i in 0 ..< 32 {
            for j in 0 ..< 40 {
                let inside = (10 ..< 20).contains(i) && (12 ..< 26).contains(j)
                pattern += inside ? [0, 0, 0, 1] : [Float(i) / 31, Float(j) / 39, Float((i * j) % 7) / 6, 0]
            }
        }
        let output = try MLXErrorGuard.read(network(MLXArray(pattern, [1, 32, 40, 4])).reshaped(-1), as: Float.self)
        var picked: [Float] = []
        for pixel in [0, 15 * 40 + 18, 31 * 40 + 39] { picked += output[pixel * 3 ..< pixel * 3 + 3] }
        let expected: [Float] = [0.08601, 0.034682, 0.018823, 0.419903, 0.359166, 0.472947, 0.994366, 0.994353, 0.761023]
        let worst = zip(picked, expected).map { abs($0 - $1) }.max() ?? 1
        let mean = output.reduce(0, +) / Float(output.count)
        ModelSmoke.check(Self.row, "reference", worst < 1e-3 && abs(mean - 0.475766) < 1e-3, "worst \(worst), mean \(mean)")
    }

    /// The same bicycle erased by PyTorch: average colours of 15 parts of what it put there. This size takes MLX's faster way of doing
    /// convolutions, which the small pattern doesn't.
    @Test func b_sameFillAsPyTorch() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let photo = try TripoSplatImage.readImage(Self.bicycle)
        let context = try #require(CGContext(data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 70, y: photo.height - 365, width: 490, height: 305))
        let result = try bytes(try await LaMaEngine.erase(photo, mask: #require(context.makeImage()), modelDirectory: dir))
        let expected: [[Double]] =
            [[210.72, 213.76, 218.81], [208.99, 212.08, 216.25], [210.2, 212.73, 216.24], [211.99, 214.64, 218.31], [211.83, 215.05, 219.25],
             [207.0, 209.26, 212.95], [200.73, 202.99, 205.46], [200.63, 203.02, 205.18], [205.26, 208.02, 210.74], [208.57, 211.93, 215.69],
             [173.92, 178.37, 184.87], [175.09, 178.74, 182.1], [181.4, 184.66, 186.73], [188.84, 192.02, 193.54], [193.94, 197.7, 199.02]]
        var worst = 0.0
        for (cell, colours) in expected.enumerated() {
            let left = 70 + cell % 5 * 98, top = 60 + cell / 5 * 100
            for c in 0 ..< 3 {
                var sum = 0
                for y in top ..< top + 100 { for x in left ..< left + 98 { sum += Int(result[(y * photo.width + x) * 4 + c]) } }
                worst = max(worst, abs(Double(sum) / 9_800 - colours[c]))
            }
        }
        ModelSmoke.check(Self.row, "bicycle.same-as-pytorch", worst < 1.5, String(format: "largest difference %.2f of 255", worst))
    }

    @Test func c_photos() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        for (name, url, area) in [("bicycle", Self.bicycle, CGRect(x: 0.17, y: 0.22, width: 0.7, height: 0.64)),
                                  ("kitten", Self.kittens, CGRect(x: 0.4, y: 0.3, width: 0.18, height: 0.3))] {
            let model = try await opened(url, dir: dir)
            try scrub(model, area)
            let before = try #require(model.photo)
            let mask = try #require(LaMaRunModel.mask(model.strokes, width: before.width, height: before.height))
            try await ModelSmoke.measure(name) { await model.start()?.value }
            let after = try #require(model.photo)
            ModelSmoke.check(Self.row, "\(name).erased", model.isChanged && model.errorText == nil, model.errorText ?? "")
            let old = try bytes(before), new = try bytes(after), paint = try bytes(mask)
            var touched = 0, changed = 0, painted = 0
            for at in stride(from: 0, to: old.count, by: 4) {
                let differs = (0 ..< 3).contains { abs(Int(old[at + $0]) - Int(new[at + $0])) > 1 }
                if paint[at] == 0 { touched += differs ? 1 : 0 } else { painted += 1; changed += differs ? 1 : 0 }
            }
            ModelSmoke.check(Self.row, "\(name).rest-untouched", touched == 0 && changed > painted / 2, "\(touched) outside, \(changed) of \(painted) inside")
            try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(PNGEncoder.pngData(from: after)), judge: "Is it gone, with a believable background?")
        }
    }

    /// The largest photo the app opens with nearly all of it painted. Memory is what this is for.
    @Test func d_theLargestPicture() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("lama-large.png")
        defer { try? FileManager.default.removeItem(at: url) }
        try autoreleasepool {
            let context = try #require(CGContext(data: nil, width: 8_192, height: 8_192, bitsPerComponent: 8, bytesPerRow: 0,
                                                 space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.draw(try TripoSplatImage.readImage(Self.bicycle), in: CGRect(x: 0, y: 0, width: 8_192, height: 8_192))
            let picture = try #require(context.makeImage())
            let png = try #require(PNGEncoder.pngData(from: picture))
            try png.write(to: url)
        }
        let model = try await opened(url, dir: dir)
        try scrub(model, CGRect(x: 0.1, y: 0.1, width: 0.8, height: 0.8))
        try await ModelSmoke.measure("largest") { await model.start()?.value }
        ModelSmoke.check(Self.row, "largest", model.isChanged && model.photo?.width == 8_192, model.errorText ?? "")
    }

    @Test func e_repeatsStopsAndGivesMemoryBack() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let first = try await opened(Self.bicycle, dir: dir), second = try await opened(Self.bicycle, dir: dir)
        for model in [first, second] {
            try scrub(model, CGRect(x: 0.17, y: 0.22, width: 0.7, height: 0.64))
            await model.start()?.value
        }
        let one = try #require(first.photo), two = try #require(second.photo)
        let same = try bytes(one) == bytes(two)
        ModelSmoke.check(Self.row, "repeat.same-answer", same)
        first.undo()
        try scrub(first, CGRect(x: 0.17, y: 0.22, width: 0.7, height: 0.64))
        let task = first.start()
        try await Task.sleep(for: .milliseconds(150))
        let asked = ContinuousClock.now
        first.stop()
        await task?.value
        ModelSmoke.check(Self.row, "stop", !first.isChanged && first.errorText == nil && ContinuousClock.now - asked < .seconds(1.5), "\(ContinuousClock.now - asked)")
        try await Task.sleep(for: .seconds(15))
        // Not the process's own size: after a large picture or file macOS leaves freed blocks with the app and takes them back only when
        // another app needs them (`vmmap` calls them "Malloc Large (empty)").
        // Nor macOS's own cache of drawn pictures, which it empties by itself.
        var pictures = malloc_statistics_t()
        malloc_zone_statistics(malloc_default_purgeable_zone(), &pictures)
        let used = (Int(mstats().bytes_used) - Int(pictures.size_in_use)) >> 20
        ModelSmoke.check(Self.row, "memory.comes-back", used < 400 && Memory.activeMemory < 1_000_000 && Memory.cacheMemory < 50_000_000,
                         "\(used) MiB in use, \(Memory.activeMemory) bytes held by MLX, \(Memory.cacheMemory >> 20) MiB cached")
    }

    @Test func f_theScreen() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID)
        let model = try await opened(Self.kittens, dir: dir)
        try scrub(model, CGRect(x: 0.4, y: 0.3, width: 0.18, height: 0.3))
        for name in ["screen-painted", "screen-erased"] {
            if name == "screen-erased" { await model.start()?.value }
            let view = NSHostingView(rootView: LaMaRunView(entry: try ModelSmoke.catalogEntry(Self.hfID), model: model)
                .background(Color(nsColor: .windowBackgroundColor)))
            view.frame = NSRect(x: 0, y: 0, width: 760, height: 720)
            let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = view
            view.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(300))
            let bitmap = try #require(view.bitmapImageRepForCachingDisplay(in: view.bounds))
            view.cacheDisplay(in: view.bounds, to: bitmap)
            window.contentView = nil
            window.close()
            try ModelSmoke.artifact(Self.row, "\(name).png", data: #require(bitmap.representation(using: .png, properties: [:])),
                                    judge: "Is it clear how to paint, erase and save?")
        }
    }

    /// Read Image twice, `Erase Object`, Save Image, through the executor. The mask ends exactly where the bicycle's box does, and is a JPEG.
    @Test func g_theEraseObjectRow() async throws {
        let dir = try await ModelSmoke.checkpoint(for: Self.hfID), entry = try ModelSmoke.catalogEntry(Self.hfID)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("erase-smoke-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: base) }
        let workspace = FlowWorkspace(root: base.appendingPathComponent("flows")), flow = workspace.directory(for: "photo")
        try FileManager.default.createDirectory(at: flow, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: Self.bicycle, to: flow.appendingPathComponent("photo.jpg"))
        let photo = try TripoSplatImage.readImage(Self.bicycle)
        let context = try #require(CGContext(data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
                                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 70, y: photo.height - 365, width: 490, height: 305))
        let mask = try #require(context.makeImage())
        try #require(NSBitmapImageRep(cgImage: mask).representation(using: .jpeg, properties: [:])).write(to: flow.appendingPathComponent("mask.jpg"))
        let real = RealExecutor(workspace: workspace, flowID: "photo", blobDirectory: base.appendingPathComponent("blobs"),
                                makeModelStage: { model, config in
            LeasingStage(model: model, config: config, probe: LaMaStage(modelID: model.id, mask: nil) {
                try await LaMaEngine.erase($0, mask: $1, modelDirectory: dir, progress: $2)
            }, perRun: true)
        }, installedModelIDs: [entry.id], catalog: [entry])
        let doc = try CatParser.parse("mlxflow 0.8\n1. Read Image   photo.jpg\n2. Read Image   mask.jpg\n3. Erase Object   (1,2)   LaMa Object Eraser\n4. Save Image   erased.png\n")
        let events = try await ModelSmoke.measure("row") { try await FlowInterpreter.run(doc, executor: real) }
        let failures = events.filter { $0.kind == .rowFailed }.map { $0.error ?? $0.message ?? "" }
        ModelSmoke.check(Self.row, "row.runs", failures.isEmpty, "\(failures)")
        let saved = flow.appendingPathComponent("erased.png"), after = try TripoSplatImage.readImage(saved)
        ModelSmoke.check(Self.row, "row.size", after.width == photo.width && after.height == photo.height, "\(after.width) x \(after.height)")
        let old = try bytes(photo), new = try bytes(after), reach = Int((Double(max(photo.width, photo.height)) * EraseObjectRow.margin).rounded())
        let hole = CGRect(x: 70, y: 60, width: 490, height: 305).insetBy(dx: CGFloat(-reach - 1), dy: CGFloat(-reach - 1))
        var outside = 0, inside = 0
        for y in 0 ..< photo.height { for x in 0 ..< photo.width {
            let at = (y * photo.width + x) * 4
            guard (0 ..< 3).contains(where: { abs(Int(old[at + $0]) - Int(new[at + $0])) > 1 }) else { continue }
            if hole.contains(CGPoint(x: x, y: y)) { inside += 1 } else { outside += 1 }
        } }
        ModelSmoke.check(Self.row, "row.rest-untouched", outside == 0 && inside > 490 * 305 / 2, "\(outside) outside, \(inside) inside")
        try ModelSmoke.artifact(Self.row, "row.png", data: Data(contentsOf: saved), judge: "Is the bicycle gone, with a believable background?")
    }
}
