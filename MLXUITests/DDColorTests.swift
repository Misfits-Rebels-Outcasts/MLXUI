import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import MLXUIKit

/// DDColor without its weights: how colours are laid over a photo, the Run screen's steps, and who claims it.
@MainActor
struct DDColorTests {
    private func catalog() throws -> [ModelEntry] {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("MLXUI/Resources/browser.json"))
        return try JSONDecoder().decode(BrowserData.self, from: data).domains.flatMap { $0.allModels }
    }

    private func entry() throws -> ModelEntry {
        try #require(try catalog().first { $0.hfModelId == DDColorCheckpoint.repository })
    }

    private func picture(width: Int, height: Int, _ pixel: (Int, Int) -> [UInt8]) throws -> CGImage {
        let bytes = (0 ..< height).flatMap { y in (0 ..< width).flatMap { x in pixel(x, y) } }
        return try RealESRGANEngine.picture(Data(bytes), width: width, height: height, clear: true)
    }

    private func bytes(_ image: CGImage) throws -> [UInt8] { try RealESRGANEngine.pixels(image, width: image.width, height: image.height) }

    private func colours(_ a: Float, _ b: Float) -> MLXArray { MLXArray([a, b, a, b, a, b, a, b], [2, 2, 2]) }

    // MARK: Colours over a photo

    @Test func noColourKeepsAGrayPhotoAsItWas() throws {
        // Taller than one strip.
        let photo = try picture(width: 7, height: 600) { x, y in
            let v = UInt8((y * 7 + x) % 256)
            return [v, v, v, 255]
        }
        let result = try DDColorEngine.paint(photo, colours(0, 0))
        #expect(result.width == 7 && result.height == 600)
        #expect(zip(try bytes(photo), try bytes(result)).allSatisfy { abs(Int($0) - Int($1)) <= 1 })
    }

    @Test func theNumbersAreOpenCVs() throws {
        // Red, green and blue by their a and b in OpenCV; the lightness comes from the photo.
        for (rgb, a, b) in [([255, 0, 0] as [UInt8], 80.09, 67.20), ([0, 255, 0], -86.18, 83.18), ([0, 0, 255], 79.19, -107.86)] as [([UInt8], Float, Float)] {
            let photo = try picture(width: 3, height: 3) { _, _ in rgb + [255] }
            let result = try bytes(try DDColorEngine.paint(photo, colours(a, b)))
            for c in 0 ..< 3 { #expect(abs(Int(result[c]) - Int(rgb[c])) <= 3, "\(rgb): \(result[0 ..< 3])") }
        }
    }

    @Test func coloursBlendAcrossAndSeeThroughPartsTurnWhite() throws {
        let gray = try picture(width: 100, height: 4) { _, _ in [128, 128, 128, 255] }
        let result = try bytes(try DDColorEngine.paint(gray, MLXArray([-20, 0, 20, 0] as [Float], [1, 2, 2])))
        let reds = (0 ..< 100).map { Int(result[$0 * 4]) }
        #expect(zip(reds, reds.dropFirst()).allSatisfy { $0 <= $1 && $1 - $0 < 10 }, "\(reds)")
        #expect(reds[99] - reds[0] > 30)
        let clear = try picture(width: 4, height: 4) { _, _ in [0, 0, 0, 0] }
        #expect(try bytes(try DDColorEngine.paint(clear, colours(0, 0))).allSatisfy { $0 >= 254 })
    }

    @Test func missingFilesAreSaidPlainly() async throws {
        let photo = try picture(width: 4, height: 4) { _, _ in [9, 9, 9, 255] }
        await #expect(throws: DDColorError.notInstalled) {
            try await DDColorEngine.colorize(photo, modelDirectory: URL(fileURLWithPath: "/nowhere"))
        }
    }

    // MARK: Run screen

    @Test func chooseColorizeAndSave() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ddcolor-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let target = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(target, try picture(width: 20, height: 10) { _, _ in [90, 90, 90, 255] }, nil)
        #expect(CGImageDestinationFinalize(target))
        let painted = try picture(width: 20, height: 10) { _, _ in [200, 90, 40, 255] }
        let model = DDColorRunModel(), works = DDColorStage(modelID: "x") { _, progress in progress(0.5); return painted }
        #expect(model.start(stage: works) == nil && model.prepareSave() == nil)
        await model.choose(url)?.value
        #expect(model.photo?.width == 20 && model.canRun && model.errorText == nil)

        await model.start(stage: DDColorStage(modelID: "x") { _, _ in throw DDColorError.notInstalled })?.value
        #expect(model.errorText == DDColorError.notInstalled.errorDescription && model.colored == nil && model.canRun)
        await model.start(stage: works)?.value
        #expect(model.colored === painted && model.errorText == nil)
        await model.prepareSave()?.value
        #expect(model.document != nil && model.savedName.hasSuffix(" in color"))
        model.finishSaving()
        #expect(model.document == nil)

        let stopped = model.start(stage: DDColorStage(modelID: "x") { _, _ in try await Task.sleep(for: .seconds(30)); return painted })
        model.stop()
        await stopped?.value
        #expect(model.colored == nil && model.errorText == nil && !model.isRunning)
    }

    // MARK: Catalog and routing

    @Test func theCatalogEntryMatchesThePinnedFile() throws {
        let entry = try entry()
        #expect(entry.family == DDColorCheckpoint.family && entry.displayName == DDColorCheckpoint.display)
        #expect(entry.runnerKind == .colorize && entry.license == "apache-2.0")
        #expect(entry.description?.contains("guesses") == true)
        #expect(abs(Double(DDColorCheckpoint.components[0].bytes) / 1e9 - entry.downloadSizeGB) < 0.005)
        #expect(ModelFileSelector.pinnedComponents(for: entry.hfModelId)?.map(\.path) == ["model.safetensors"])
        #expect(EngineCache.shared.footprint(of: entry) == DDColorCheckpoint.peakBytes)
        #expect((entry.ramGB * 1e9).rounded() >= Double(DDColorCheckpoint.peakBytes))
    }

    @Test func onlyItsOwnModuleClaimsIt() throws {
        let registry = ModelRegistry()
        for module in installedModules { module.register(into: registry) }
        #expect(registry.bestModule(for: try entry())?.descriptor.id == "ddcolor")
        for other in try catalog() where other.hfModelId != DDColorCheckpoint.repository {
            #expect(DDColorSDK().claim(other) == .no, "\(other.displayName)")
        }
    }
}
