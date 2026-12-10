import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import MLX
import Testing
@testable import MLXUIKit

struct TripoSplatEngineTests {
    private var fixtures: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
    }

    @Test func fileInputHonorsExifRotationAndRejectsUnreadableImages() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("invalid".utf8).write(to: url)
        #expect(throws: TripoSplatDecoder.InvalidInput.self) { try TripoSplatImage.readImage(url) }

        let context = try #require(CGContext(data: nil, width: 16, height: 8, bitsPerComponent: 8,
            bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let image = try #require(context.makeImage())
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, [kCGImagePropertyOrientation: 6] as CFDictionary)
        try #require(CGImageDestinationFinalize(destination))
        let oriented = try TripoSplatImage.readImage(url)
        #expect(oriented.width == 8)
        #expect(oriented.height == 16)
    }

    @Test func transparentCubeMatchesReferenceCanvas() throws {
        let rgb = try TripoSplatImage.prepare(fixtures.appendingPathComponent("cube.png"))
        let indices = MLXArray(stride(from: 8, to: 1024, by: 16).map(Int32.init))
        let samples = rgb.take(indices, axis: 1).take(indices, axis: 2)
        let expected = try MLX.loadArray(url: fixtures.appendingPathComponent("cube-preparation-grid.npy")).asType(.float32) / 255
        let meanError = try MLXErrorGuard.item(abs(samples - expected).mean(), as: Float.self)
        print("Cube preparation mean absolute RGB error", meanError)
        #expect(meanError < 0.01)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_ENGINE_DIRECTORY"] != nil))
    func reconstructsTransparentCubeFromImage() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_ENGINE_DIRECTORY"])
        Memory.clearCache()
        Memory.peakMemory = 0
        let start = ContinuousClock.now
        let data = try TripoSplatEngine.generate(image: fixtures.appendingPathComponent("cube.png"),
                                                directory: URL(fileURLWithPath: path)) { step, total in
            print("Native cube sampling step", step, "of", total)
        }
        try #require(data.count == 262144 * 32)
        var visible = 0
        var finite = true
        var low = Array(repeating: Float.infinity, count: 3)
        var high = Array(repeating: -Float.infinity, count: 3)
        data.withUnsafeBytes { bytes in
            for offset in stride(from: 0, to: bytes.count, by: 32) {
                for axis in 0..<3 {
                    let x = bytes.loadUnaligned(fromByteOffset: offset + 4 * axis, as: Float.self)
                    let scale = bytes.loadUnaligned(fromByteOffset: offset + 12 + 4 * axis, as: Float.self)
                    finite = finite && x.isFinite && scale.isFinite && scale > 0
                    low[axis] = min(low[axis], x)
                    high[axis] = max(high[axis], x)
                }
                if bytes[offset + 27] > 0 { visible += 1 }
            }
        }
        let spans = zip(high, low).map(-)
        print("Native image to splat elapsed", start.duration(to: .now), "MLX peak bytes", Memory.peakMemory,
              "visible", visible, "XYZ spans", spans)
        #expect(finite && visible > 240000)
        for (span, reference) in zip(spans, [Float(0.8171), 0.5388, 0.8008]) {
            #expect(abs(span - reference) < 0.12)
        }
        Attachment.record(data, named: "triposplat-native-image-cube.splat")
    }
}
