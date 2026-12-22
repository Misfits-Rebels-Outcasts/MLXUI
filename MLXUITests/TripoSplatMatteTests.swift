import Foundation
import CoreGraphics
import ImageIO
import MLX
import Testing
@testable import MLXUIKit

struct TripoSplatMatteTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"] != nil))
    func opaqueCubeMatchesReferenceMatte() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"])
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
        let url = fixtures.appendingPathComponent("opaque-cube.png")
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil))
        let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let width = image.width, height = image.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        try pixels.withUnsafeMutableBytes { bytes in
            let ctx = try #require(CGContext(data: bytes.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue))
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        let rgb = MLXArray(pixels).reshaped(1, height, width, 4)[0..., 0..., 0..., 0..<3].asType(.float32) / 255
        let alpha = try TripoSplatMatte(directory: URL(fileURLWithPath: path)).alpha(rgb: rgb).reshaped(height, width)
        let reference = try MLX.loadArray(url: fixtures.appendingPathComponent("opaque-matte-golden.npy")).asType(.float32) / 255
        let error = try MLXErrorGuard.item(abs(alpha - reference).mean(), as: Float.self)
        let a = alpha .> 0.5, b = reference .> 0.5
        let iou = try MLXErrorGuard.item((a .&& b).asType(.float32).sum() / (a .|| b).asType(.float32).sum(), as: Float.self)
        print("Opaque cube mask mean error", error, "intersection over union", iou)
        #expect(error < 0.02)
        #expect(iou > 0.97)
    }
}
