import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4d: input preparation.
struct Trellis2ImageTests {
    /// Pillow's premultiply / unpremultiply arithmetic.
    @Test func premultiplicationFollowsPillow() {
        #expect(Trellis2Image.premultiplied([200, 100, 3, 128, 9, 9, 9, 0, 7, 7, 7, 255]) == [100, 50, 2, 128, 0, 0, 0, 0, 7, 7, 7, 255])
        #expect(Trellis2Image.unpremultiplied([100, 50, 2, 128, 9, 9, 9, 0, 200, 7, 7, 100]) == [199, 99, 3, 128, 9, 9, 9, 0, 255, 17, 17, 100])
    }

    /// The crop is a square around alpha > 204, centred, composited on black; nothing above the threshold is an error.
    @Test func cropsTheForegroundSquare() throws {
        var rgba = [UInt8](repeating: 0, count: 10 * 8 * 4)
        for y in 2...4 { for x in 3...8 { rgba.replaceSubrange((4 * (y * 10 + x))..<(4 * (y * 10 + x) + 4), with: [200, 100, 50, 255]) } }
        rgba[4 * (7 * 10 + 1) + 3] = 204  // at the threshold: not foreground
        let (rgb, width, height) = try Trellis2Image.cropAndComposite(rgba, width: 10, height: 8)
        // bbox x 3…8, y 2…4 → side 5, half 2, centre (5.5, 3): x 3.5…7.5 rounds half-to-even to 4…8, y 1…5.
        #expect(width == 4 && height == 4)
        #expect(Array(rgb[0..<3]) == [0, 0, 0])
        #expect(rgb.contains(200))
        #expect(throws: Trellis2Image.NoObject.self) {
            try Trellis2Image.cropAndComposite([UInt8](repeating: 100, count: 16), width: 2, height: 2)
        }
    }
}

/// Parity with mlx-spatial's `preprocess_trellis2_image` + the 512² DINOv3 resize on three cut-out images
/// (`RSI/trellis2-reference/preprocess/`, `dump_preprocess.py`, journal 2026-875), one wider than 1024 px. Set
/// `TEST_RUNNER_TRELLIS2_PREPROCESS_REFERENCE`.
struct Trellis2ImageParityTests {
    static var folder: URL? { ProcessInfo.processInfo.environment["TRELLIS2_PREPROCESS_REFERENCE"].map { URL(fileURLWithPath: $0) } }

    @Test(.enabled(if: folder != nil), arguments: ["car-alpha", "mug-alpha", "car-large-alpha"])
    func matchesTheReference(_ name: String) throws {
        let base = try #require(Self.folder)
        let prepared = try Trellis2Image.prepare(base.appendingPathComponent("\(name).png"))
        let crop = try MLX.loadArray(url: base.appendingPathComponent("\(name)-crop.npy"))
        let expectedCrop = try MLXErrorGuard.read(crop.reshaped(-1), as: UInt8.self)
        let expected512 = try MLXErrorGuard.read(
            MLX.loadArray(url: base.appendingPathComponent("\(name)-512.npy")).reshaped(-1), as: UInt8.self)
        let got512 = try MLXErrorGuard.read((prepared.rgb * 255).round().asType(.uint8).reshaped(-1), as: UInt8.self)
        let cropDiff = prepared.crop.count == expectedCrop.count
            ? zip(prepared.crop, expectedCrop).map { abs(Int($0) - Int($1)) }.max() ?? 0 : -1
        let diff = zip(got512, expected512).map { abs(Int($0) - Int($1)) }.max() ?? 0
        print("TRELLIS2-IMG", name, "crop", prepared.cropWidth, "×", prepared.cropHeight, "vs", crop.shape,
              "max crop |Δ|", cropDiff, "max 512 |Δ|", diff)
        #expect(prepared.hadAlpha)
        #expect([prepared.cropHeight, prepared.cropWidth, 3] == crop.shape)
        #expect(cropDiff == 0)
        #expect(diff == 0)
    }
}

/// An opaque photo goes through BiRefNet: the mask is clean — nearly every pixel near 0 or 255 — and the object is
/// found. Set `TEST_RUNNER_TRELLIS2_BIREFNET_DIRECTORY` (holds `birefnet.safetensors`) and
/// `TEST_RUNNER_TRELLIS2_PREPROCESS_REFERENCE` (holds the opaque `car-input.png`).
struct Trellis2MatteTests {
    static let env = ProcessInfo.processInfo.environment
    static var ready: Bool { env["TRELLIS2_BIREFNET_DIRECTORY"] != nil && env["TRELLIS2_PREPROCESS_REFERENCE"] != nil }

    @Test(.enabled(if: ready))
    func anOpaquePhotoGetsACleanTwoValuedMask() throws {
        let matte = URL(fileURLWithPath: try #require(Self.env["TRELLIS2_BIREFNET_DIRECTORY"]))
        let photo = URL(fileURLWithPath: try #require(Self.env["TRELLIS2_PREPROCESS_REFERENCE"]))
            .appendingPathComponent("car-input.png")
        let decoded = try Trellis2Image.pixels(photo)
        #expect(!stride(from: 3, to: decoded.rgba.count, by: 4).contains { decoded.rgba[$0] != 255 })
        let rgb = MLXArray(decoded.rgba).reshaped(1, decoded.height, decoded.width, 4)[0..., 0..., 0..., 0..<3]
            .asType(.float32) / 255
        let mask = try MLXErrorGuard.read((clip(try TripoSplatMatte(directory: matte).alpha(rgb: rgb), min: 0, max: 1) * 255)
            .asType(.uint8).reshaped(-1), as: UInt8.self)
        let soft = mask.filter { $0 > 12 && $0 < 243 }.count
        let foreground = mask.filter { $0 > 204 }.count
        print("TRELLIS2-MATTE soft", soft, "of", mask.count, "foreground", foreground)
        #expect(Double(soft) / Double(mask.count) < 0.02)
        #expect(Double(foreground) / Double(mask.count) > 0.05 && Double(foreground) / Double(mask.count) < 0.9)
        let prepared = try Trellis2Image.prepare(photo, matteDirectory: matte)
        #expect(!prepared.hadAlpha && prepared.rgb.shape == [1, 512, 512, 3])
    }
}
