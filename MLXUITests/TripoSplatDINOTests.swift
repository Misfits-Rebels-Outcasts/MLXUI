import Foundation
import MLX
import Testing
@testable import MLXUIKit

struct TripoSplatDINOTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"] != nil))
    func rectangularRGBMatchesReference() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"])
        let encoder = try TripoSplatDINOEncoder(directory: URL(fileURLWithPath: path))
        let pixels = (0..<(32 * 48 * 3)).map { Float($0 % 251) / 250 }
        let features = try encoder.encode(rgb: MLXArray(pixels).reshaped(1, 32, 48, 3))
        try #require(features.shape == [1, 11, 1280])
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat/dino-patch-golden.npy")
        let expected = try MLX.loadArray(url: fixture)
        let error = sqrt(square(features - expected).mean() / square(expected).mean())
        let relativeRMS = try MLXErrorGuard.item(error, as: Float.self)
        print("DINOv3 reference relative RMS", relativeRMS)
        #expect(relativeRMS < 0.01)
    }
}
