import Foundation
import MLX
import Testing
@testable import MLXUIKit

struct TripoSplatVAETests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_VAE_DIRECTORY"] != nil))
    func publisherEncoderMatchesReference() throws {
        let root = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_VAE_DIRECTORY"])
        let encoder = try TripoSplatVAEEncoder(directory: URL(fileURLWithPath: root))
        let pixels = (0..<(64 * 96 * 3)).map { Float($0 % 251) / 250 }
        let features = try encoder.encode(rgb: MLXArray(pixels).reshaped(1, 64, 96, 3))
        try #require(features.shape == [1, 24, 128])
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat/vae-patch-golden.npy")
        let expected = try MLX.loadArray(url: fixture)
        let error = sqrt(square(features - expected).mean() / square(expected).mean())
        let relativeRMS = try MLXErrorGuard.item(error, as: Float.self)
        print("Publisher VAE reference relative RMS", relativeRMS)
        #expect(relativeRMS < 0.01)
    }
}
