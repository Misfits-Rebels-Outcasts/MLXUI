import Foundation
import MLX
import Testing
@testable import MLXUIKit

struct TripoSplatFlowTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"] != nil))
    func referenceVelocityMatchesAcrossTheFullSequence() throws {
        let path = try #require(ProcessInfo.processInfo.environment["TRIPOSPLAT_WEIGHTS"])
        let model = try TripoSplatFlow(directory: URL(fileURLWithPath: path))
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/TripoSplat")
        func load(_ name: String) throws -> MLXArray {
            try MLX.loadArray(url: fixtures.appendingPathComponent(name + ".npy"))
        }
        let state = try TripoSplatFlow.State(latent: load("cube-latent"), camera: MLXArray.zeros([1, 1, 5]))
        let v = try model.velocity(state, time: 750, image: load("dino-patch-golden"),
                                   vae: load("vae-patch-golden")[0..., 0..<11, 0...])
        let sampled = v.latent.take(MLXArray(stride(from: 0, to: 8192, by: 31).map(Int32.init)), axis: 1)
        let expected = try load("flow-step-golden")
        let relativeError = sqrt(square(sampled.flattened() - expected[0..<sampled.size]).mean() /
                                 square(expected[0..<sampled.size]).mean())
        let cameraError = sqrt(square(v.camera.flattened() - expected[sampled.size...]).mean() /
                               square(expected[sampled.size...]).mean())
        let latentRMS = try MLXErrorGuard.item(relativeError, as: Float.self)
        let cameraRMS = try MLXErrorGuard.item(cameraError, as: Float.self)
        print("Flow reference relative RMS", latentRMS, "camera", cameraRMS)
        #expect(latentRMS < 0.02)
        #expect(cameraRMS < 0.02)
    }
}
