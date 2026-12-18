import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// TRELLIS.2 AM4b: the three flow DiTs and the FlowEuler guidance-interval sampler.
struct Trellis2SamplerTests {
    static let pipelineJSON: [String: Any] = ["name": "Trellis2ImageTo3DPipeline", "args": [
        "sparse_structure_sampler": ["name": "FlowEulerGuidanceIntervalSampler", "args": ["sigma_min": 1e-5],
            "params": ["steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7, "guidance_interval": [0.6, 1.0], "rescale_t": 5.0]],
        "tex_slat_sampler": ["name": "SomethingElse", "args": [:], "params": [:]],
    ]]

    @Test func readsThePipelineSamplerAndRefusesOthers() throws {
        let s = try Trellis2Sampler(pipeline: Self.pipelineJSON, key: "sparse_structure_sampler")
        #expect(s.steps == 12 && s.rescaleT == 5 && s.guidanceStrength == 7.5 && s.guidanceRescale == 0.7)
        #expect(s.guidanceInterval == 0.6...1.0 && s.sigmaMin == 1e-5)
        #expect(throws: Trellis2Weights.InvalidCheckpoint.self) { try Trellis2Sampler(pipeline: Self.pipelineJSON, key: "tex_slat_sampler") }
    }

    /// numpy: `t = linspace(1, 0, 13); 5t / (1 + 4t)`.
    @Test func scheduleIsTheRescaledLinspace() {
        let s = Trellis2Sampler(steps: 12, rescaleT: 5, guidanceStrength: 7.5, guidanceRescale: 0.7, guidanceInterval: 0.6...1)
        let pairs = s.schedule
        #expect(pairs.count == 12)
        #expect(pairs.first?.0 == 1 && pairs.last?.1 == 0)
        #expect(abs(pairs[1].0 - Float(5.0 * (11.0 / 12) / (1 + 4 * (11.0 / 12)))) < 1e-7)
        // Guidance is active while the rescaled t ≥ 0.6, i.e. 5t/(1+4t) ≥ 0.6 ⇔ t ≥ 3/13: steps starting at k/12, k = 3…12.
        #expect(pairs.filter { s.guidanceInterval.contains($0.0) }.count == 10)
    }

    /// A constant-velocity model moves the sample by exactly the schedule's span (1 → 0), guided or not.
    @Test func eulerIntegratesAConstantVelocity() throws {
        let s = Trellis2Sampler(steps: 12, rescaleT: 3, guidanceStrength: 7.5, guidanceRescale: 0, guidanceInterval: 0.6...1)
        let start = MLXArray([Float(1), 2, 3])
        let end = try s.sample(start, cond: MLXArray.ones([1, 2, 4]), stdAxes: [0]) { x, _, _ in MLXArray.ones(like: x) }
        #expect(try MLXErrorGuard.item(abs(end - (start - 1)).max(), as: Float.self) < 1e-5)
    }
}

/// Real-weight parity against `RSI/trellis2-reference/flows/` (dumped by `dump_flows.py`, journal 2026-868). Set
/// `TEST_RUNNER_TRELLIS2_WEIGHTS` to a folder with `pipeline.json` and `ckpts/`, and `TEST_RUNNER_TRELLIS2_FLOW_REFERENCE`
/// to the dump. `TEST_RUNNER_TRELLIS2_FULL_SAMPLING=1` also runs the full 12-step samplers (several minutes).
struct Trellis2FlowTests {
    static let env = ProcessInfo.processInfo.environment
    static var weights: URL? { env["TRELLIS2_WEIGHTS"].map { URL(fileURLWithPath: $0) } }
    static var reference: URL? { env["TRELLIS2_FLOW_REFERENCE"].map { URL(fileURLWithPath: $0) } }
    static var ready: Bool { weights != nil && reference != nil }
    static var full: Bool { ready && env["TRELLIS2_FULL_SAMPLING"] == "1" }

    static func load(_ name: String) throws -> MLXArray {
        try MLX.loadArray(url: #require(reference).appendingPathComponent(name))
    }

    static func rms(_ a: MLXArray, _ b: MLXArray) throws -> Float {
        try MLXErrorGuard.item(sqrt(square(a.asType(.float32) - b).mean() / square(b).mean()), as: Float.self)
    }

    static func cond() throws -> MLXArray {
        try MLX.loadArray(url: #require(reference).appendingPathComponent("car-cond-512.npy"))
    }

    static func peak() -> String { String(format: "%.2f GB", Double(GPU.peakMemory) / 1e9) }

    @Test(.enabled(if: ready))
    func sparseStructureForwardMatches() throws {
        let model = try Trellis2FlowDiT(directory: #require(Self.weights), checkpoint: Trellis2Flows.sparseCheckpoint)
        let noise = try Self.load("ss-noise.npy").asType(.bfloat16)
        let tokens = noise.reshaped(8, 4096).transposed(1, 0)
        let out = try model(tokens, positions: Trellis2FlowDiT.gridPositions(resolution: 16), t: 1, cond: Self.cond())
        // The reference saved the output projection in token form, `[1, 4096, 8]`.
        let error = try Self.rms(out.reshaped(1, 4096, 8), Self.load("ss-forward-t1.npy"))
        print("TRELLIS2-FLOW sparse forward rms", error, Self.peak())
        #expect(error < 1e-3)
    }

    @Test(.enabled(if: ready))
    func slatForwardsMatch() throws {
        let directory = try #require(Self.weights)
        let coords = try Self.load("coords.npy")
        let shape = try Trellis2FlowDiT(directory: directory, checkpoint: Trellis2Flows.shapeCheckpoint)
        let shapeOut = try shape(Self.load("shape-noise.npy").asType(.bfloat16), positions: coords[0..., 1...], t: 1, cond: Self.cond())
        let shapeError = try Self.rms(shapeOut, Self.load("shape-forward-t1.npy"))
        print("TRELLIS2-FLOW shape forward rms", shapeError, "tokens", coords.dim(0), Self.peak())
        #expect(shapeError < 1e-3)
        let texture = try Trellis2FlowDiT(directory: directory, checkpoint: Trellis2Flows.textureCheckpoint)
        let flows = try Trellis2Flows(directory: directory)
        let normalizedShape = Trellis2Flows.normalize(try Self.load("shape-slat.npy"), mean: flows.pipeline.shapeMean,
                                                      std: flows.pipeline.shapeStd).asType(.bfloat16)
        let input = concatenated([try Self.load("tex-noise.npy").asType(.bfloat16), normalizedShape], axis: 1)
        let textureOut = try texture(input, positions: coords[0..., 1...], t: 1, cond: Self.cond())
        let textureError = try Self.rms(textureOut, Self.load("tex-forward-t1.npy"))
        print("TRELLIS2-FLOW texture forward rms", textureError, Self.peak())
        #expect(textureError < 1e-3)
    }

    @Test(.enabled(if: full))
    func fullSamplingMatchesPerStage() throws {
        let directory = try #require(Self.weights)
        let flows = try Trellis2Flows(directory: directory)
        let cond = try Self.cond()
        let coords = try Self.load("coords.npy")
        var clock = ContinuousClock.now
        GPU.resetPeakMemory()
        let latent = try flows.sparseStructure(noise: Self.load("ss-noise.npy").asType(.bfloat16), cond: cond)
        let sparseError = try Self.rms(latent, Self.load("ss-latent.npy"))
        print("TRELLIS2-FLOW sparse latent rms", sparseError, clock.duration(to: .now), Self.peak())
        clock = .now; GPU.resetPeakMemory()
        let shape = try flows.shape(coordinates: coords, noise: Self.load("shape-noise.npy").asType(.bfloat16), cond: cond)
        let shapeError = try Self.rms(shape, Self.load("shape-slat.npy"))
        print("TRELLIS2-FLOW shape slat rms", shapeError, clock.duration(to: .now), Self.peak())
        clock = .now; GPU.resetPeakMemory()
        // Texture from the reference's shape slat, so each stage is judged on its own.
        let texture = try flows.texture(coordinates: coords, shape: Self.load("shape-slat.npy"),
                                        noise: Self.load("tex-noise.npy").asType(.bfloat16),
                                        cond: cond)
        let textureError = try Self.rms(texture, Self.load("texture-slat.npy"))
        print("TRELLIS2-FLOW texture slat rms", textureError, clock.duration(to: .now), Self.peak())
        #expect(sparseError < 0.01)
        #expect(shapeError < 0.01)
        #expect(textureError < 0.01)
    }
}
