import Foundation
import MLX

/// TRELLIS.2's `FlowEulerGuidanceIntervalSampler` (AM4b), as the reference `_flow_euler_sample_*`: a rescaled Euler
/// schedule from t = 1 to 0, classifier-free guidance against an all-zero image condition inside the guidance interval,
/// and guidance rescale on the predicted x₀.
nonisolated struct Trellis2Sampler: Sendable, Equatable {
    var steps: Int
    var rescaleT: Float
    var guidanceStrength: Float
    var guidanceRescale: Float
    var guidanceInterval: ClosedRange<Float>
    var sigmaMin: Float = 1e-5

    /// Reads `pipeline.json`'s `args.<key>.args` (`sparse_structure_sampler`, `shape_slat_sampler`,
    /// `tex_slat_sampler`) and refuses a sampler other than `FlowEulerGuidanceIntervalSampler`.
    init(pipeline: [String: Any], key: String) throws {
        func fail(_ what: String) -> Trellis2Weights.InvalidCheckpoint {
            Trellis2Weights.InvalidCheckpoint(message: "TRELLIS.2 pipeline.json: \(key) has unsupported \(what)")
        }
        guard let section = (pipeline["args"] as? [String: Any])?[key] as? [String: Any] else { throw fail("layout") }
        guard section["name"] as? String == "FlowEulerGuidanceIntervalSampler" else { throw fail("name") }
        let sampler = section["args"] as? [String: Any] ?? [:]
        let params = section["params"] as? [String: Any] ?? [:]
        func number(_ key: String, _ dict: [String: Any]) -> Float? { (dict[key] as? NSNumber)?.floatValue }
        sigmaMin = number("sigma_min", sampler) ?? 1e-5
        guard let steps = params["steps"] as? Int, steps > 0 else { throw fail("steps") }
        guard let strength = number("guidance_strength", params) else { throw fail("guidance_strength") }
        guard let interval = params["guidance_interval"] as? [NSNumber], interval.count == 2,
              interval[0].floatValue <= interval[1].floatValue else { throw fail("guidance_interval") }
        self.steps = steps
        rescaleT = number("rescale_t", params) ?? 1
        guidanceStrength = strength
        guidanceRescale = number("guidance_rescale", params) ?? 0
        guidanceInterval = interval[0].floatValue...interval[1].floatValue
        guard rescaleT > 0 else { throw fail("rescale_t") }
    }

    init(steps: Int, rescaleT: Float, guidanceStrength: Float, guidanceRescale: Float,
         guidanceInterval: ClosedRange<Float>, sigmaMin: Float = 1e-5) {
        self.steps = steps
        self.rescaleT = rescaleT
        self.guidanceStrength = guidanceStrength
        self.guidanceRescale = guidanceRescale
        self.guidanceInterval = guidanceInterval
        self.sigmaMin = sigmaMin
    }

    /// `(t, t_prev)` pairs: `linspace(1, 0, steps+1)`, rescaled as `r·t / (1 + (r−1)·t)`. Computed in Double, as numpy.
    var schedule: [(Float, Float)] {
        let r = Double(rescaleT)
        let seq = (0...steps).map { index -> Double in
            let t = 1 - Double(index) / Double(steps)
            return r * t / (1 + (r - 1) * t)
        }
        return (0..<steps).map { (Float(seq[$0]), Float(seq[$0 + 1])) }
    }

    /// `predict(sample, t, cond)` is the model's velocity. `axes` are the axes the guidance-rescale std runs over
    /// (all but the batch axis for the dense structure; the token axis for SLat features).
    func sample(_ noise: MLXArray, cond: MLXArray, stdAxes axes: [Int],
                progress: (Int) -> Void = { _ in },
                predict: (MLXArray, Float, MLXArray) throws -> MLXArray) throws -> MLXArray {
        let negative = MLXArray.zeros(like: cond)
        // Not cast: the reference draws BF16 noise and its first update promotes it to float32 (`sample - dt·v`).
        var x = noise
        for (index, (t, previous)) in schedule.enumerated() {
            try Task.checkCancellation()
            let strength = guidanceInterval.contains(t) ? guidanceStrength : 1
            let velocity: MLXArray
            if strength == 1 {
                velocity = try predict(x, t, cond)
            } else if strength == 0 {
                velocity = try predict(x, t, negative)
            } else {
                let positive = try predict(x, t, cond)
                let unconditioned = try predict(x, t, negative)
                let guided = strength * positive + (1 - strength) * unconditioned
                if guidanceRescale <= 0 {
                    velocity = guided
                } else {
                    let x0Positive = xStart(x, t, positive)
                    let x0Guided = xStart(x, t, guided)
                    let stdPositive = Self.std(x0Positive, axes: axes)
                    let stdGuided = maximum(Self.std(x0Guided, axes: axes), MLXArray(Float(1e-12)))
                    let x0 = guidanceRescale * (x0Guided * (stdPositive / stdGuided)) + (1 - guidanceRescale) * x0Guided
                    velocity = ((1 - sigmaMin) * x - x0) / (sigmaMin + (1 - sigmaMin) * t)
                }
            }
            x = x - (t - previous) * velocity
            try MLXErrorGuard.evaluate(x)
            progress(index + 1)
        }
        return x
    }

    private func xStart(_ x: MLXArray, _ t: Float, _ velocity: MLXArray) -> MLXArray {
        (1 - sigmaMin) * x - (sigmaMin + (1 - sigmaMin) * t) * velocity
    }

    /// Population std (numpy/MLX default, ddof 0).
    private static func std(_ x: MLXArray, axes: [Int]) -> MLXArray {
        sqrt(x.variance(axes: axes, keepDims: true))
    }
}
