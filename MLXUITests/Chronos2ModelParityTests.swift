import Foundation
import MLX
import Testing
@testable import MLXUIKit

/// CH-5 — the whole network against the CH-3 fixtures on the real published weights.
///
/// Real-weights suites are opt-in (`MLXUI_TEST_CHRONOS=1` + `MLXUI_TEST_CHRONOS_DIR`), the
/// `SAMAudioRealLoadTests` pattern: a skipped suite is not evidence.
@Suite(.enabled(if: Chronos2RealLoad.canRun, "needs MLXUI_TEST_CHRONOS=1 and MLXUI_TEST_CHRONOS_DIR"))
struct Chronos2ModelParityTests {

    /// Stated max relative |Δ| for hidden states, the raw head and the final quantiles. The fixtures are torch's
    /// fp32 CPU arithmetic; the port is fp32 MLX, so only floating-point ordering differs (measured values are
    /// printed by every assertion and recorded for the PR).
    private static let relativeTolerance: Float = 1e-4

    private func loaded() throws -> Chronos2Model.Loaded {
        try Chronos2Model.load(directory: try #require(Chronos2RealLoad.directory))
    }

    private func reference(_ caseName: String, _ keys: [String]) throws -> [Float] {
        try Chronos2Fixtures.floats(try Chronos2Fixtures.file(for: caseName, keys))
    }

    /// Relative max |Δ| against a fixture: `max |Δ| / max(1e-6, max |reference|)`.
    private func relativeDifference(_ actual: MLXArray, reference: [Float]) throws -> (max: Float, relative: Float) {
        let values = try MLXErrorGuard.read(actual.asType(.float32), as: Float.self)
        guard values.count == reference.count else {
            throw Chronos2Error.badInput("count \(values.count) vs reference \(reference.count)")
        }
        let maxDelta = zip(values, reference).map { abs($0 - $1) }.max() ?? .infinity
        let magnitude = max(1e-6, reference.map { abs($0) }.max() ?? 0)
        return (maxDelta, maxDelta / magnitude)
    }

    private func compare(
        _ actual: MLXArray, case caseName: String, _ keys: [String], label: String
    ) throws -> Float {
        let shape = try Chronos2Fixtures.shape(caseName, keys)
        let reshaped = actual.reshaped(shape)
        #expect(reshaped.shape == shape, "\(label): \(reshaped.shape) vs \(shape)")
        let (maxDelta, relative) = try relativeDifference(
            reshaped, reference: try reference(caseName, keys))
        let line = String(format: "CHRONOS PARITY %@[%@] max |Δ| = %.3e (relative %.3e)",
                          label, caseName, maxDelta, relative)
        print(line)
        Chronos2Fixtures.record(line)
        #expect(relative <= Self.relativeTolerance, "\(label)[\(caseName)]: relative max |Δ| \(relative)")
        return relative
    }

    /// Compare the quantiles for one case at one horizon.
    @discardableResult
    /// The model returns whole output patches; the fixture's `quantiles` node is sliced to the horizon already
    /// (`pipeline.py:714-716`: `[..., :prediction_length]`), so slice the same way before comparing.
    private func horizonSlice(_ predictions: MLXArray, horizon: Int) -> MLXArray {
        predictions[0..., 0..., 0 ..< horizon]
    }

    private func compareQuantiles(
        _ model: Chronos2Model, case caseName: String, horizon: Int, context: MLXArray, mask: MLXArray
    ) throws -> Float {
        let config = model.config
        let output = try model.quantilePredictions(
            context: context, mask: mask, numOutputPatches: config.outputPatches(for: horizon))
        #expect(output.numOutputPatches == config.outputPatches(for: horizon), "\(caseName) h=\(horizon) patch count")
        return try compare(
            horizonSlice(output.quantilePreds, horizon: horizon),
            case: caseName, ["horizons", String(horizon), "quantiles"],
            label: "quantiles h=\(horizon)")
    }

    // MARK: - The strict loader (Trap 7)

    @Test func checkpointLoadsAllPublishedTensorsStrictly() throws {
        let directory = try #require(Chronos2RealLoad.directory)
        let weights = try Chronos2Weights.loadArrays(directory: directory)
        #expect(weights.count == Chronos2Model.checkpointTensorCount)
        let loaded = try loaded()
        #expect(loaded.model.parameterCount == Chronos2Model.publishedParameterCount,
                "the card's 119,477,664 fp32 parameters")

        // A port that silently skips a tensor must fail by name: removing the register token is the Trap-7 case.
        var broken = weights
        broken.removeValue(forKey: "shared.weight")
        #expect(throws: Chronos2Error.self) {
            _ = try Chronos2Weights.install(weights: broken, into: Chronos2Model(config: loaded.config))
        }
        var extra = weights
        extra["not.a.tensor"] = MLXArray.zeros([1])
        #expect(throws: Chronos2Error.self) {
            _ = try Chronos2Weights.install(weights: extra, into: Chronos2Model(config: loaded.config))
        }
    }

    // MARK: - Layer-by-layer parity (Traps 2, 3, 4)

    /// Every preprocessing intermediate, every encoder block's hidden state, the final hidden state, the raw head
    /// output and the final quantiles for case (a). h=1 and h=12 are the same 5-token forward; h=1024 is the
    /// 68-token one, so a position/mask mistake in the long sequence shows up here.
    @Test func everyBlockAndTheHeadMatchTheReference() throws {
        let loaded = try loaded()
        let (context, mask) = try Chronos2Fixtures.input("a")
        for horizon in [1, 12, 1024] {
            let key = String(horizon)
            let output = try loaded.model.quantilePredictions(
                context: context, mask: mask,
                numOutputPatches: loaded.config.outputPatches(for: horizon), capture: true)

            try compare(output.prepared.scaledContext, case: "a", ["intermediates", "scaled_context"],
                        label: "scaled_context")
            try compare(output.prepared.patchedContext, case: "a", ["intermediates", "patched_context"],
                        label: "patched_context")
            try compare(output.prepared.patchFeatures, case: "a", ["intermediates", "patch_features"],
                        label: "patch_features")

            if horizon == 1 {
                try compare(try #require(output.inputEmbeds), case: "a", ["horizons", key, "input_embeds"],
                            label: "input_embeds h=1")
                try compare(try #require(output.futureEmbeds), case: "a", ["horizons", key, "future_embeds"],
                            label: "future_embeds h=1")
            }

            // The block hidden states are one stacked fixture tensor [12, seq, 768].
            let blocks = try #require(output.blockHidden)
            #expect(blocks.count == loaded.config.numLayers)
            let stacked = stacked(blocks, axis: 0)
            try compare(stacked, case: "a", ["horizons", key, "block_hidden"],
                        label: "block_hidden h=\(horizon)")
            try compare(try #require(output.finalHidden), case: "a", ["horizons", key, "final_hidden"],
                        label: "final_hidden h=\(horizon)")
            try compare(output.rawHead, case: "a", ["horizons", key, "head_raw"],
                        label: "head_raw h=\(horizon)")
            try compare(horizonSlice(output.quantilePreds, horizon: horizon), case: "a",
                        ["horizons", key, "quantiles"], label: "quantiles h=\(horizon)")
        }
    }

    /// Trap 4: output patch counts 1, 1, 1, 2, 4, 63 and 64 for the horizons the issue names.
    @Test func everyHorizonMatchesTheReference() throws {
        let loaded = try loaded()
        let (context, mask) = try Chronos2Fixtures.input("a")
        for horizon in [1, 12, 16, 17, 64, 1000, 1024] {
            try compareQuantiles(loaded.model, case: "a", horizon: horizon, context: context, mask: mask)
        }
    }

    /// Cases (b), (c) and (d) at horizon 64: daily season, the Trap-5 edge series and the 9,000-value truncation.
    @Test func edgeCaseQuantilesMatchTheReference() throws {
        let loaded = try loaded()
        for caseName in ["b", "c_constant", "c_gaps", "c_trailing_gap", "c_spike", "c_large", "c_negative", "c_short", "d_long"] {
            let (context, mask) = try Chronos2Fixtures.input(caseName)
            try compareQuantiles(loaded.model, case: caseName, horizon: 64, context: context, mask: mask)
        }
    }

    /// Trap 2: group attention runs even for a group of one. Two different series in two groups of one give each
    /// the same result as running it alone; the same two series in ONE group mix, which proves the layer is live.
    @Test func twoSeriesInTwoGroupsOfOneMatchRunningEachAlone() throws {
        let loaded = try loaded()
        let (bContext, _) = try Chronos2Fixtures.input("b")
        let base = try MLXErrorGuard.read(bContext, as: Float.self)          // 500 values, no missing
        let seriesA = Array(base.prefix(500))
        let seriesB = base.prefix(500).map { $0 * -0.5 + 3.0 }
        let batch = stacked([
            MLXArray(seriesA),
            MLXArray(seriesB),
        ], axis: 0)   // [2, 500]
        let mask = MLXArray.ones([2, 500])

        let aloneA = try loaded.model.quantilePredictions(
            context: MLXArray(seriesA).reshaped(1, 500), mask: MLXArray.ones([1, 500]),
            numOutputPatches: 4).quantilePreds
        let aloneB = try loaded.model.quantilePredictions(
            context: MLXArray(seriesB).reshaped(1, 500), mask: MLXArray.ones([1, 500]),
            numOutputPatches: 4).quantilePreds
        let independent = try loaded.model.quantilePredictions(
            context: batch, mask: mask, numOutputPatches: 4, groupIDs: [0, 1]).quantilePreds
        let mixed = try loaded.model.quantilePredictions(
            context: batch, mask: mask, numOutputPatches: 4, groupIDs: [0, 0]).quantilePreds

        let independentA = independent[0...0, 0..., 0...]
        let independentB = independent[1...2, 0..., 0...]
        let (deltaA, relativeA) = try relativeDifference(
            independentA, reference: try MLXErrorGuard.read(aloneA, as: Float.self))
        let (deltaB, relativeB) = try relativeDifference(
            independentB, reference: try MLXErrorGuard.read(aloneB, as: Float.self))
        let line = String(
            format: "CHRONOS PARITY group-isolation A max |Δ| = %.3e (relative %.3e); B max |Δ| = %.3e (relative %.3e)",
            deltaA, relativeA, deltaB, relativeB)
        print(line)
        Chronos2Fixtures.record(line)
        #expect(relativeA <= Self.relativeTolerance, "group of one: A relative max |Δ| \(relativeA)")
        #expect(relativeB <= Self.relativeTolerance, "group of one: B relative max |Δ| \(relativeB)")

        // Same group: the two series share information, so the result must move away from either alone.
        let mixedA = try MLXErrorGuard.read(mixed[0...0, 0..., 0...], as: Float.self)
        let aloneValues = try MLXErrorGuard.read(aloneA, as: Float.self)
        let movement = zip(mixedA, aloneValues).map { abs($0 - $1) }.max() ?? 0
        #expect(movement > 1e-3, "group attention must mix series that share a group (moved \(movement))")
    }

    /// Trap 1: the preprocessing intermediates the model uses, compared to the fixture, are the same ones the
    /// no-weights suite checks — here additionally on the real weights' forward path.
    @Test func scalingIntermediatesAreTheReferenceOnes() throws {
        let loaded = try loaded()
        let (context, mask) = try Chronos2Fixtures.input("a")
        let output = try loaded.model.quantilePredictions(
            context: context, mask: mask, numOutputPatches: 1, capture: true)
        try compare(output.prepared.loc, case: "a", ["intermediates", "loc"], label: "loc")
        try compare(output.prepared.scale, case: "a", ["intermediates", "scale"], label: "scale")
        try compare(output.prepared.attentionMask, case: "a", ["intermediates", "attention_mask"],
                    label: "attention_mask")
        try compare(output.prepared.timeEncoding, case: "a", ["intermediates", "context_time_enc"],
                    label: "context_time_enc")
    }
}
