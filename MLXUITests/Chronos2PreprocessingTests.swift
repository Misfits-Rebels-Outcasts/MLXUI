import Foundation
import MLX
import MLXNN
import Testing
@testable import MLXUIKit

/// CH-4 — the pre- and post-processing against the CH-3 reference fixtures. These tests need no weights.
///
/// Reference: `chronos-forecasting` 2.3.2, `chronos/chronos2/model.py` (`_prepare_patched_context`,
/// `_prepare_patched_future`, `Chronos2Model.forward`) and `chronos/chronos_bolt.py` (`InstanceNorm`, `Patch`).
/// The fixtures record torch's fp32 CPU arithmetic; the port is fp32 MLX, so the stated max |Δ| bounds are
/// floating-point noise, not model error.
struct Chronos2PreprocessingTests {

    /// Stated max |Δ| for the scaled input and patch features (fp32 CPU reference vs fp32 MLX).
    private static let scaledTolerance: Float = 1e-4
    /// Stated relative max |Δ| for the quantiles after the inverse transform (they can be ~1e9). The fixtures are
    /// torch's fp32 CPU arithmetic; the port is fp32 MLX, and the measured worst case is 1.5e-05 (h=1024 on case a).
    private static let relativeTolerance: Float = 5e-5

    private func config() throws -> Chronos2Config {
        try Chronos2Config(data: Data(
            contentsOf: Chronos2Fixtures.directory.appendingPathComponent("config-Chronos2.json")))
    }

    /// Compare one intermediate against its fixture node, printing and recording the measured max |Δ|.
    @discardableResult
    private func compare(
        _ actual: MLXArray, case caseName: String, _ keys: [String], label: String,
        tolerance: Float
    ) throws -> Float {
        let shape = try Chronos2Fixtures.shape(caseName, keys)
        let reshaped = actual.reshaped(shape)
        #expect(reshaped.shape == shape, "\(label): \(reshaped.shape) vs \(shape)")
        let difference = try Chronos2Fixtures.maxDifference(reshaped, file: try Chronos2Fixtures.file(for: caseName, keys))
        let line = String(format: "CHRONOS PREPROCESS %@[%@] max |Δ| = %.3e", label, caseName, difference)
        print(line)
        Chronos2Fixtures.record(line)
        #expect(difference <= tolerance, "\(label)[\(caseName)]: max |Δ| \(difference) > \(tolerance)")
        return difference
    }

    /// The relative max |Δ| on an array whose values can be large: `|Δ| / max(1, |reference|)`.
    private func compareRelative(
        _ actual: MLXArray, case caseName: String, _ keys: [String], label: String,
        tolerance: Float
    ) throws -> Float {
        let shape = try Chronos2Fixtures.shape(caseName, keys)
        let reshaped = actual.reshaped(shape)
        let values = try MLXErrorGuard.read(reshaped.asType(.float32), as: Float.self)
        let reference = try Chronos2Fixtures.floats(try Chronos2Fixtures.file(for: caseName, keys))
        #expect(values.count == reference.count, "\(label): count \(values.count) vs \(reference.count)")
        var worst: Float = 0
        for (value, expected) in zip(values, reference) {
            let scale = max(1, abs(expected))
            worst = max(worst, abs(value - expected) / scale)
        }
        let line = String(format: "CHRONOS POSTPROCESS %@[%@] relative max |Δ| = %.3e", label, caseName, worst)
        print(line)
        Chronos2Fixtures.record(line)
        #expect(worst <= tolerance, "\(label)[\(caseName)]: relative max |Δ| \(worst) > \(tolerance)")
        return worst
    }

    // MARK: - The scaling, patching and time encoding (Trap 1)

    @Test func caseAIntermediatesMatchTheReference() throws {
        let (context, mask) = try Chronos2Fixtures.input("a")
        let prepared = try Chronos2Preprocessor.prepare(context: context, mask: mask, config: try config())

        try compare(prepared.scaledContext, case: "a", ["intermediates", "scaled_context"],
                    label: "scaled_context", tolerance: Self.scaledTolerance)
        try compare(prepared.loc, case: "a", ["intermediates", "loc"], label: "loc",
                    tolerance: Self.scaledTolerance)
        try compare(prepared.scale, case: "a", ["intermediates", "scale"], label: "scale",
                    tolerance: Self.scaledTolerance)
        try compare(prepared.patchedContext, case: "a", ["intermediates", "patched_context"],
                    label: "patched_context", tolerance: Self.scaledTolerance)
        try compare(prepared.patchedMask, case: "a", ["intermediates", "patched_mask"],
                    label: "patched_mask", tolerance: 0)
        try compare(prepared.attentionMask, case: "a", ["intermediates", "attention_mask"],
                    label: "attention_mask", tolerance: 0)
        try compare(prepared.timeEncoding, case: "a", ["intermediates", "context_time_enc"],
                    label: "context_time_enc", tolerance: Self.scaledTolerance)
        try compare(prepared.patchFeatures, case: "a", ["intermediates", "patch_features"],
                    label: "patch_features", tolerance: Self.scaledTolerance)
        #expect(prepared.numPatches == 3, "36 values left-pad to 3 patches of 16")
    }

    /// Trap 5: the constant series is scaled by the reference's `eps = 1e-5` (scale is zero, not NaN or 1).
    @Test func constantSeriesScalesWithTheReferenceEpsilon() throws {
        let (context, mask) = try Chronos2Fixtures.input("c_constant")
        let prepared = try Chronos2Preprocessor.prepare(context: context, mask: mask, config: try config())
        let scale = try MLXErrorGuard.read(prepared.scale, as: Float.self)
        let scaled = try MLXErrorGuard.read(prepared.scaledContext, as: Float.self)
        #expect(scale == [Chronos2Preprocessor.scalingEpsilon], "constant series: scale \(scale)")
        #expect(scaled.allSatisfy { $0 == 0 }, "arcsinh(0) is exactly 0")
    }

    /// Trap 5: runs of gaps and a series ending in a gap — the patch masks and attention masks follow the
    /// reference's `patched_mask.sum(-1) > 0` rule.
    @Test func gapsProduceTheReferenceMasks() throws {
        let config = try config()
        let (gapsContext, gapsMask) = try Chronos2Fixtures.input("c_gaps")
        let gaps = try Chronos2Preprocessor.prepare(context: gapsContext, mask: gapsMask, config: config)
        let observed = try MLXErrorGuard.read(gapsMask, as: Float.self)
        #expect(observed.contains(0), "the fixture has missing values")
        let attention = try MLXErrorGuard.read(gaps.attentionMask, as: Float.self)
        #expect(attention.contains(0), "a fully missing patch is masked out of attention")

        let (trailingContext, trailingMask) = try Chronos2Fixtures.input("c_trailing_gap")
        let trailing = try Chronos2Preprocessor.prepare(
            context: trailingContext, mask: trailingMask, config: config)
        let trailingAttention = try MLXErrorGuard.read(trailing.attentionMask, as: Float.self)
        #expect(trailingAttention.last == 1, "the last patch still holds observed values before the trailing gap")
        let patchedMaskValues = try MLXErrorGuard.read(trailing.patchedMask, as: Float.self)
        let patchSize = try config.inputPatchSize
        let lastPatch = patchedMaskValues.suffix(patchSize)
        #expect(lastPatch.suffix(6).allSatisfy { $0 == 0 }, "the trailing six values are the gap")
    }

    /// Trap 4: a 9,000-value series is cut to its LAST 8,192 values, then left-padded to 512 patches.
    @Test func longSeriesKeepsTheLast8192Values() throws {
        let config = try config()
        let (context, mask) = try Chronos2Fixtures.input("d_long")
        #expect(context.dim(1) == 9000)
        let prepared = try Chronos2Preprocessor.prepare(context: context, mask: mask, config: config)
        #expect(prepared.numPatches == 512)
        #expect(prepared.scaledContext.dim(1) == 8192)
        // The kept window starts at raw index 9000 - 8192 = 808, so the first scaled value must match it.
        let raw = try MLXErrorGuard.read(context, as: Float.self)
        let scaled = try MLXErrorGuard.read(prepared.scaledContext, as: Float.self)
        let loc = try MLXErrorGuard.read(prepared.loc, as: Float.self)[0]
        let scale = try MLXErrorGuard.read(prepared.scale, as: Float.self)[0]
        let expected = asinh((raw[808] - loc) / scale)
        #expect(abs(scaled[0] - expected) <= Self.scaledTolerance, "first kept value \(scaled[0]) vs \(expected)")
    }

    /// The future time encoding continues the context's: the last context step is -1 / scale, the first future
    /// step is 0; patch values and their mask are zero (there are no future covariates in v1).
    @Test func futureFeaturesContinueTheTimeEncoding() throws {
        let config = try config()
        let features = Chronos2Preprocessor.futureFeatures(batchSize: 1, outputPatches: 2, config: config)
        #expect(features.shape == [1, 2, config.inputPatchSize * 3])
        let values = try MLXErrorGuard.read(features, as: Float.self)
        let patchSize = config.inputPatchSize
        let stride = config.inputPatchSize * 3
        #expect(values[0] == 0, "first future time step")
        #expect(abs(values[stride] - Float(patchSize) / Float(config.timeEncodingScale)) <= 1e-7,
                "second patch's first future step")
        for patch in 0 ..< 2 {
            for position in 0 ..< patchSize {
                let index = patch * stride + position
                #expect(values[index + patchSize] == 0, "future patch values are zero")
                #expect(values[index + patchSize * 2] == 0, "future patch mask is zero")
            }
        }
    }

    // MARK: - The inverse transform and slicing (Trap 1)

    @Test func postprocessingInvertsTheScalingAndSlicesTheHorizon() throws {
        let (_, _) = try Chronos2Fixtures.input("a")
        let locNode = try Chronos2Fixtures.shape("a", ["intermediates", "loc"])
        let loc = try Chronos2Fixtures.array(
            try Chronos2Fixtures.file(for: "a", ["intermediates", "loc"]),
            shape: locNode).reshaped(1, 1)
        let scale = try Chronos2Fixtures.array(
            try Chronos2Fixtures.file(for: "a", ["intermediates", "scale"]),
            shape: try Chronos2Fixtures.shape("a", ["intermediates", "scale"])).reshaped(1, 1)

        for horizon in [1, 12, 1024] {
            let key = String(horizon)
            let raw = try Chronos2Fixtures.array("a", ["horizons", key, "head_raw"], addingBatch: true)
            let quantiles = Chronos2Postprocessor.quantiles(
                rawHead: raw, loc: loc, scale: scale, horizon: horizon, useArcsinh: true)
            try compareRelative(
                quantiles, case: "a", ["horizons", key, "quantiles"],
                label: "quantiles h=\(horizon)", tolerance: Self.relativeTolerance)
        }
    }

    // MARK: - The config is the pinned reference config

    @Test func configMatchesThePinnedCheckpoint() throws {
        let config = try config()
        #expect(config.architectures == ["Chronos2Model"])
        #expect(config.modelType == "t5")
        #expect(config.dModel == 768)
        #expect(config.dKV == 64)
        #expect(config.dFF == 3072)
        #expect(config.numLayers == 12)
        #expect(config.numHeads == 12)
        #expect(config.layerNormEpsilon == 1e-6)
        #expect(config.ropeTheta == 10000)
        #expect(config.contextLength == 8192)
        #expect(config.inputPatchSize == 16)
        #expect(config.outputPatchSize == 16)
        #expect(config.maxOutputPatches == 64)
        #expect(config.maximumHorizon == 1024)
        #expect(config.timeEncodingScale == 8192)
        #expect(config.useArcsinh)
        #expect(config.useRegToken)
        #expect(config.quantiles.count == 21)
        #expect(config.quantiles == ForecastRequest.modelQuantileLevels)
        // Trap 4: ceil(horizon / 16), capped at 64 output patches.
        for (horizon, patches) in [(1, 1), (12, 1), (16, 1), (17, 2), (64, 4), (1000, 63), (1024, 64)] {
            #expect(config.outputPatches(for: horizon) == patches, "horizon \(horizon)")
        }
        #expect(config.outputPatches(for: 1025) == 64, "the cap; the request layer refuses > 1024 first")
    }

    /// The published checkpoint's parameter inventory: 170 tensors, 119,477,664 fp32 parameters.
    @Test func publishedParameterInventoryMatchesTheCheckpoint() throws {
        let tensors = try Chronos2Fixtures.tensorNames()
        #expect(tensors.count == Chronos2Model.checkpointTensorCount)
        let names = tensors.compactMap { $0["name"] as? String }
        let model = Chronos2Model(config: try config())
        let parameterKeys = Set(model.parameters().flattened().map(\.0))
        for name in names {
            let key = Chronos2Weights.moduleKey(published: name)
            #expect(parameterKeys.contains(key), "published tensor '\(name)' maps to '\(key)', which is not a parameter")
        }
        #expect(model.parameterCount == Chronos2Model.publishedParameterCount)
        #expect(parameterKeys.count == Chronos2Model.checkpointTensorCount)
    }
}
