import Foundation
import MLX

/// One prepared input for `Chronos2Model`, plus the intermediates the pre- and post-processing tests check.
///
/// Layouts follow the reference (`chronos/chronos2/model.py::_prepare_patched_context`), with the batch axis first:
/// `scaledContext [b, L]`, `patchedContext [b, n, P]`, `patchedMask [b, n, P]`, `attentionMask [b, n]`,
/// `timeEncoding [b, n, P]`, `patchFeatures [b, n, 3P]`, `loc`/`scale [b, 1]`.
nonisolated struct Chronos2Prepared: @unchecked Sendable {
    let scaledContext: MLXArray
    let patchedContext: MLXArray
    let patchedMask: MLXArray
    let attentionMask: MLXArray
    let timeEncoding: MLXArray
    let patchFeatures: MLXArray
    let loc: MLXArray
    let scale: MLXArray
    let numPatches: Int
}

/// CH-4 — the reference's pre-processing, ported line by line from
/// `chronos/chronos2/model.py::Chronos2Model._prepare_patched_context` / `_prepare_patched_future` and
/// `chronos/chronos_bolt.py::InstanceNorm` / `Patch` at `chronos-forecasting` 2.3.2.
///
/// The pipeline, in the reference's order:
/// 1. keep the **last** `context_length` values (line: `context[..., -self.chronos_config.context_length:]`);
/// 2. robust scaling: `loc` = mean of the observed values, `scale` = their standard deviation, both over the
///    observed values only, with `scale == 0` replaced by `1e-5` (`InstanceNorm.forward`), then `arcsinh`;
/// 3. left-pad to a whole number of 16-step patches with NaN (missing), zero every masked position, and build
///    the per-patch attention mask (`patched_mask.sum(-1) > 0`);
/// 4. the time encoding `arange(-n_patches * 16, 0) / time_encoding_scale`, one value per patched step;
/// 5. concatenate `[time encoding, patch values, patch mask]` into the 48-wide input of the patch embedding.
///
/// Everything is synchronous MLX work on the calling thread (the model shell evaluates before any array is read).
nonisolated enum Chronos2Preprocessor {

    /// `InstanceNorm(eps=1e-5)` — the reference's `self.eps`, used when a constant series makes `scale` zero.
    static let scalingEpsilon: Float = 1e-5

    /// Prepare one batch of raw contexts.
    ///
    /// - `context`: `[b, L]` float32, NaN where the value is missing (a finite value at a masked position is
    ///   ignored, exactly as the reference's NaN context would be);
    /// - `mask`: `[b, L]` 1.0/0.0.
    static func prepare(context: MLXArray, mask: MLXArray, config: Chronos2Config) throws -> Chronos2Prepared {
        guard context.ndim == 2, mask.shape == context.shape, context.dim(0) > 0, context.dim(1) > 0 else {
            throw Chronos2Error.badInput(
                "expected a [batch, length] context and a same-shaped mask, got \(context.shape) and \(mask.shape)")
        }
        let batch = context.dim(0)
        var values = context.asType(.float32)
        var validity = mask.asType(.float32)

        // 1. Truncate to the model's context length — the LAST values, never the first.
        var length = values.dim(1)
        if length > config.contextLength {
            let start = length - config.contextLength
            values = values[0..., start ..< length]
            validity = validity[0..., start ..< length]
            length = config.contextLength
        }

        // 2. `InstanceNorm.forward`: mean and standard deviation over the observed values only.
        let counts = validity.sum(axis: -1)                                  // [b]
        let safeCounts = maximum(counts, MLXArray(Float(1))).expandedDimensions(axis: -1)
        let observed = MLX.where(validity .> 0, values, MLXArray(Float(0)))
        let mean = observed.sum(axis: -1, keepDims: true) / safeCounts      // [b, 1]
        let hasValues = (counts .> 0).expandedDimensions(axis: -1)
        let loc = MLX.where(hasValues, mean, MLXArray(Float(0)))
        let centered = MLX.where(validity .> 0, values - loc, MLXArray(Float(0)))
        let variance = (centered * centered).sum(axis: -1, keepDims: true) / safeCounts
        let rawScale = sqrt(variance)
        // nan_to_num(scale, nan=1.0) then where(scale == 0, eps, scale), as the reference does.
        let scale = MLX.where(
            hasValues,
            MLX.where(rawScale .== 0, MLXArray(scalingEpsilon), rawScale),
            MLXArray(Float(1)))

        var scaled = (values - loc) / scale
        if config.useArcsinh { scaled = asinh(scaled) }
        // The reference's missing entries are NaN; they are zeroed after patching. Force that here so a finite
        // value at a masked position cannot leak into a patch.
        scaled = MLX.where(validity .> 0, scaled, MLXArray(Float.nan))

        // 3. `Patch`: left-pad with NaN to a multiple of the patch size, then unmask-and-zero.
        let patchSize = config.inputPatchSize
        let remainder = length % patchSize
        let padWidth = remainder == 0 ? 0 : patchSize - remainder
        let patches = (length + padWidth) / patchSize
        var paddedValues = scaled
        var paddedMask = validity
        if padWidth > 0 {
            let padValues = MLXArray.full([batch, padWidth], values: MLXArray(Float.nan))
            let padMask = MLXArray.zeros([batch, padWidth])
            paddedValues = concatenated([padValues, paddedValues], axis: -1)
            paddedMask = concatenated([padMask, paddedMask], axis: -1)
        }
        let rawPatches = paddedValues.reshaped(batch, patches, patchSize)
        let patchedMask = paddedMask.reshaped(batch, patches, patchSize)
        let patchedContext = MLX.where(patchedMask .> 0, rawPatches, MLXArray(Float(0)))
        let attentionMask = (patchedMask.sum(axis: -1) .> 0).asType(.float32)  // [b, n]

        // 4. Context time encoding: the patched window's steps are [-n*P, ..., -1] / time_encoding_scale.
        let timeEncoding = broadcast(
            (MLXArray.arange(-patches * patchSize, 0).asType(.float32)
                / MLXArray(Float(config.timeEncodingScale))).reshaped(1, patches, patchSize),
            to: [batch, patches, patchSize])

        // 5. [time encoding, patch, patch mask] along the feature axis.
        let patchFeatures = concatenated([timeEncoding, patchedContext, patchedMask], axis: -1)

        return Chronos2Prepared(
            scaledContext: scaled,
            patchedContext: patchedContext,
            patchedMask: patchedMask,
            attentionMask: attentionMask,
            timeEncoding: timeEncoding,
            patchFeatures: patchFeatures,
            loc: loc,
            scale: scale,
            numPatches: patches)
    }

    /// `_prepare_patched_future` with no covariates: the future patches are [time encoding, zeros, zeros].
    ///
    /// The future time encoding is `arange(0, n_output_patches * 16) / time_encoding_scale` — it continues the
    /// context encoding, whose last value is `-1 / scale`.
    static func futureFeatures(batchSize: Int, outputPatches: Int, config: Chronos2Config) -> MLXArray {
        let patchSize = config.outputPatchSize
        let steps = outputPatches * patchSize
        let timeEncoding = broadcast(
            (MLXArray.arange(0, steps).asType(.float32) / MLXArray(Float(config.timeEncodingScale)))
                .reshaped(1, outputPatches, patchSize),
            to: [batchSize, outputPatches, patchSize])
        let zeros = MLXArray.zeros([batchSize, outputPatches, patchSize])
        return concatenated([timeEncoding, zeros, zeros], axis: -1)
    }
}
