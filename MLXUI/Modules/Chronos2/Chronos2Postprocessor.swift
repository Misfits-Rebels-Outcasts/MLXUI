import Foundation
import MLX

/// CH-4 — the reference's post-processing, ported from `chronos/chronos2/model.py::Chronos2Model.forward`
/// (the `instance_norm.inverse` call before returning) and `chronos/chronos_bolt.py::InstanceNorm.inverse`
/// at `chronos-forecasting` 2.3.2.
///
/// The quantile head's raw output is in the scaled space (`(value - loc) / scale`, then `arcsinh`); the
/// inverse is `sinh` then `* scale + loc`, applied elementwise to every quantile, and the pipeline slices the
/// first `horizon` steps (a single forward pass covers up to `max_output_patches * 16`). Nothing is rounded,
/// sorted or clipped: the reference returns crossing quantiles as the head produces them.
nonisolated enum Chronos2Postprocessor {

    /// Turn the raw quantile head output into the target column's units.
    ///
    /// - `rawHead`: `[batch, quantiles, outputPatches * patchSize]` in scaled space;
    /// - `loc` / `scale`: `[batch, 1]` from `Chronos2Preprocessor.prepare`;
    /// - returns `[batch, quantiles, horizon]`, the first `horizon` steps.
    static func quantiles(
        rawHead: MLXArray, loc: MLXArray, scale: MLXArray, horizon: Int, useArcsinh: Bool
    ) -> MLXArray {
        var values = rawHead
        if useArcsinh { values = sinh(values) }
        let locB = loc.expandedDimensions(axis: -1)        // [b, 1, 1]
        let scaleB = scale.expandedDimensions(axis: -1)    // [b, 1, 1]
        values = values * scaleB + locB
        return values[0..., 0..., 0 ..< horizon]
    }
}
