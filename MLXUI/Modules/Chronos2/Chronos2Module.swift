import Foundation
import SwiftUI

/// CH-7 (issue #15) — bundles the Chronos-2 SDK and UI and registers them.
///
/// A Swift/MLX port of Amazon's Apache-2.0 `amazon/chronos-2` checkpoint: a T5-style encoder with alternating time and
/// group attention and a 21-level quantile head, loaded fp32 as published from the installed folder (the loader converts
/// PyTorch layouts in memory; nothing is downloaded at run time, decision 2). The AI Workflows `Forecast` row (CH-9)
/// and the Run screen both drive `Chronos2Stage.forecast`; the Run screen is `Chronos2RunView` per decision 8.
enum Chronos2Module: ModelModule {
    static let descriptor = ModelModuleDescriptor(
        id: "chronos-2",
        displayName: "Chronos-2 (time-series forecasting, MLX)",
        modalities: ["table"],
        modelTypes: [.forecast],
        backingPackage: "amazon/chronos-2 (Swift/MLX port)",
        packageLicense: "Apache-2.0",
        maintainers: ["Amazon", "chronos-2"],
        notes: """
        Time-series forecasting: one column of past values in, the next `horizon` values out at 21 quantile levels \
        (the Run screen shows p10/p50/p90 or p5/p50/p95 and shades the band). A Swift/MLX port of the official \
        `amazon/chronos-2` checkpoint, fp32 as published; the loader reads the published safetensors and converts \
        PyTorch layouts in memory, so the model runs on Apple Silicon through MLX with no Python at run time. v1 is \
        univariate — one target column from its own history, no covariates (decision 11). Context is the last 8,192 \
        values; horizon 1–1,024. Zero-shot and deterministic: the quantiles are regressed directly, with no sampling. \
        Claims only `chronos-2`-family `.forecast` entries (Trap 11: never by architecture — the checkpoint's \
        `model_type` is `t5`). The AI Workflows row "Forecast" runs it (CH-9); the Run screen is the Forecast screen.
        """
    )

    static func register(into registry: ModelRegistry) {
        registry.add(sdk: Chronos2SDK(), ui: Chronos2UI(), descriptor: descriptor)
    }
}
