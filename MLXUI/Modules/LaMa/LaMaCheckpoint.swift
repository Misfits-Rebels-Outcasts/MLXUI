import Foundation

/// Big-LaMa (Roman Suvorov and others, Apache-2.0) as mlx-community's full-precision MLX conversion, pinned to one revision. The
/// half-size conversion is not used: its publisher says it tints large fills pink.
nonisolated enum LaMaCheckpoint {
    static let family = "LaMa"
    static let display = "LaMa Object Eraser"
    static let repository = "mlx-community/LaMa-fp32"
    static let revision = "92a388ff82beedfcf3de260d877e63e0c9c15dd8"
    static let weights = "model.safetensors"
    /// Measured 2026-12-25 (`LaMaSmokeTests`): 3.53 and 3.99 GB for the whole process in two runs on an 8,192 x 8,192 photo.
    static let peakBytes: Int64 = 4_100_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 204_316_668, sha256: "166187544dc18cce9743ca258e70bd3cf5fd49c5b344cccac67d5505cc6dac91", repository: repository, revision: revision),
    ]
}
