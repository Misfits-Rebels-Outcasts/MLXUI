import Foundation

/// NAFNet (Liangyu Chen and others, Megvii, MIT), the version trained on noisy phone photos (SIDD, width 64), as mlx-community's MLX
/// conversion pinned to one revision.
nonisolated enum NAFNetCheckpoint {
    static let family = "NAFNet"
    static let display = "NAFNet"
    static let repository = "mlx-community/NAFNet-SIDD-width64"
    static let revision = "3ca8b8711b2fa008c9444f562f8944871f2b19be"
    static let weights = "model.safetensors"

    /// Measured 2026-12-26 (`NAFNetSmokeTests`): 5.25 GB at most for the whole process, on an 8,192 x 8,192 photo.
    static let peakBytes: Int64 = 5_300_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 463_995_842, sha256: "62c6825ef8224e81a89e3c2ff35e9cde2367815ef12648dd4837006b5b86a44c", repository: repository, revision: revision),
    ]
}
