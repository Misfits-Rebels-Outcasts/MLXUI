import Foundation

/// UVDoc (Floor Verhoeven and others, ETH Zurich; retrained by PaddleOCR, Apache-2.0), as the MLX conversion in `plaincompute/ppocr-mlx`
/// pinned to one revision. That repository holds many models; only this one's file is fetched.
nonisolated enum UVDocCheckpoint {
    static let family = "UVDoc"
    static let display = "UVDoc"
    static let repository = "plaincompute/ppocr-mlx"
    static let revision = "42841dd4fc9c468db78256c446484b878b569063"
    static let weights = "uvdoc/model.mlx.safetensors"

    /// The highest whole-process peak of the smoke run, 2.22 GB, on the largest photo the app opens (2026-12-26).
    static let peakBytes: Int64 = 2_300_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 31_661_252, sha256: "588ed565fa6ae351da1d34a4b84b674ef44f92f112c54f5e20410f2671f7e8f8", repository: repository, revision: revision),
    ]
}
