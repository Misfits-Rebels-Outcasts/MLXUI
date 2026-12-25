import Foundation

/// Real-ESRGAN General x4v3 (Xintao Wang and others, BSD-3-Clause) as nanguoyu's MLX conversion, pinned to one revision.
nonisolated enum RealESRGANCheckpoint {
    static let family = "Real-ESRGAN"
    static let display = "Real-ESRGAN General"
    static let repository = "nanguoyu/realesrgan-mlx"
    static let revision = "62ece4e86f9438e9a73fbe19ffbaaea4294d664a"
    static let weights = "realesr-general-x4v3.safetensors"

    /// Measured 2026-12-25 (`RealESRGANSmokeTests`): 3.75 GB at most for the whole process, on a 4,096 x 3,072 picture.
    static let peakBytes: Int64 = 3_800_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 4_861_264,
                        sha256: "870c040c5ed7b101df048f230b332e76c9ed1a2fe246164e6d0a19c069b75de2",
                        repository: repository, revision: revision),
    ]
}
