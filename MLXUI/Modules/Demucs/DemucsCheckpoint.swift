import Foundation

/// HTDemucs v4, the version fine-tuned for vocals (Alexandre Défossez and others, MIT), as an MLX conversion pinned to one revision.
nonisolated enum DemucsCheckpoint {
    static let family = "HTDemucs"
    static let display = "HTDemucs v4 Vocals"
    static let repository = "mlx-community/htdemucs-ft-vocals-mlx"
    static let revision = "70cf3a14d38aa1e81b0ab33606f1aa7540e55648"
    static let weights = "htdemucs_ft_vocals.safetensors"
    /// Measured 2026-12-25 (`DemucsSmokeTests`): 4.11 GB at most for the whole process, the same for thirty seconds and ten minutes.
    static let peakBytes: Int64 = 4_300_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 84_031_248, sha256: "c84786948e3c572bc5a5f62737a4d565a57515f82e8cdbe369f220062f1415bb",
                        repository: repository, revision: revision),
    ]
}
