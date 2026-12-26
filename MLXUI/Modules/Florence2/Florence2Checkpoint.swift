import Foundation

/// Florence-2 Base, the version tuned on many tasks (Microsoft, MIT), as mlx-community's MLX conversion pinned to one revision.
nonisolated enum Florence2Checkpoint {
    static let family = "Florence"
    static let display = "Florence-2 Base"
    static let repository = "mlx-community/Florence-2-base-ft-bf16"
    static let revision = "b5c52ec71e1375a09c47050354e8dc7761e0a473"
    static let weights = "model.safetensors"
    static let tokenizer = "tokenizer.json"

    /// The highest whole-process peak of the smoke run, 3.14 GB (2026-12-26).
    static let peakBytes: Int64 = 3_200_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 541_899_275, sha256: "190da45e7d6fa70a8db4e43dd29ece864cf1f322163f8d4224d64216dbcd867e", repository: repository, revision: revision),
        PinnedComponent(tokenizer, bytes: 3_747_961, sha256: "9b466914d9e7f9a39936c9bbe2ac28c86cd8b35c83a905699b01f83178f27c51", repository: repository, revision: revision),
    ]
}
