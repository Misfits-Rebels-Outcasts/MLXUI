import Foundation

/// Silero VAD v6 (Silero Team, MIT) as mlx-community's MLX conversion, pinned to one revision. 16 kHz only.
nonisolated enum SileroVADCheckpoint {
    static let family = "Silero-VAD"
    static let display = "Silero VAD v6"
    static let repository = "mlx-community/silero-vad-v6"
    static let revision = "2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06"

    static let components: [PinnedComponent] = [
        PinnedComponent("config.json", bytes: 463,
                        sha256: "9fe1befb9692a0d4135adadc33f8075ef6d350bd2391b88d750f2c233f97fa0b",
                        repository: repository, revision: revision),
        PinnedComponent("model.safetensors", bytes: 1_237_860,
                        sha256: "65b6c5f0293cbc44d109e58bef78b474d9c65dedbee814cf0b90ef5f0d9150ff",
                        repository: repository, revision: revision),
    ]
}
