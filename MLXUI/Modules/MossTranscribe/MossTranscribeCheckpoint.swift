import Foundation

/// MOSS-Transcribe-Diarize 0.9B (OpenMOSS, Apache-2.0), an MLX build pinned to one revision. The language model is 8-bit and the
/// audio encoder keeps its original precision. The tokenizer and the audio settings are byte for byte the official ones.
nonisolated enum MossTranscribeCheckpoint {
    static let family = "MOSS-Transcribe-Diarize"
    static let display = "MOSS Transcribe"
    static let repository = "vanch007/mlx-MOSS-Transcribe-Diarize-8bit"
    static let revision = "2bb7692bf0736339b925d0bcef07632a62e7bda1"

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 2_543,
                  sha256: "9c94b3ce7403222c462a2851f39a205aa14456eb6c550156721152a3f12ae797"),
        component("model.safetensors", bytes: 1_258_427_152,
                  sha256: "a7ed3c83a357347472ea35f7266c916c15a59b6700c5f4e861db532743fe7c86"),
        component("processor_config.json", bytes: 292,
                  sha256: "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7"),
        component("tokenizer.json", bytes: 11_423_222,
                  sha256: "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb"),
        component("tokenizer_config.json", bytes: 474,
                  sha256: "e1be11414f6b66d01085411aead0704662fd9515ed30d7c509e1474755c76144"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
