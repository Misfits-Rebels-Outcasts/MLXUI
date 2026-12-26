import Foundation

/// Cohere Transcribe 2 Nano 0.45B (Cohere, Apache-2.0), the 8-bit MLX build pinned to one revision. The two small parts that
/// time the words keep their full precision.
nonisolated enum CohereTranscribeCheckpoint {
    static let family = "Cohere-Transcribe"
    static let display = "Cohere Transcribe 2 Nano"
    static let repository = "mlx-community/cohere-transcribe-2.0-nano-8bit"
    static let revision = "a672c2ff33b580749bd81473b4526a1a0b021e9f"

    /// The codes the model knows, in the order the Run screen lists them.
    static let languages = ["en", "de", "fr", "es", "it", "pt", "nl", "pl", "el", "ar", "zh", "ja", "ko", "vi"]

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 2_422,
                  sha256: "1d19bb6e8606415cc7471971fc8dd9fb06793167c2205a926584f1e98a73bc59"),
        component("model.safetensors", bytes: 564_756_357,
                  sha256: "f2f6c7d47702ff49b4b17d94f1876d92e136d6abfd74cc2364ddf0769764790f"),
        component("processor_config.json", bytes: 1_187,
                  sha256: "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"),
        component("special_tokens_map.json", bytes: 4_086,
                  sha256: "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf"),
        component("tokenizer.json", bytes: 1_816_684,
                  sha256: "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
        component("tokenizer_config.json", bytes: 4_238,
                  sha256: "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
