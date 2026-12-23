import Foundation

/// Decider Flash 1.3 (Perplexity), a 4-bit text-only MLX build pinned to one revision. Its source is the official revision
/// `3df8d577`, and every file here except the quantized weights is byte for byte the official one. Text only: this build leaves
/// out the image encoder and the Locate adapter.
nonisolated enum DeciderFlashCheckpoint {
    static let family = "DeciderFlash"
    static let display = "Decider Flash"
    static let repository = "Crabster2000/pplx-decider-flash-v1.3-mlx-4bit"
    static let revision = "9ac25d9cee831853d6dae761d907cba8aca4b2fa"
    static let quantization = (groupSize: 64, bits: 4)

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 2_898,
                  sha256: "1bdb718faa99e32673f1622ea2f536affe20867bcb4703888aac9a030ec59e22"),
        component("decision_config.json", bytes: 4_687,
                  sha256: "f2068e686bf676fa14374d91c5979ca56b93f2c9bdaa990d6090681edfc6eb69"),
        component("readout.safetensors", bytes: 1_305_712,
                  sha256: "46358a2e2639f1956561687ba261dd9b37506f878e90eb5eabc15f114532bec3"),
        component("tokenizer.json", bytes: 19_989_339,
                  sha256: "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"),
        component("tokenizer_config.json", bytes: 1_164,
                  sha256: "7488550a894dcf741616126e322ea31d66cf9457b59ec5825f4c7efdced421f8"),
        component("weights.safetensors", bytes: 2_367_217_793,
                  sha256: "71b932e0bcb1ba342684fc175f92ebedfdc80af9b771d4f98fc46d59c162fd11"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
