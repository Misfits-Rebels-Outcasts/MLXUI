import Foundation

/// Granite Docling V2 500M (IBM, Apache-2.0): IBM's own MLX files, pinned to one revision.
nonisolated enum GraniteDoclingCheckpoint {
    static let family = "Granite Docling"
    static let display = "Granite Docling V2 500M"
    static let repository = "ibm-granite/granite-docling-v2-500m-mlx"
    static let revision = "b0962ae8a2958cd3a77047935711409c9c8ebddd"

    /// The whole process at its highest, 4.28 GB, on a 54-tile sheet read as closely as it can (2026-12-25, `GraniteDoclingSmokeTests`). The
    /// other OCR models' factor over the files would book 1.9 GB.
    static let peakBytes: Int64 = 4_300_000_000

    static let components: [PinnedComponent] = [
        ("config.json", Int64(2_242), "7d28f137c5bdff9d2677b9f42115d2bd666afed9b8a33f934ba682722acadc59"),
        ("model.safetensors", Int64(1_087_121_744), "26ec996ed1a8790482751d935280d6c5e9cb19644032558a9abd213059d2e62f"),
        ("tokenizer.json", Int64(13_385_514), "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461"),
        ("tokenizer_config.json", Int64(118_544), "a8a0bf02f3fdfde227f0365b65c9a6cd32f69fb69eec0903504267e1d943cca5"),
    ].map { PinnedComponent($0.0, bytes: $0.1, sha256: $0.2, repository: repository, revision: revision) }
}
