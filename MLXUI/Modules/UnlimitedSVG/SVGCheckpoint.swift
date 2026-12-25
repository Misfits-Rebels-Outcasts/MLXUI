import Foundation

/// Unlimited-SVG (Baidu, MIT), an 8-bit MLX conversion pinned to one revision.
nonisolated enum SVGCheckpoint {
    static let family = "Unlimited-SVG"
    static let display = "Unlimited-SVG (8-bit)"
    static let repository = "dennny123/Unlimited-SVG-mlx-8bit"
    static let revision = "943c534e25cb869bb7d755e813a2fa996ecdcc78"
    static let weights = "model.safetensors"
    /// Measured 2026-12-25: 6.22 GB at most, for a detailed photo.
    static let peakBytes: Int64 = 6_400_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent("model.safetensors", bytes: 3_919_426_465, sha256: "0634858d1a63ea89f2390218f7804d219b36074078772c9bdde0d5d8db5d11b8",
                        repository: repository, revision: revision),
        PinnedComponent("tokenizer.json", bytes: 10_350_376, sha256: "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad",
                        repository: repository, revision: revision),
        PinnedComponent("tokenizer_config.json", bytes: 566, sha256: "68c417e5390fe9e68737065263df5e8ef964edbd33ec676180004b8c178d196a",
                        repository: repository, revision: revision),
        PinnedComponent("config.json", bytes: 3_025, sha256: "d318bd5d448e0a366e962498a7f9bf23abfe6ab60652a219e0da6a9fa93b2847",
                        repository: repository, revision: revision),
    ]
}
