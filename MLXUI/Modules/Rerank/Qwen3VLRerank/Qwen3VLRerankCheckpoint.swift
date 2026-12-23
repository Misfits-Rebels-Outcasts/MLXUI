import Foundation

/// Qwen3-VL-Reranker 2B, the mlx-community 8-bit build, pinned to one revision. Not the 4-bit build: it ranks the same
/// way but scores far too low (0.48 where Qwen publishes 0.86; 8-bit gives 0.85). Only what the loader reads is listed: the
/// prompt is built in code, so the chat template isn't needed.
nonisolated enum Qwen3VLRerankCheckpoint {
    static let family = "Qwen3-VL-Reranker"
    static let display = "Qwen3-VL Reranker 2B"
    static let repository = "mlx-community/Qwen3-VL-Reranker-2B-8bit"
    static let revision = "e9cd8bbefa68882550b30cfe1c9905b882965888"

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 2_041,
                  sha256: "1f7aef2e0dff8db14fce9307dc2ecee7e37052eaf46ccb05ccbc7f6d97955c5c"),
        component("model.safetensors", bytes: 2_642_266_061,
                  sha256: "eaa18be55760ccb6edaa9a9bae79d4faa9a4e038a020e61c479f1d04c3dd8c0e"),
        component("preprocessor_config.json", bytes: 628,
                  sha256: "fd32af55c2d3846adb0bc46df8eb07c92c332b31b34c338ae85259f3f3951f24"),
        component("tokenizer.json", bytes: 11_422_650,
                  sha256: "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"),
        component("tokenizer_config.json", bytes: 389,
                  sha256: "d649e1c5a3b24a03b69f4d6a1b6f6be21c3dafe3d7585e6f390ee547db20e7e2"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
