import Foundation

/// NuMind's own MLX nvfp4 build of NuExtract3, pinned to one revision. The repo ships no flat `preprocessor_config.json`;
/// `VLMConfigNormalizer` writes one from `processor_config.json` after the install.
nonisolated enum NuExtractCheckpoint {
    static let family = "nuextract"
    static let display = "NuExtract3"
    static let repository = "numind/NuExtract3-mlx-nvfp4"
    static let revision = "8d2c9d85afd496cdd63d984067f81eeae8df7751"

    static let components: [PinnedComponent] = [
        component("chat_template.jinja", bytes: 6_752,
                  sha256: "31e44d28615d268efdc3dcf59cb59bd2d51714d517455fbad97518d351b84119"),
        component("config.json", bytes: 3_593,
                  sha256: "83983b49ed714bf9ad42b833c3fae6203d2a21bdd6f4b5094931126f22fd904e"),
        component("generation_config.json", bytes: 115,
                  sha256: "eda6aa8b0fbde9fbe38c044c6ba3c2890d4a9aad3cdd348da5ffe0ff0f91df09"),
        component("model.safetensors", bytes: 3_034_266_429,
                  sha256: "3f4f26406b4fbb3684bca45348dabcf0f22633a02957475be294edda4283d108"),
        component("model.safetensors.index.json", bytes: 80_101,
                  sha256: "b413d67235d614a1264f2968a46eb9a63eb67fea42b7f6fecdb456ca4f0fab27"),
        component("processor_config.json", bytes: 991,
                  sha256: "0b6914a28baac03bd598699d7223d2df2403a904baded62b7ed1fcb5c3b53205"),
        component("tokenizer.json", bytes: 19_989_343,
                  sha256: "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"),
        component("tokenizer_config.json", bytes: 1_168,
                  sha256: "c908cd42c5e6eac721445fb70841e45845a6a269c6ef2c595e97a578a9724671"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
