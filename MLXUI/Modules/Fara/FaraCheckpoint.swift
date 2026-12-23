import Foundation

/// The 8-bit MLX build of Microsoft's Fara1.5 4B, pinned to one revision. Its vision half stays at full precision.
nonisolated enum FaraCheckpoint {
    static let family = "fara"
    static let display = "Fara1.5 4B"
    static let repository = "mlx-community/Fara1.5-4B-8bit"
    static let revision = "e9d0e3afaba915bd436097151dc25cabffbf8cc4"

    static let components: [PinnedComponent] = [
        component("chat_template.jinja", bytes: 7_756,
                  sha256: "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"),
        component("config.json", bytes: 3_717,
                  sha256: "0216e8eee04fe80b3239d7829ff2db90f01f0c85a2a3cd24eee35bf652b89e53"),
        component("generation_config.json", bytes: 116,
                  sha256: "4a4505ef94dbb317b8c508ff53777cb0dfed044027864a1c05822c07217251ef"),
        component("model.safetensors", bytes: 5_136_694_595,
                  sha256: "0b7ea76c111b2b2b3b05fb829c71667b749de8a5f495668d23f147e70e376892"),
        component("model.safetensors.index.json", bytes: 101_944,
                  sha256: "b2509109dd795a3aa81bc12778b26685b492c7e3358a9340e96d4ec915d90e16"),
        component("preprocessor_config.json", bytes: 390,
                  sha256: "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
        component("processor_config.json", bytes: 991,
                  sha256: "4601e19e485a617695f031ac2865db046026f7770681c7edf00914661da9a05e"),
        component("tokenizer.json", bytes: 19_989_325,
                  sha256: "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
        component("tokenizer_config.json", bytes: 1_213,
                  sha256: "28397d6b09fcc2db1d171bc44805788674901cc96d432574dd3ad88733efb337"),
        component("vocab.json", bytes: 6_722_759,
                  sha256: "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
