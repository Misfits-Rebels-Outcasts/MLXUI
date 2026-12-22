/// The single-image Qwen3.5 0.8B MLX snapshot. The pinned VLM loader uses the
/// flat preprocessor config and tokenizer/template from this same revision.
nonisolated enum Qwen35VisionCheckpoint {
    static let repository = "mlx-community/Qwen3.5-0.8B-4bit"
    static let revision = "da28692b5f139cb0ec58a356b437486b7dac7462"

    static let components: [PinnedComponent] = [
        component("chat_template.jinja", bytes: 7_755,
                  sha256: "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"),
        component("config.json", bytes: 3_112,
                  sha256: "ba7770da23eae5ebd6827571f086e331956b33f4442a9e876fb4aa10969a6772"),
        component("model.safetensors", bytes: 625_229_487,
                  sha256: "f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e"),
        component("model.safetensors.index.json", bytes: 71_473,
                  sha256: "6e48f2fa5d6f033a6d77bf833abfa9698ca24d1715ecea4c67447bcfaee44650"),
        component("preprocessor_config.json", bytes: 390,
                  sha256: "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
        component("processor_config.json", bytes: 1_300,
                  sha256: "14932921ca485d458a04dafd8069fbb0a4505622a48208d19ed247115801385b"),
        component("tokenizer.json", bytes: 19_989_343,
                  sha256: "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"),
        component("tokenizer_config.json", bytes: 1_139,
                  sha256: "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182"),
        component("vocab.json", bytes: 6_722_759,
                  sha256: "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
