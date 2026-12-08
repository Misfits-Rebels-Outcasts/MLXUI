/// The plain-synthesis payload. The Hub sample WAVs are demos and aren't needed at runtime.
nonisolated enum VoxCPM2Checkpoint {
    static let repository = "mlx-community/VoxCPM2-4bit"
    static let revision = "dc9e5c187858da5f4a13dc4c247e297339216381"

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 5_332,
                  sha256: "91bff6db1be27bc0f4f2a287cca7a8fbb8b1d7a0b026a5dc4a71bc5f2f1ddcfb"),
        component("model.safetensors", bytes: 2_297_215_329,
                  sha256: "25bddc99a7cc6d28214f12dd676ed0afa9b0a805d6477f85c275bb113cb8acee"),
        component("special_tokens_map.json", bytes: 1_632,
                  sha256: "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76"),
        component("tokenizer.json", bytes: 3_676_772,
                  sha256: "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20"),
        component("tokenizer_config.json", bytes: 4_952,
                  sha256: "466575c55f0cf49530666c2e46ed14f26237dbd227ba7f4bb3bbec93df90edfc"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
