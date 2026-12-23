import Foundation

/// OmniVoice in bfloat16, pinned to one revision. `k2-fsa/OmniVoice` publishes the code as Apache-2.0 and the weights as
/// CC BY-NC 4.0; several third-party conversions label the weights Apache-2.0, which is wrong.
nonisolated enum OmniVoiceCheckpoint {
    static let family = "OmniVoice"
    static let display = "OmniVoice"
    static let repository = "mlx-community/OmniVoice-bf16"
    static let revision = "8fb0b754cad788aaefec690cd55c207e8a628f85"

    static let nonCommercialNotice = "Non-commercial: OmniVoice's weights are licensed CC BY-NC 4.0. "
        + "Don't use its output in a commercial product or service."

    /// Only what the loader reads. The chat template and the preprocessor config are left out.
    static let components: [PinnedComponent] = [
        component("audio_tokenizer/config.json", bytes: 2_531,
                  sha256: "eefb20806f7104e77c9a5277c9df0f9bb8826b08eb1d4e8ab2b9829b6ef9fac1"),
        component("audio_tokenizer/model.safetensors", bytes: 402_864_930,
                  sha256: "8ef745bfbabeb3bd9ebbdc69e7b6a05e43e191d0208dabfcf7adc42ca89c6580"),
        component("config.json", bytes: 2_238,
                  sha256: "e2e13755cca29061b09d0c0c4b945e1a65179de8ec522de18e86794425f86c9f"),
        component("model.safetensors", bytes: 1_225_192_351,
                  sha256: "5768f3f1d11ee8b3ec31fe906e5d6f5934fdc397e3e5b818de85b70b0e1a2e7e"),
        component("tokenizer.json", bytes: 11_423_986,
                  sha256: "408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1"),
        component("tokenizer_config.json", bytes: 533,
                  sha256: "49f78845596a82bf15c83673794bdf9f76f812b11f60ab6a2239d9be65b00676"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}

nonisolated extension ModelEntry {
    /// A licence limit the user has to see wherever the model is shown: its page, Compare and its Run screen.
    var licenseNotice: String? {
        family == OmniVoiceCheckpoint.family ? OmniVoiceCheckpoint.nonCommercialNotice : nil
    }
}
