import Foundation

/// Prompt Injection Guard small, pinned to one revision (v2.7.2). The repo also ships ONNX builds, eval results and training
/// code (1.43 GB in all); only these five files are used. The revision matters: v2.7.1 fixed a tokenizer hole that hid
/// instructions placed inside terminal escape sequences.
nonisolated enum InjectionGuardCheckpoint {
    static let family = "InjectionGuard"
    static let display = "Prompt Injection Guard"
    static let repository = "Horizon-Labs/prompt-injection-guard-small"
    static let revision = "e06f9626dc214338093993e1ac7a6bc687b1a555"

    static let components: [PinnedComponent] = [
        component("config.json", bytes: 2_031,
                  sha256: "d6264037c9aa4b3d821c1c9a0329572033adbdb622788ecca91c3636066d9622"),
        component("model.safetensors", bytes: 562_583_392,
                  sha256: "f60c7f0cb7af48f610ae0f20e799f5f3e4c18765b5a02d82f832672c905ecfe0"),
        component("special_tokens_map.json", bytes: 636,
                  sha256: "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351"),
        component("tokenizer.json", bytes: 34_388_095,
                  sha256: "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1"),
        component("tokenizer_config.json", bytes: 46_440,
                  sha256: "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633"),
    ]

    private static func component(_ path: String, bytes: Int64, sha256: String) -> PinnedComponent {
        PinnedComponent(path, bytes: bytes, sha256: sha256, repository: repository, revision: revision)
    }
}
