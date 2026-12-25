import Foundation

/// BiRefNet (ZhengPeng7 and others, MIT) as mlx-community's MLX conversion, pinned to one revision.
nonisolated enum BiRefNetCheckpoint {
    static let family = "BiRefNet"
    static let display = "BiRefNet"
    static let repository = "mlx-community/BiRefNet-fp16"
    static let revision = "b989bb70bc66b4986e7077cbe8292399db37391b"
    static let weights = "model.safetensors"

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 440_483_842,
                        sha256: "f1ba66260085fd8d471323dab098fabd36499ad54b0de8ca67deb5d1cf1f0c0e",
                        repository: repository, revision: revision),
    ]
}
