import Foundation

/// DDColor (Xiaoyang Kang and others, DAMO Academy, Apache-2.0), the authors' general version, as mlx-community's MLX conversion pinned to
/// one revision.
nonisolated enum DDColorCheckpoint {
    static let family = "DDColor"
    static let display = "DDColor"
    static let repository = "mlx-community/DDColor-modelscope-fp16"
    static let revision = "479a36712efde407b455a2088e69993f02340f30"
    static let weights = "model.safetensors"

    /// Measured 2026-12-26 (`DDColorSmokeTests`): 4.39 GB at most for the whole process, in the workflow row; an 8,192 x 8,192 photo took 4.17.
    static let peakBytes: Int64 = 4_400_000_000

    static let components: [PinnedComponent] = [
        PinnedComponent(weights, bytes: 455_830_765, sha256: "cc7f1d80e86df18b0017b46642af1bb97647e4fc9b3a91dbf94757357cc1c874", repository: repository, revision: revision),
    ]
}
